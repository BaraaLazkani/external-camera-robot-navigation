"""
MLP regression method: 6 pixel inputs → 3-D world XYZ.

Trained model lives at training/regression/checkpoints/best.pt.
The model is loaded lazily on the first call and cached.
CPU is used deliberately — 6-float input is faster on CPU than GPU due to
CUDA sync overhead on single-sample inference.
"""

import os
import numpy as np

_WS   = os.path.expanduser('~/ros2_ws')
_CKPT = os.path.join(_WS, 'training', 'regression', 'checkpoints', 'best.pt')

U_SCALE = 640.0
V_SCALE = 480.0

_model  = None
_device = None


def _load_model():
    global _model, _device
    if _model is not None:
        return _model

    if not os.path.exists(_CKPT):
        raise FileNotFoundError(
            f'MLP checkpoint not found: {_CKPT}\n'
            'Run: python -m training.regression.train'
        )

    import sys
    import torch
    sys.path.insert(0, _WS)
    from training.regression.model import RegressionMLP

    ckpt = torch.load(_CKPT, map_location='cpu', weights_only=False)
    m    = RegressionMLP(hidden=ckpt['hidden'])
    m.load_state_dict(ckpt['model_state'])
    m.eval()

    _device = torch.device('cpu')
    _model  = m.to(_device)
    return _model


def triangulate(uvs: np.ndarray,
                Ps:  np.ndarray,
                z_prior: float | None = None) -> np.ndarray:
    """
    Parameters
    ----------
    uvs     : (n_cams, 2)  pixel observations ordered [cam1, cam2, cam3]
    Ps      : (n_cams, 3, 4) projection matrices — ignored (geometry is implicit)
    z_prior : if given, the predicted Z is replaced by this value

    Returns
    -------
    (3,) XYZ in metres
    """
    import torch

    model = _load_model()

    if uvs.shape[0] != 3:
        # MLP was trained on all 3 cameras and cannot handle dropout
        return np.full(3, np.nan)

    flat = np.array([
        uvs[0, 0] / U_SCALE, uvs[0, 1] / V_SCALE,
        uvs[1, 0] / U_SCALE, uvs[1, 1] / V_SCALE,
        uvs[2, 0] / U_SCALE, uvs[2, 1] / V_SCALE,
    ], dtype=np.float32)

    x    = torch.from_numpy(flat).unsqueeze(0)
    with torch.no_grad():
        pred = model(x).squeeze(0).numpy().astype(np.float64)

    if z_prior is not None:
        pred[2] = z_prior

    return pred
