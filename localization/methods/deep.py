"""
Learnable Triangulation method (Iskakov et al., ICCV 2019).

Per-camera backbone (weight-shared): 160×120 RGB → heatmap → soft-argmax → (u, v)
Differentiable DLT fuses three views into world XYZ.
uvs and Ps arguments are ignored — the model reads images directly and uses
its own fixed P-matrix buffers (loaded from projection_matrices.yaml).

Trained model: training/deep_learning/checkpoints/best.pt
Model is loaded lazily on first call and cached.
"""

import os
import numpy as np

_WS      = os.path.expanduser('~/ros2_ws')
_CKPT    = os.path.join(_WS, 'training', 'deep_learning', 'checkpoints', 'best.pt')
_PM_PATH = os.path.join(_WS, 'install', 'camera_system', 'share',
                        'camera_system', 'config', 'projection_matrices.yaml')

IMG_W = 160
IMG_H = 120

_model = None


def _load_Ps() -> np.ndarray:
    import yaml
    with open(_PM_PATH) as f:
        raw = yaml.safe_load(f)
    return np.array(
        [np.array(raw[c]['P'], dtype=np.float64).reshape(3, 4)
         for c in ['cam1', 'cam2', 'cam3']],
        dtype=np.float32,
    )


def _load_model():
    global _model
    if _model is not None:
        return _model

    if not os.path.exists(_CKPT):
        raise FileNotFoundError(
            f'Deep learning checkpoint not found: {_CKPT}\n'
            'Run: python -m training.deep_learning.train'
        )

    import sys
    import torch
    sys.path.insert(0, _WS)
    from training.deep_learning.model import LearnableTriangulationNet

    ckpt = torch.load(_CKPT, map_location='cpu', weights_only=False)
    Ps   = _load_Ps()
    m    = LearnableTriangulationNet(
        Ps=Ps,
        channels=tuple(ckpt['cfg']['channels']),
    )
    m.load_state_dict(ckpt['model_state'])
    m.eval()
    _model = m
    return _model


def _preprocess(bgr: np.ndarray) -> 'torch.Tensor':
    """BGR HxWxC uint8 → RGB float32 CHW tensor [0,1], resized to (IMG_H, IMG_W)."""
    import cv2
    import torch
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    t   = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    return t.permute(2, 0, 1)   # (3, H, W)


def triangulate(uvs: np.ndarray,
                Ps:  np.ndarray,
                z_prior: float | None = None,
                *,
                imgs: list | None = None) -> np.ndarray:
    """
    Parameters
    ----------
    uvs     : (n_cams, 2)    — ignored; model reads images directly
    Ps      : (n_cams, 3, 4) — ignored; P matrices loaded from YAML at init
    z_prior : if given, replace predicted Z with this value
    imgs    : list of 3 numpy BGR arrays (original resolution), required

    Returns
    -------
    (3,) XYZ in metres, or NaN array if imgs is None or fewer than 3 cameras.
    """
    if imgs is None or len(imgs) < 3:
        return np.full(3, np.nan)

    import torch
    model = _load_model()

    tensors = torch.stack([_preprocess(im) for im in imgs], dim=0)  # (3, C, H, W)
    x = tensors.unsqueeze(0)                                         # (1, 3, C, H, W)

    with torch.no_grad():
        pred = model(x).squeeze(0).numpy().astype(np.float64)        # (3,)

    if z_prior is not None:
        pred[2] = z_prior

    return pred
