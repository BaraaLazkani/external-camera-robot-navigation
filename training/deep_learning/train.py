"""
train.py — LearnableTriangulationNet (Iskakov et al., ICCV 2019).

Per-camera backbone (weight-shared): 160×120 → heatmap 20×15 → soft-argmax → (cx, cy)
Differentiable DLT fuses three views into world XYZ.

Combined loss:
  w_3d·MSE(xyz_pred, xyz_gt)
  + w_hmap·MSE(σ(hmap_logits), gaussian_hmap_gt)
  + w_coord·SmoothL1(uvs_norm, uvs_gt_norm)

Usage:
    cd ~/ros2_ws
    source venv/bin/activate
    python -m training.deep_learning.train
"""

import os
import sys
import json
import logging
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

_WS = os.path.expanduser('~/ros2_ws')
sys.path.insert(0, _WS)

from training.deep_learning.model   import (build_model, count_params,
                                             project_gt, make_gt_heatmaps,
                                             soft_argmax2d)
from training.deep_learning.dataset import MultiViewDataset

# ── Config ────────────────────────────────────────────────────────────────────

_CFG_PATH = os.path.join(os.path.dirname(__file__), 'config.yaml')

def _load_cfg() -> dict:
    with open(_CFG_PATH) as f:
        return yaml.safe_load(f)


# ── Projection matrices ───────────────────────────────────────────────────────

def _load_Ps(cfg: dict) -> np.ndarray:
    """Load P matrices from YAML → (3, 3, 4) float32."""
    path = os.path.expanduser(cfg['paths']['projection_matrices'])
    with open(path) as f:
        raw = yaml.safe_load(f)
    return np.array(
        [np.array(raw[c]['P'], dtype=np.float64).reshape(3, 4)
         for c in ['cam1', 'cam2', 'cam3']],
        dtype=np.float32,
    )


# ── Data split ────────────────────────────────────────────────────────────────

def _load_split(cfg: dict) -> tuple[list, list]:
    """Return (train_samples, val_samples) — test set excluded."""
    data_dir = os.path.expanduser(cfg['dataset']['data_dir'])
    with open(os.path.join(data_dir, 'samples.json')) as f:
        data = json.load(f)

    samples = data['samples']
    n       = len(samples)

    rng      = np.random.default_rng(cfg['dataset']['seed'])
    perm     = rng.permutation(n)
    n_test   = max(1, int(n * cfg['dataset']['test_fraction']))
    test_set = set(perm[:n_test].tolist())

    train_val = [s for i, s in enumerate(samples) if i not in test_set]

    t_cfg = cfg['training']
    rng2  = np.random.default_rng(t_cfg['seed'])
    perm2 = rng2.permutation(len(train_val))
    n_val = max(1, int(len(train_val) * t_cfg['val_fraction']))

    val_idx = set(perm2[:n_val].tolist())
    train_s = [s for i, s in enumerate(train_val) if i not in val_idx]
    val_s   = [s for i, s in enumerate(train_val) if i in val_idx]
    return train_s, val_s


# ── Logger ────────────────────────────────────────────────────────────────────

def _setup_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger('deep_learning.train')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s  %(message)s', datefmt='%H:%M:%S')
    for h in [logging.FileHandler(os.path.join(log_dir, 'train.log')),
              logging.StreamHandler(sys.stdout)]:
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    cfg   = _load_cfg()
    t_cfg = cfg['training']
    l_cfg = cfg['loss']

    torch.manual_seed(t_cfg['seed'])
    np.random.seed(t_cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_dir = os.path.expanduser(cfg['paths']['checkpoint_dir'])
    log_dir  = os.path.expanduser(cfg['paths']['log_dir'])
    os.makedirs(ckpt_dir, exist_ok=True)
    log = _setup_logger(log_dir)
    log.info(f'Device: {device}')

    # ── Projection matrices ───────────────────────────────────────────────────
    Ps       = _load_Ps(cfg)
    Ps_torch = torch.from_numpy(Ps).to(device)   # for GT projection on GPU

    # ── Data ─────────────────────────────────────────────────────────────────
    log.info('Loading dataset split...')
    data_dir = os.path.expanduser(cfg['dataset']['data_dir'])
    train_s, val_s = _load_split(cfg)

    img_w = cfg['model']['input_width']
    img_h = cfg['model']['input_height']

    tr_ds = MultiViewDataset(train_s, data_dir, img_w, img_h, augment=True,
                             brightness=t_cfg['brightness'],
                             contrast=t_cfg['contrast'])
    va_ds = MultiViewDataset(val_s,   data_dir, img_w, img_h, augment=False)

    nw = t_cfg.get('num_workers', 4)
    tr_dl = DataLoader(tr_ds, batch_size=t_cfg['batch_size'], shuffle=True,
                       num_workers=nw, pin_memory=True, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=32, shuffle=False,
                       num_workers=nw, pin_memory=True)

    log.info(f'  Train: {len(tr_ds)}   Val: {len(va_ds)}   Input: {img_w}×{img_h}')

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg, Ps).to(device)
    log.info(f'  Parameters: {count_params(model):,}   Channels: {cfg["model"]["channels"]}')

    opt   = torch.optim.AdamW(model.parameters(), lr=t_cfg['lr'],
                              weight_decay=t_cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=t_cfg['epochs'], eta_min=1e-6)

    mse_fn    = nn.MSELoss()
    smooth_l1 = nn.SmoothL1Loss()

    w_3d    = l_cfg['w_3d']
    w_hmap  = l_cfg['w_hmap']
    w_coord = l_cfg['w_coord']
    sigma   = l_cfg['hmap_sigma']

    ckpt_path = os.path.join(ckpt_dir, 'best.pt')
    best_val  = float('inf')
    patience  = 0

    log.info(f'\nTraining  epochs={t_cfg["epochs"]}  patience={t_cfg["patience"]}')
    log.info(f'  Loss: w_3d={w_3d}  w_hmap={w_hmap}  w_coord={w_coord}  sigma={sigma}')
    t0 = time.time()

    for epoch in range(1, t_cfg['epochs'] + 1):

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        for imgs, xyz_gt in tr_dl:
            imgs, xyz_gt = imgs.to(device), xyz_gt.to(device)

            with torch.no_grad():
                uvs_gt_norm = project_gt(xyz_gt, Ps_torch)          # (B, N, 2)

            opt.zero_grad()
            xyz_pred, uvs_norm, hmap_logits = model(imgs)           # (B,3), (B,N,2), (B,N,1,h,w)

            _, _, _, h, w = hmap_logits.shape
            with torch.no_grad():
                hmap_gt = make_gt_heatmaps(uvs_gt_norm, h, w, sigma).to(device)

            loss = (w_3d    * mse_fn(xyz_pred, xyz_gt)
                  + w_hmap  * mse_fn(torch.sigmoid(hmap_logits), hmap_gt)
                  + w_coord * smooth_l1(uvs_norm, uvs_gt_norm))
            loss.backward()
            opt.step()

        sched.step()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        preds_all, gts_all = [], []
        with torch.no_grad():
            for imgs, xyz in va_dl:
                preds_all.append(model(imgs.to(device)).cpu())      # eval → xyz only
                gts_all.append(xyz)
        preds = torch.cat(preds_all).numpy()
        gts   = torch.cat(gts_all).numpy()

        val_rmse_cm = float(np.sqrt(np.mean(np.sum((preds - gts) ** 2, axis=1))) * 100)
        val_mse     = float(np.mean(np.sum((preds - gts) ** 2, axis=1)))

        if val_mse < best_val:
            best_val = val_mse
            patience = 0
            torch.save({'model_state': model.state_dict(),
                        'cfg':         cfg['model']}, ckpt_path)
        else:
            patience += 1

        if epoch % 25 == 0 or epoch == 1:
            log.info(f'  Epoch {epoch:4d}  val_RMSE={val_rmse_cm:.2f} cm'
                     f'  best={np.sqrt(best_val)*100:.2f} cm'
                     f'  patience={patience}/{t_cfg["patience"]}')

        if patience >= t_cfg['patience']:
            log.info(f'\nEarly stopping at epoch {epoch}.')
            break

    elapsed = time.time() - t0
    log.info(f'\nDone in {elapsed:.0f}s.  Best val RMSE = {np.sqrt(best_val)*100:.2f} cm')
    log.info(f'Checkpoint → {ckpt_path}')

    # ── Export ONNX (backbone + soft-argmax only; DLT uses SVD which ONNX can't export)
    log.info('\nExporting ONNX (backbone → uvs_norm)...')

    class _BackboneUVS(torch.nn.Module):
        """Wrapper that stops before DLT: returns (B, N, 2) soft-argmax coords in [0,1]."""
        def __init__(self, net):
            super().__init__()
            self.net = net
        def forward(self, imgs):
            B, N, C, H, W = imgs.shape
            feats = self.net._encode(imgs.view(B * N, C, H, W))
            hmap  = self.net.hmap(feats)
            cx, cy = soft_argmax2d(hmap)
            return torch.stack([cx, cy], dim=1).view(B, N, 2)

    export_model = _BackboneUVS(model).eval().cpu()
    dummy = torch.zeros(1, 3, 3, img_h, img_w)
    models_dir = os.path.join(_WS, 'models')
    os.makedirs(models_dir, exist_ok=True)
    onnx_path = os.path.join(models_dir, 'learnable_triangulation.onnx')
    torch.onnx.export(
        export_model, dummy, onnx_path,
        opset_version=17,
        input_names=['images'], output_names=['uvs_norm'],
        dynamic_axes={'images': {0: 'batch'}, 'uvs_norm': {0: 'batch'}},
        dynamo=False,
    )
    log.info(f'ONNX model  : {onnx_path}')
    log.info('Done.')


if __name__ == '__main__':
    main()
