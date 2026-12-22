"""
train.py

Trains RegressionMLP: 6 pixel inputs [u1,v1,u2,v2,u3,v3] → 3-D world XYZ.
Input pixels are normalised (u/640, v/480) before the forward pass.
Uses the same 80/20 train/test split as the benchmark so the test set
is never touched here; a 90/10 train/val split is used for early stopping.

Usage:
    cd ~/ros2_ws
    source venv/bin/activate
    python -m training.regression.train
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
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.expanduser('~/ros2_ws'))
from training.regression.model import build_model, count_params

# ── Config ────────────────────────────────────────────────────────────────────

_CFG_PATH = os.path.join(os.path.dirname(__file__), 'config.yaml')

def _load_cfg() -> dict:
    with open(_CFG_PATH) as f:
        return yaml.safe_load(f)

# ── Input normalisation (fixed, matches mlp.py inference) ─────────────────────

U_SCALE = 640.0
V_SCALE = 480.0

def _normalise(uvs_flat: np.ndarray) -> np.ndarray:
    out = uvs_flat.astype(np.float32).copy()
    out[:, 0::2] /= U_SCALE   # u columns: 0, 2, 4
    out[:, 1::2] /= V_SCALE   # v columns: 1, 3, 5
    return out

# ── Dataset ───────────────────────────────────────────────────────────────────

class UVXYZDataset(Dataset):
    def __init__(self, uvs: np.ndarray, xyz: np.ndarray):
        self.uvs = torch.from_numpy(uvs).float()
        self.xyz = torch.from_numpy(xyz).float()

    def __len__(self) -> int:
        return len(self.uvs)

    def __getitem__(self, i):
        return self.uvs[i], self.xyz[i]


def _load_split(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (uvs, xyz) for the training split only (test set excluded)."""
    data_dir = os.path.expanduser(cfg['dataset']['data_dir'])
    with open(os.path.join(data_dir, 'samples.json')) as f:
        data = json.load(f)

    cam_order = ['cam1', 'cam2', 'cam3']
    samples   = data['samples']
    n         = len(samples)

    rng    = np.random.default_rng(cfg['dataset']['seed'])
    perm   = rng.permutation(n)
    n_test = max(1, int(n * cfg['dataset']['test_fraction']))
    test_set = set(perm[:n_test].tolist())

    uvs_list, xyz_list = [], []
    for i, s in enumerate(samples):
        if i in test_set:
            continue
        row = []
        for c in cam_order:
            row.append(s['detections'][c]['u'])
            row.append(s['detections'][c]['v'])
        uvs_list.append(row)
        xyz_list.append([s['gt']['x'], s['gt']['y'], s['gt']['z']])

    return np.array(uvs_list, dtype=np.float32), np.array(xyz_list, dtype=np.float32)

# ── Logger ────────────────────────────────────────────────────────────────────

def _setup_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger('regression.train')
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
    cfg = _load_cfg()
    t_cfg = cfg['training']

    torch.manual_seed(t_cfg['seed'])
    np.random.seed(t_cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_dir = os.path.expanduser(cfg['paths']['checkpoint_dir'])
    log_dir  = os.path.expanduser(cfg['paths']['log_dir'])
    os.makedirs(ckpt_dir, exist_ok=True)
    log = _setup_logger(log_dir)

    log.info(f'Device: {device}')

    # ── Data ─────────────────────────────────────────────────────────────────
    log.info('Loading training split...')
    uvs_raw, xyz = _load_split(cfg)
    uvs = _normalise(uvs_raw)
    n   = len(uvs)

    rng      = np.random.default_rng(t_cfg['seed'])
    perm     = rng.permutation(n)
    n_val    = max(1, int(n * t_cfg['val_fraction']))
    val_idx  = perm[:n_val]
    tr_idx   = perm[n_val:]

    tr_ds = UVXYZDataset(uvs[tr_idx], xyz[tr_idx])
    va_ds = UVXYZDataset(uvs[val_idx], xyz[val_idx])
    tr_dl = DataLoader(tr_ds, batch_size=t_cfg['batch_size'], shuffle=True, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=512, shuffle=False)

    log.info(f'  Train: {len(tr_ds)}   Val: {len(va_ds)}   (test held out: never touched)')

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg).to(device)
    log.info(f'  Parameters: {count_params(model):,}   Hidden: {cfg["model"]["hidden"]}')

    opt    = torch.optim.Adam(model.parameters(), lr=t_cfg['lr'],
                              weight_decay=t_cfg['weight_decay'])
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_cfg['epochs'], eta_min=1e-6)
    loss_fn = nn.MSELoss()

    ckpt_path = os.path.join(ckpt_dir, 'best.pt')
    best_val  = float('inf')
    patience  = 0

    log.info(f'\nTraining  epochs={t_cfg["epochs"]}  patience={t_cfg["patience"]}')
    t0 = time.time()

    for epoch in range(1, t_cfg['epochs'] + 1):
        # Train
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        sched.step()

        # Validate
        model.eval()
        preds_all, gts_all = [], []
        with torch.no_grad():
            for xb, yb in va_dl:
                preds_all.append(model(xb.to(device)).cpu())
                gts_all.append(yb)
        preds = torch.cat(preds_all).numpy()
        gts   = torch.cat(gts_all).numpy()
        # 3-D RMSE: sqrt(mean(||pred - gt||²))
        val_rmse_cm = float(np.sqrt(np.mean(np.sum((preds - gts) ** 2, axis=1))) * 100)
        val_loss    = float(np.mean(np.sum((preds - gts) ** 2, axis=1)))

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save({'model_state': model.state_dict(),
                        'hidden': cfg['model']['hidden']}, ckpt_path)
        else:
            patience += 1

        if epoch % 50 == 0 or epoch == 1:
            log.info(f'  Epoch {epoch:4d}  val_RMSE={val_rmse_cm:.2f} cm'
                     f'  best={np.sqrt(best_val)*100:.2f} cm'
                     f'  patience={patience}/{t_cfg["patience"]}')

        if patience >= t_cfg['patience']:
            log.info(f'\nEarly stopping at epoch {epoch}.')
            break

    elapsed = time.time() - t0
    log.info(f'\nDone in {elapsed:.0f}s.  Best val RMSE = {np.sqrt(best_val)*100:.2f} cm')
    log.info(f'Checkpoint → {ckpt_path}')


if __name__ == '__main__':
    main()
