"""
train.py

Trains RobotDetectorCNN (heatmap version) using:
  • Heatmap MSE loss      — shapes the spatial distribution
  • Centroid SmoothL1     — direct gradient on soft-argmax output
  • Size SmoothL1         — w, h regression

Primary metric: centroid MAE in pixels (critical for triangulation).

Usage:
    cd ~/ros2_ws/training/robot_detection
    source ~/ros2_ws/venv/bin/activate
    python3 train.py
"""

import os
import sys
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from config_loader import load_config
from model         import build_model, count_params
from dataset       import RobotDetectionDataset


# ── Logger ────────────────────────────────────────────────────────────────────

def setup_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'train.log')

    logger = logging.getLogger('train')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter('%(asctime)s  %(message)s', datefmt='%H:%M:%S')
    for h in [logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)]:
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


# ── Metrics ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def batch_metrics(pred: torch.Tensor, target: torch.Tensor,
                  img_w: int, img_h: int) -> dict:
    cx_mae = (pred[:, 0] - target[:, 0]).abs().mean().item() * img_w
    cy_mae = (pred[:, 1] - target[:, 1]).abs().mean().item() * img_h

    def corners(b):
        return b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,0]+b[:,2]/2, b[:,1]+b[:,3]/2

    px1,py1,px2,py2 = corners(pred)
    gx1,gy1,gx2,gy2 = corners(target)
    ix    = (torch.min(px2,gx2) - torch.max(px1,gx1)).clamp(0)
    iy    = (torch.min(py2,gy2) - torch.max(py1,gy1)).clamp(0)
    inter = ix * iy
    ap    = ((px2-px1)*(py2-py1)).clamp(0)
    ag    = ((gx2-gx1)*(gy2-gy1)).clamp(0)
    iou   = (inter / (ap + ag - inter + 1e-7)).mean().item()

    return {'cx_mae': cx_mae, 'cy_mae': cy_mae, 'iou': iou}


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    cfg   = load_config()
    t_cfg = cfg['training']
    o_cfg = cfg['output']
    W     = cfg['model']['input_width']
    H     = cfg['model']['input_height']

    os.makedirs(o_cfg['models_dir'],     exist_ok=True)
    os.makedirs(o_cfg['checkpoint_dir'], exist_ok=True)
    logger = setup_logger(o_cfg['log_dir'])

    logger.info('=' * 65)
    logger.info('RobotLocNet v2 (heatmap) — Training')
    logger.info('=' * 65)

    device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device    : {device}')

    train_ds = RobotDetectionDataset(cfg, split='train')
    val_ds   = RobotDetectionDataset(cfg, split='val')
    logger.info(f'Train     : {len(train_ds)} samples')
    logger.info(f'Val       : {len(val_ds)} samples')
    logger.info(f'Heatmap   : {train_ds.hmap_h}×{train_ds.hmap_w}  σ={train_ds.hmap_sigma}px')

    train_dl = DataLoader(train_ds, batch_size=t_cfg['batch_size'],
                          shuffle=True,  num_workers=t_cfg['num_workers'],
                          pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=t_cfg['batch_size'],
                          shuffle=False, num_workers=t_cfg['num_workers'],
                          pin_memory=True)

    model = build_model(cfg).to(device)
    logger.info(f'Params    : {count_params(model):,}')

    opt_cfg   = t_cfg['optimizer']
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=opt_cfg['lr'], weight_decay=opt_cfg['weight_decay']
    )
    sch_cfg   = t_cfg['scheduler']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=sch_cfg['T_max'], eta_min=sch_cfg['eta_min']
    )

    epochs    = t_cfg['epochs']
    grad_clip = t_cfg['gradient_clip']
    lw        = t_cfg['loss_weights']
    best_cx   = float('inf')
    best_path = os.path.join(o_cfg['checkpoint_dir'], 'best.pt')

    hdr = (f"{'Ep':>4}  {'TrLoss':>8}  {'VlLoss':>8}  "
           f"{'CX-MAE':>8}  {'CY-MAE':>8}  {'IoU':>6}  {'LR':>8}")
    logger.info('\n' + hdr)
    logger.info('─' * 65)

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        tr_loss = 0.0
        for imgs, tgts, hmaps in train_dl:
            imgs  = imgs.to(device)
            tgts  = tgts.to(device)
            hmaps = hmaps.to(device)

            optimizer.zero_grad()
            pred, pred_hmap = model(imgs)

            loss = (lw['heatmap']  * F.mse_loss(pred_hmap, hmaps) +
                    lw['centroid'] * F.smooth_l1_loss(pred[:, :2], tgts[:, :2]) +
                    lw['size']     * F.smooth_l1_loss(pred[:, 2:], tgts[:, 2:]))

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_loss += loss.item() * imgs.size(0)
        tr_loss /= len(train_ds)

        # ── Validate ──
        model.eval()
        vl_loss = cx_sum = cy_sum = iou_sum = 0.0
        n_val   = 0
        with torch.no_grad():
            for imgs, tgts, hmaps in val_dl:
                imgs  = imgs.to(device)
                tgts  = tgts.to(device)
                hmaps = hmaps.to(device)
                b     = imgs.size(0)

                # Run in eval — model returns only pred (no heatmap)
                # Switch to train temporarily to get heatmap for val loss
                model.train()
                pred, pred_hmap = model(imgs)
                model.eval()

                vl_loss += (lw['heatmap']  * F.mse_loss(pred_hmap, hmaps) +
                            lw['centroid'] * F.smooth_l1_loss(pred[:, :2], tgts[:, :2]) +
                            lw['size']     * F.smooth_l1_loss(pred[:, 2:], tgts[:, 2:])).item() * b

                m        = batch_metrics(pred, tgts, W, H)
                cx_sum  += m['cx_mae'] * b
                cy_sum  += m['cy_mae'] * b
                iou_sum += m['iou']    * b
                n_val   += b

        vl_loss /= n_val
        cx_mae   = cx_sum  / n_val
        cy_mae   = cy_sum  / n_val
        iou      = iou_sum / n_val

        scheduler.step()
        lr = optimizer.param_groups[0]['lr']

        logger.info(f'{epoch:>4}  {tr_loss:>8.5f}  {vl_loss:>8.5f}  '
                    f'{cx_mae:>8.2f}  {cy_mae:>8.2f}  {iou:>6.4f}  {lr:>8.6f}')

        if cx_mae < best_cx:
            best_cx = cx_mae
            torch.save(model.state_dict(), best_path)

    logger.info(f'\nBest CX-MAE : {best_cx:.2f} px')
    logger.info(f'Checkpoint  : {best_path}')

    # ── Export ONNX (eval mode → single tensor output) ──
    logger.info('\nExporting ONNX...')
    model.load_state_dict(torch.load(best_path, map_location='cpu'))
    model.eval().cpu()

    dummy    = torch.zeros(1, 3, H, W)
    out_path = os.path.join(o_cfg['models_dir'], f"{o_cfg['model_name']}.onnx")
    torch.onnx.export(
        model, dummy, out_path,
        input_names=['image'], output_names=['bbox'],
        dynamic_axes={'image': {0: 'batch'}, 'bbox': {0: 'batch'}},
        opset_version=18,
    )
    logger.info(f'ONNX model  : {out_path}')
    logger.info('Done.')


if __name__ == '__main__':
    train()
