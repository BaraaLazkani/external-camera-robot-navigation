"""
eval.py

Evaluates the trained model on the validation set.
Reports centroid MAE in pixels (what matters for triangulation)
and IoU, and shows worst/best predictions visually.

Usage:
    cd ~/ros2_ws/training/robot_detection
    source ~/ros2_ws/venv/bin/activate
    python3 eval.py
"""

import os
import sys
import random

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from config_loader import load_config
from model         import RobotDetectorCNN
from dataset       import RobotDetectionDataset


@torch.no_grad()
def evaluate():
    cfg    = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = RobotDetectorCNN(spatial_pool=cfg['model']['spatial_pool'])
    ckpt  = os.path.join(cfg['output']['checkpoint_dir'], 'best.pt')
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval().to(device)
    print(f'Loaded checkpoint: {ckpt}')

    val_ds = RobotDetectionDataset(cfg, split='val')
    print(f'Val samples: {len(val_ds)}')

    W = cfg['model']['input_width']
    H = cfg['model']['input_height']

    cx_errs, cy_errs, ious = [], [], []
    results = []   # (iou, img_path, pred, target) for visualization

    for i in range(len(val_ds)):
        img_path, (tcx, tcy, tnw, tnh) = val_ds.samples[i]
        tensor, target = val_ds[i]
        pred = model(tensor.unsqueeze(0).to(device))[0].cpu().numpy()

        pcx, pcy, pw, ph = pred
        tcx, tcy, tw, th = target.numpy()

        # Centroid error in pixels
        cx_errs.append(abs(pcx - tcx) * W)
        cy_errs.append(abs(pcy - tcy) * H)

        # IoU
        px1, py1 = pcx - pw/2, pcy - ph/2
        px2, py2 = pcx + pw/2, pcy + ph/2
        gx1, gy1 = tcx - tw/2, tcy - th/2
        gx2, gy2 = tcx + tw/2, tcy + th/2
        ix = max(0, min(px2, gx2) - max(px1, gx1))
        iy = max(0, min(py2, gy2) - max(py1, gy1))
        inter = ix * iy
        union = (pw*ph + tw*th - inter) + 1e-7
        iou   = inter / union
        ious.append(iou)

        results.append((iou, img_path, pred, target.numpy()))

    print(f'\n{"─"*50}')
    print(f'  Centroid MAE X : {np.mean(cx_errs):.1f} px  (std {np.std(cx_errs):.1f})')
    print(f'  Centroid MAE Y : {np.mean(cy_errs):.1f} px  (std {np.std(cy_errs):.1f})')
    print(f'  Mean IoU       : {np.mean(ious):.4f}')
    print(f'  Median IoU     : {np.median(ious):.4f}')
    print(f'  IoU > 0.5      : {np.mean(np.array(ious) > 0.5)*100:.1f}%')
    print(f'  IoU > 0.3      : {np.mean(np.array(ious) > 0.3)*100:.1f}%')
    print(f'{"─"*50}\n')

    # ── Visual inspection: 6 random samples ──
    print('Showing 6 random validation samples.')
    print('GREEN = ground truth,  RED = prediction.  Any key = next, q = quit.\n')

    samples = random.sample(results, min(6, len(results)))
    for iou, img_path, pred, target in samples:
        img = cv2.imread(img_path)
        if img is None:
            continue

        pcx, pcy, pw, ph = pred
        tcx, tcy, tw, th = target

        # Draw GT box (green)
        gx1 = int((tcx - tw/2) * W);  gy1 = int((tcy - th/2) * H)
        gx2 = int((tcx + tw/2) * W);  gy2 = int((tcy + th/2) * H)
        cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
        cv2.circle(img, (int(tcx*W), int(tcy*H)), 4, (0, 255, 0), -1)

        # Draw pred box (red)
        bx1 = int((pcx - pw/2) * W);  by1 = int((pcy - ph/2) * H)
        bx2 = int((pcx + pw/2) * W);  by2 = int((pcy + ph/2) * H)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
        cv2.circle(img, (int(pcx*W), int(pcy*H)), 4, (0, 0, 255), -1)

        cx_err = abs(pcx - tcx) * W
        cy_err = abs(pcy - tcy) * H
        label = f'IoU={iou:.2f}  err=({cx_err:.0f},{cy_err:.0f})px'
        cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow('Eval  (green=GT, red=pred)', img)
        if cv2.waitKey(0) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == '__main__':
    evaluate()
