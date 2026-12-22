"""
run_detection.py — run the trained CNN on the triangulation image dataset.

Reads:
    data/triangulation/images/{cam1,cam2,cam3}/NNNNN.jpg
    data/triangulation/gt_poses.json

Writes:
    data/triangulation/samples.json   (GT XYZ + predicted (u,v) per camera)

Usage (from ~/ros2_ws after sourcing venv):
    source ~/ros2_ws/venv/bin/activate
    python -m localization.scripts.run_detection

Optional: --n <max_samples>   (default: all)
          --device <cpu|cuda> (default: auto)
"""

import os
import sys
import json
import argparse

import cv2
import numpy as np
import torch

# ── Paths ──────────────────────────────────────────────────────────────────
_WS = os.path.expanduser('~/ros2_ws')
sys.path.insert(0, _WS)
sys.path.insert(0, os.path.join(_WS, 'training', 'robot_detection'))

from config_loader import load_config as load_cnn_config
from model         import build_model

DATA_DIR      = os.path.join(_WS, 'data', 'triangulation')
IMAGES_DIR    = os.path.join(DATA_DIR, 'images')
GT_PATH       = os.path.join(DATA_DIR, 'gt_poses.json')
SAMPLES_PATH  = os.path.join(DATA_DIR, 'samples.json')
CHECKPOINT    = os.path.join(_WS, 'training', 'robot_detection', 'checkpoints', 'best.pt')

CAMERAS       = ['cam1', 'cam2', 'cam3']
CAM_W, CAM_H  = 640, 480   # original camera resolution
BATCH_SIZE    = 32


# ── Model loading ──────────────────────────────────────────────────────────

def load_model(device: torch.device) -> tuple[torch.nn.Module, int, int]:
    cfg      = load_cnn_config()
    model    = build_model(cfg)
    ckpt     = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt)
    model.eval().to(device)
    cnn_w = cfg['model']['input_width']
    cnn_h = cfg['model']['input_height']
    print(f'Loaded checkpoint: {CHECKPOINT}')
    print(f'CNN input size: {cnn_w}×{cnn_h}')
    return model, cnn_w, cnn_h


# ── Inference ─────────────────────────────────────────────────────────────

def preprocess(img_bgr: np.ndarray, cnn_w: int, cnn_h: int) -> np.ndarray:
    """BGR → resized RGB float32 CHW [0,1]."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (cnn_w, cnn_h), interpolation=cv2.INTER_LINEAR)
    return (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)


@torch.no_grad()
def run_batch(model: torch.nn.Module, batch_np: np.ndarray,
              device: torch.device) -> np.ndarray:
    """Run model on a batch of pre-processed images, return (N, 4) bbox array."""
    t = torch.from_numpy(batch_np).to(device)
    return model(t).cpu().numpy()   # eval mode → single tensor output


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n',      type=int, default=None, help='max samples to process')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f'Device: {device}')

    if not os.path.exists(GT_PATH):
        print(f'ERROR: GT poses not found at {GT_PATH}\n'
              'Run ros2 run camera_system triangulation_dataset_collector first.')
        sys.exit(1)

    with open(GT_PATH) as f:
        gt_data = json.load(f)

    poses      = gt_data['poses']
    sample_ids = sorted(poses.keys())
    if args.n:
        sample_ids = sample_ids[:args.n]

    print(f'Processing {len(sample_ids)} positions...')
    model, cnn_w, cnn_h = load_model(device)

    # Collect all detections camera by camera (batched for speed)
    all_detections = {}   # position_id → {cam: (u, v)}

    for cam in CAMERAS:
        print(f'  {cam} ...', end='', flush=True)
        # Build list of (sample_id, image_path)
        cam_items = []
        for sid in sample_ids:
            p = os.path.join(IMAGES_DIR, cam, f'{sid}.jpg')
            if os.path.exists(p):
                cam_items.append((sid, p))

        # Batch inference
        i = 0
        while i < len(cam_items):
            batch_items = cam_items[i:i + BATCH_SIZE]
            imgs = []
            for _, p in batch_items:
                img = cv2.imread(p)
                if img is None:
                    imgs.append(np.zeros((3, cnn_h, cnn_w), dtype=np.float32))
                else:
                    imgs.append(preprocess(img, cnn_w, cnn_h))
            batch_np = np.stack(imgs, axis=0)
            preds    = run_batch(model, batch_np, device)   # (B, 4)

            for k, (sid, _) in enumerate(batch_items):
                cx_n, cy_n = float(preds[k, 0]), float(preds[k, 1])
                u = cx_n * CAM_W
                v = cy_n * CAM_H
                if sid not in all_detections:
                    all_detections[sid] = {}
                all_detections[sid][cam] = {'u': round(u, 2), 'v': round(v, 2)}

            i += BATCH_SIZE

        print(f' {len(cam_items)} done')

    # Build samples list (only positions where all 3 cameras detected)
    samples = []
    skipped = 0
    for sid in sample_ids:
        dets = all_detections.get(sid, {})
        if len(dets) < len(CAMERAS):
            skipped += 1
            continue
        gt = poses[sid]
        samples.append({
            'id':         int(sid),
            'gt':         {'x': gt['x'], 'y': gt['y'], 'z': gt['z']},
            'detections': dets,
            'images':     {cam: f'{cam}/{sid}.jpg' for cam in CAMERAS},
        })

    output = {
        'info': {
            'n_samples':    len(samples),
            'n_skipped':    skipped,
            'base_link_z':  gt_data['info']['base_link_z'],
        },
        'samples': samples,
    }
    with open(SAMPLES_PATH, 'w') as f:
        json.dump(output, f, indent=2)

    print(f'\nSaved {len(samples)} samples → {SAMPLES_PATH}')
    if skipped:
        print(f'  ({skipped} positions skipped — missing images for some cameras)')
    print('\nDone. Ready to benchmark:')
    print('  python -m localization.benchmark.run_benchmark')


if __name__ == '__main__':
    main()
