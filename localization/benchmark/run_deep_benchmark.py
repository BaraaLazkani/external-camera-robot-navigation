"""
run_deep_benchmark.py — benchmark the MultiViewCNN on the held-out test set.

Differences from run_benchmark.py:
  - Loads raw images instead of (u,v) predictions
  - Occlusion: blanks one camera (zeros) instead of dropping a view
  - Noise: Gaussian added to image pixels (σ in [0,1] scale, not pixel coords)
  - Temporal stability: image pixel noise, σ=0.05

Usage (from ~/ros2_ws, venv active):
    python -m localization.benchmark.run_deep_benchmark

Output → localization/runs/<timestamp>_deep/
    results_deep.csv   summary_deep.txt
"""

import os
import sys
import csv
import json
import time

import cv2
import numpy as np

_WS = os.path.expanduser('~/ros2_ws')
sys.path.insert(0, _WS)

from localization.core.projection import load_config
import localization.methods.deep as deep_mod

CAMERAS    = ['cam1', 'cam2', 'cam3']
NOISE_SIGMAS = [0.02, 0.05, 0.10, 0.20]   # fraction of max intensity
TEMP_SIGMA   = 0.05
TEMP_TRIALS  = 200   # MC trials per position for temporal stability
INF_WARMUP   = 20
INF_REPEATS  = 200


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_test_images(cfg: dict) -> tuple[list, np.ndarray]:
    """
    Returns
    -------
    test_imgs : list of N × 3 BGR arrays (original resolution, already from disk)
    gt_arr    : (N, 3) ground-truth XYZ
    """
    data_dir = os.path.expanduser(cfg['paths']['data_dir'])
    with open(os.path.join(data_dir, 'samples.json')) as f:
        data = json.load(f)

    samples = data['samples']
    n       = len(samples)
    rng     = np.random.default_rng(cfg['dataset']['seed'])
    perm    = rng.permutation(n)
    n_test  = max(1, int(n * cfg['dataset']['test_fraction']))
    test_idx = set(perm[:n_test].tolist())

    images_dir = os.path.join(data_dir, 'images')
    test_imgs, gt_list = [], []

    for i, s in enumerate(samples):
        if i not in test_idx:
            continue
        cams = []
        for cam in CAMERAS:
            path = os.path.join(images_dir, s['images'][cam])
            img  = cv2.imread(path)
            cams.append(img if img is not None
                        else np.zeros((480, 640, 3), dtype=np.uint8))
        test_imgs.append(cams)
        gt_list.append([s['gt']['x'], s['gt']['y'], s['gt']['z']])

    return test_imgs, np.array(gt_list, dtype=np.float64)


# ── Metric helpers ────────────────────────────────────────────────────────────

def _rmse_cm(preds: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((preds - gt) ** 2, axis=1))) * 100)

def _mae_cm(preds: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(preds - gt, axis=1)) * 100)

def _add_img_noise(imgs: list, sigma: float, rng: np.random.Generator) -> list:
    """Add Gaussian noise (σ in [0,1] float scale) to a list of BGR uint8 images."""
    noisy = []
    for img in imgs:
        f    = img.astype(np.float32) / 255.0
        f    = f + rng.normal(0.0, sigma, size=f.shape).astype(np.float32)
        noisy.append((np.clip(f, 0, 1) * 255).astype(np.uint8))
    return noisy


# ── Run one condition ─────────────────────────────────────────────────────────

def _run(test_imgs: list, gt_arr: np.ndarray, z_prior, fn=deep_mod.triangulate):

    # ── Forward pass ─────────────────────────────────────────────────────────
    preds = np.array([fn(None, None, z_prior, imgs=cams) for cams in test_imgs])

    # ── Inference time ────────────────────────────────────────────────────────
    sample0 = test_imgs[0]
    for _ in range(INF_WARMUP):
        fn(None, None, z_prior, imgs=sample0)
    t0 = time.perf_counter()
    for i in range(INF_REPEATS):
        fn(None, None, z_prior, imgs=test_imgs[i % len(test_imgs)])
    inf_ms = (time.perf_counter() - t0) / INF_REPEATS * 1000

    # ── Computational cost ────────────────────────────────────────────────────
    t0 = time.perf_counter()
    for cams in test_imgs:
        fn(None, None, z_prior, imgs=cams)
    cost_ms = (time.perf_counter() - t0) / len(test_imgs) * 1000

    # ── Occlusion (blank one camera at a time) ────────────────────────────────
    blank = np.zeros_like(test_imgs[0][0])
    occ_rmses = []
    for drop in range(3):
        p = []
        for cams in test_imgs:
            occ = [blank if j == drop else cams[j] for j in range(3)]
            p.append(fn(None, None, z_prior, imgs=occ))
        occ_rmses.append(_rmse_cm(np.array(p), gt_arr))
    occ_rmse = float(np.mean(occ_rmses))

    # ── Noise robustness ──────────────────────────────────────────────────────
    rng = np.random.default_rng(0)
    noise_rmses = {}
    for sig in NOISE_SIGMAS:
        p = []
        for cams in test_imgs:
            noisy = _add_img_noise(cams, sig, rng)
            p.append(fn(None, None, z_prior, imgs=noisy))
        noise_rmses[sig] = _rmse_cm(np.array(p), gt_arr)

    # ── Temporal stability (first 50 positions, TEMP_TRIALS trials each) ──────
    rng2    = np.random.default_rng(1)
    std_per_pos = []
    for cams in test_imgs[:50]:
        trials = []
        for _ in range(TEMP_TRIALS):
            noisy = _add_img_noise(cams, TEMP_SIGMA, rng2)
            trials.append(fn(None, None, z_prior, imgs=noisy))
        trials = np.array(trials)   # (TEMP_TRIALS, 3)
        # std of 3D position: sqrt(mean(variance per position))
        std_per_pos.append(np.sqrt(np.mean(np.var(trials, axis=0))) * 100)
    temp_std = float(np.mean(std_per_pos))

    row = {
        'method':            'DeepCNN',
        'z_prior':           z_prior is not None,
        'RMSE_cm':           _rmse_cm(preds, gt_arr),
        'MAE_cm':            _mae_cm(preds, gt_arr),
        'InfTime_ms':        inf_ms,
        'OcclusionRMSE_cm':  occ_rmse,
        'TemporalStd_cm':    temp_std,
        'CompCost_ms':       cost_ms,
    }
    for sig in NOISE_SIGMAS:
        row[f'NoiseRMSE_cm_{sig}'] = noise_rmses[sig]
    return row


# ── Output helpers ────────────────────────────────────────────────────────────

def _summary(rows: list[dict]) -> str:
    hdr  = (f"{'Method':<12} {'Z-prior':<8} {'RMSE':>8} {'MAE':>8}"
            f" {'Inf':>8} {'Occ':>8} {'Temp':>8} {'Cost':>8}")
    sep  = '─' * len(hdr)
    lines = [sep, hdr, sep]
    for r in rows:
        lines.append(
            f"{r['method']:<12} {'yes' if r['z_prior'] else 'no':<8}"
            f" {r['RMSE_cm']:>8.2f} {r['MAE_cm']:>8.2f}"
            f" {r['InfTime_ms']:>8.3f} {r['OcclusionRMSE_cm']:>8.2f}"
            f" {r['TemporalStd_cm']:>8.2f} {r['CompCost_ms']:>8.3f}"
        )
    lines.append(sep)
    lines.append('Units: cm for distances, ms for timing')
    lines.append(f'Noise sigmas in image intensity [0,1]: {NOISE_SIGMAS}')
    return '\n'.join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    cfg = load_config()
    z0  = cfg['robot']['base_link_z']

    print('Loading test images from disk...')
    test_imgs, gt_arr = _load_test_images(cfg)
    print(f'  Test set: {len(test_imgs)} samples')

    ts      = time.strftime('%Y-%m-%d_%H-%M-%S')
    run_dir = os.path.expanduser(
        os.path.join(cfg['paths']['runs_dir'], ts + '_deep'))
    os.makedirs(run_dir, exist_ok=True)

    rows = []
    for z_prior in (None, z0):
        label = 'Z-prior' if z_prior else 'unconstrained'
        print(f'\n  Benchmarking DeepCNN ({label}) ...')
        row = _run(test_imgs, gt_arr, z_prior)
        rows.append(row)
        print(f'    RMSE = {row["RMSE_cm"]:.2f} cm'
              f'   MAE = {row["MAE_cm"]:.2f} cm'
              f'   Inf = {row["InfTime_ms"]:.3f} ms')

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = os.path.join(run_dir, 'results_deep.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'\nSaved: {csv_path}')

    # ── Save summary ──────────────────────────────────────────────────────────
    summary = _summary(rows)
    sum_path = os.path.join(run_dir, 'summary_deep.txt')
    with open(sum_path, 'w') as f:
        f.write(summary + '\n')
    print(f'Saved: {sum_path}')
    print('\n' + summary)


if __name__ == '__main__':
    main()
