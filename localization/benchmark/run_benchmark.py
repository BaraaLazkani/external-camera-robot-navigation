"""
run_benchmark.py — benchmark all triangulation methods on the evaluation set.

Usage (from ~/ros2_ws):
    source venv/bin/activate
    python -m localization.benchmark.run_benchmark

Outputs (to localization/runs/<timestamp>/):
    results.csv       — one row per method × prior condition, all 7 metrics
    noise_curve.csv   — noise RMSE per sigma per method
    summary.txt       — human-readable table
"""

import os
import sys
import csv
import json
import time
import textwrap
import numpy as np
import yaml

# Allow running from any directory inside the workspace
_WS = os.path.expanduser('~/ros2_ws')
sys.path.insert(0, _WS)

from localization.core.projection import load_config, load_projection_matrices
from localization.benchmark.metrics import (
    rmse_cm, mae_cm, inference_time_ms, computational_cost_ms,
    occlusion_robustness_cm, noise_robustness_curve, temporal_stability_cm,
)
import localization.methods.dlt      as dlt_mod
import localization.methods.midpoint as midpoint_mod
import localization.methods.optimal  as optimal_mod
import localization.methods.mlp      as mlp_mod

_MLP_CKPT = os.path.join(_WS, 'training', 'regression', 'checkpoints', 'best.pt')

METHODS = {
    'DLT':     dlt_mod.triangulate,
    'Midpoint': midpoint_mod.triangulate,
    'Optimal':  optimal_mod.triangulate,
}

if os.path.exists(_MLP_CKPT):
    METHODS['MLP'] = mlp_mod.triangulate
else:
    print('MLP checkpoint not found — skipping MLP (run python -m training.regression.train first).')


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_dataset(cfg: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load the test split from samples.json.

    Returns
    -------
    uvs_arr  : (N, n_cams, 2)   pixel observations
    gt_arr   : (N, 3)           ground-truth world XYZ
    cam_order: list of camera names in the order used for axis 1
    """
    data_dir   = os.path.expanduser(cfg['paths']['data_dir'])
    samples_path = os.path.join(data_dir, 'samples.json')
    if not os.path.exists(samples_path):
        raise FileNotFoundError(
            f'samples.json not found at {samples_path}\n'
            'Run the triangulation_dataset_collector and '
            'localization/scripts/run_detection.py first.'
        )

    with open(samples_path) as f:
        data = json.load(f)

    cam_order = sorted(cfg['cameras'])
    samples   = data['samples']

    rng = np.random.default_rng(cfg['dataset']['seed'])
    n   = len(samples)
    idx = rng.permutation(n)
    n_test = max(1, int(n * cfg['dataset']['test_fraction']))
    test_idx = set(idx[:n_test].tolist())

    uvs_list, gt_list = [], []
    for i, s in enumerate(samples):
        if i not in test_idx:
            continue
        uvs = np.array([[s['detections'][c]['u'], s['detections'][c]['v']]
                        for c in cam_order], dtype=np.float64)   # (n_cams, 2)
        gt  = np.array([s['gt']['x'], s['gt']['y'], s['gt']['z']], dtype=np.float64)
        uvs_list.append(uvs)
        gt_list.append(gt)

    return np.array(uvs_list), np.array(gt_list), cam_order


# ── Benchmarking ──────────────────────────────────────────────────────────────

def _run_method(name: str, fn, uvs_arr: np.ndarray, Ps: np.ndarray,
                gt_arr: np.ndarray, z_prior: float | None,
                bench_cfg: dict) -> dict:
    """Run all 7 metrics for one method × prior condition."""
    uvs_list = list(uvs_arr)

    # Forward pass over the test set
    preds = np.array([fn(uvs, Ps, z_prior) for uvs in uvs_list])

    return {
        'method':     name,
        'z_prior':    z_prior is not None,
        'RMSE_cm':    rmse_cm(preds, gt_arr),
        'MAE_cm':     mae_cm(preds, gt_arr),
        'InfTime_ms': inference_time_ms(
            fn, uvs_list, Ps, z_prior,
            warmup=bench_cfg['inference_warmup'],
            repeats=bench_cfg['inference_repeats'],
        ),
        'OcclusionRMSE_cm': occlusion_robustness_cm(
            fn, uvs_list, Ps, gt_arr, z_prior
        ),
        'TemporalStd_cm': temporal_stability_cm(
            fn, uvs_list[:50], Ps, z_prior,     # subset for speed
            sigma_px=bench_cfg['temporal_sigma_px'],
            n_trials=bench_cfg['temporal_trials'],
        ),
        'CompCost_ms': computational_cost_ms(fn, uvs_list, Ps, z_prior),
    }


def _run_noise_curve(name: str, fn, uvs_arr: np.ndarray, Ps: np.ndarray,
                     gt_arr: np.ndarray, z_prior: float | None,
                     sigmas: list[float]) -> dict:
    """Run noise robustness curve for one method × prior condition."""
    curve = noise_robustness_curve(fn, list(uvs_arr), Ps, gt_arr, z_prior, sigmas)
    row   = {'method': name, 'z_prior': z_prior is not None}
    row.update({f'sigma_{s}': v for s, v in curve.items()})
    return row


# ── Output helpers ────────────────────────────────────────────────────────────

def _summary_table(rows: list[dict]) -> str:
    hdr  = f"{'Method':<16} {'Z-prior':<8} {'RMSE':>8} {'MAE':>8} {'Inf':>8} {'Occ':>8} {'Noise@3':>9} {'Temp':>8} {'Cost':>8}"
    sep  = '─' * len(hdr)
    lines = [sep, hdr, sep]
    for r in rows:
        # Noise RMSE at σ=3 (or closest key)
        noise_at_3 = r.get('NoiseRMSE_cm_3.0', r.get('NoiseRMSE_cm_3', None))
        noise_str  = f'{float(noise_at_3):8.2f}' if noise_at_3 is not None else '       —'
        def _fmt(val, fmt='.2f'):
            v = float(val)
            return f'{v:>8{fmt}}' if not np.isnan(v) else '       —'

        lines.append(
            f"{r['method']:<16} {'yes' if r['z_prior'] else 'no':<8}"
            f" {_fmt(r['RMSE_cm'])}"
            f" {_fmt(r['MAE_cm'])}"
            f" {_fmt(r['InfTime_ms'], '.3f')}"
            f" {_fmt(r['OcclusionRMSE_cm'])}"
            f" {noise_str}"
            f" {_fmt(r['TemporalStd_cm'])}"
            f" {_fmt(r['CompCost_ms'], '.3f')}"
        )
    lines.append(sep)
    lines.append('Units: RMSE/MAE/Occ/Temp/Noise in cm, timing in ms')
    return '\n'.join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    cfg = load_config()
    bench_cfg = cfg['benchmark']
    z0        = cfg['robot']['base_link_z']
    sigmas    = bench_cfg['noise_sigma_px']

    print('Loading projection matrices...')
    Ps_dict = load_projection_matrices(cfg['paths']['projection_matrices'])

    print('Loading evaluation dataset...')
    uvs_arr, gt_arr, cam_order = _load_dataset(cfg)
    n_test = len(uvs_arr)
    print(f'  Test set: {n_test} samples   Cameras: {cam_order}')

    # Build ordered Ps array aligned with cam_order
    Ps = np.stack([Ps_dict[c] for c in cam_order], axis=0)   # (n_cams, 3, 4)

    # Output directory
    ts       = time.strftime('%Y-%m-%d_%H-%M-%S')
    tag      = '_all' if 'MLP' in METHODS else '_classical'
    run_dir  = os.path.expanduser(os.path.join(cfg['paths']['runs_dir'], ts + tag))
    os.makedirs(run_dir, exist_ok=True)

    main_rows, noise_rows = [], []

    for method_name, fn in METHODS.items():
        for z_prior in (None, z0):
            label = f'{method_name} ({"Z-prior" if z_prior else "unconstrained"})'
            print(f'\n  Benchmarking {label} ...')

            row = _run_method(method_name, fn, uvs_arr, Ps, gt_arr, z_prior, bench_cfg)
            main_rows.append(row)

            n_row = _run_noise_curve(method_name, fn, uvs_arr, Ps, gt_arr, z_prior, sigmas)
            # Add individual sigma values under a consistent key
            for s in sigmas:
                row[f'NoiseRMSE_cm_{s}'] = n_row[f'sigma_{s}']
            noise_rows.append(n_row)

            print(f'    RMSE = {row["RMSE_cm"]:.2f} cm   MAE = {row["MAE_cm"]:.2f} cm'
                  f'   Inf = {row["InfTime_ms"]:.3f} ms')

    # Write results.csv
    csv_path = os.path.join(run_dir, 'results.csv')
    fieldnames = list(main_rows[0].keys())
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(main_rows)
    print(f'\nSaved: {csv_path}')

    # Write noise_curve.csv
    noise_path = os.path.join(run_dir, 'noise_curve.csv')
    noise_fields = list(noise_rows[0].keys())
    with open(noise_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=noise_fields)
        w.writeheader()
        w.writerows(noise_rows)
    print(f'Saved: {noise_path}')

    # Write summary.txt
    summary_path = os.path.join(run_dir, 'summary.txt')
    summary      = _summary_table(main_rows)
    with open(summary_path, 'w') as f:
        f.write(summary + '\n')
    print(f'Saved: {summary_path}')
    print('\n' + summary)


if __name__ == '__main__':
    main()
