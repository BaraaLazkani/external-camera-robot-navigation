"""
plot_results.py — generate charts from benchmark results.

Usage:
    python -m localization.benchmark.plot_results [--run <run_dir>]

If --run is not given, uses the latest run in localization/runs/.
Saves PNGs into the run directory.
"""

import os
import sys
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


_WS = os.path.expanduser('~/ros2_ws')
RUNS_DIR = os.path.join(_WS, 'localization', 'runs')


def _latest_run() -> str:
    runs = sorted([
        d for d in os.listdir(RUNS_DIR)
        if os.path.isdir(os.path.join(RUNS_DIR, d))
    ])
    if not runs:
        raise RuntimeError(f'No run directories found in {RUNS_DIR}')
    return os.path.join(RUNS_DIR, runs[-1])


def _load_csv(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _label(row: dict) -> str:
    prior = '+Z' if row['z_prior'] == 'True' else ''
    return f"{row['method']}{prior}"


# ─── Bar-chart helper ─────────────────────────────────────────────────────────

def _bar_chart(ax, labels: list, values: list, ylabel: str, title: str,
               color_cycle=None):
    x   = np.arange(len(labels))
    cols = color_cycle or plt.rcParams['axes.prop_cycle'].by_key()['color']
    bars = ax.bar(x, values, color=[cols[i % len(cols)] for i in range(len(labels))],
                  edgecolor='black', linewidth=0.6, width=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# ─── Plot functions ───────────────────────────────────────────────────────────

def plot_main_metrics(rows: list[dict], run_dir: str):
    labels  = [_label(r) for r in rows]
    metrics = [
        ('RMSE_cm',           '3D RMSE (cm)',         'Position RMSE'),
        ('MAE_cm',            'MAE (cm)',              'Mean Abs. Error'),
        ('OcclusionRMSE_cm',  'Occlusion RMSE (cm)',  'Occlusion Robustness'),
        ('TemporalStd_cm',    'Temporal Std (cm)',     'Temporal Stability'),
        ('InfTime_ms',        'Inference Time (ms)',   'Inference Time'),
        ('CompCost_ms',       'Cost (ms/frame)',       'Computational Cost'),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for ax, (key, ylabel, title) in zip(axes, metrics):
        values = [float(r[key]) for r in rows]
        _bar_chart(ax, labels, values, ylabel, title)
    fig.suptitle('Triangulation Method Comparison', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = os.path.join(run_dir, 'metrics_comparison.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


def plot_noise_curve(noise_rows: list[dict], run_dir: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in noise_rows:
        label  = _label(row)
        sigmas = sorted([float(k.split('_')[1]) for k in row if k.startswith('sigma_')])
        rmses  = [float(row[f'sigma_{s}']) for s in sigmas]
        ls     = '--' if row['z_prior'] == 'True' else '-'
        ax.plot(sigmas, rmses, marker='o', linestyle=ls, label=label)
    ax.set_xlabel('Noise σ (pixels)', fontsize=10)
    ax.set_ylabel('RMSE (cm)', fontsize=10)
    ax.set_title('Noise Robustness: RMSE vs Gaussian Pixel Noise', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    out = os.path.join(run_dir, 'noise_curve.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


def plot_error_histogram(rows: list[dict], run_dir: str):
    """Placeholder — per-position error histograms require the raw prediction data."""
    pass


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default=None, help='Path to a specific run directory')
    args = parser.parse_args()

    run_dir = args.run or _latest_run()
    print(f'Plotting results from: {run_dir}')

    results_path = os.path.join(run_dir, 'results.csv')
    noise_path   = os.path.join(run_dir, 'noise_curve.csv')

    if not os.path.exists(results_path):
        print(f'ERROR: {results_path} not found. Run run_benchmark.py first.')
        sys.exit(1)

    rows       = _load_csv(results_path)
    noise_rows = _load_csv(noise_path) if os.path.exists(noise_path) else []

    plot_main_metrics(rows, run_dir)
    if noise_rows:
        plot_noise_curve(noise_rows, run_dir)


if __name__ == '__main__':
    main()
