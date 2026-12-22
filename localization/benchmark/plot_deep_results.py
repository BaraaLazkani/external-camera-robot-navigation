"""
plot_deep_results.py — generate charts for the deep learning benchmark.

Produces two PNGs in the deep run directory:
  all_methods_rmse.png   — RMSE bar chart for all 5 methods (classical+MLP+DeepCNN)
  deep_noise_curve.png   — image-noise RMSE curve for DeepCNN

Usage:
    python -m localization.benchmark.plot_deep_results [--deep-run <dir>] [--all-run <dir>]
"""

import os
import sys
import csv
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_WS      = os.path.expanduser('~/ros2_ws')
RUNS_DIR = os.path.join(_WS, 'localization', 'runs')


def _latest(tag_substr: str) -> str:
    runs = sorted([
        d for d in os.listdir(RUNS_DIR)
        if os.path.isdir(os.path.join(RUNS_DIR, d)) and tag_substr in d
    ])
    if not runs:
        raise RuntimeError(f'No run with "{tag_substr}" found in {RUNS_DIR}')
    return os.path.join(RUNS_DIR, runs[-1])


def _load(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _bar_chart(ax, labels, values, ylabel, title, colors=None, annotate=True):
    x    = np.arange(len(labels))
    cols = colors or plt.cm.tab10.colors
    bars = ax.bar(x, values,
                  color=[cols[i % len(cols)] for i in range(len(labels))],
                  edgecolor='black', linewidth=0.6, width=0.6)
    if annotate:
        top = max(values)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + top * 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# ── Plot 1: all-methods RMSE comparison ──────────────────────────────────────

def plot_all_methods(all_rows: list[dict], deep_rows: list[dict],
                     run_dir: str):
    """Bar chart: RMSE (no-prior) and RMSE (Z-prior) for every method."""

    # Collect one no-prior and one z-prior row per method from classical+MLP run
    method_order = ['DLT', 'Midpoint', 'Optimal', 'MLP', 'DeepCNN']
    source = {}
    for r in all_rows + deep_rows:
        m = r['method']
        if m not in source:
            source[m] = {'no': None, 'z': None}
        key = 'z' if r['z_prior'] in ('True', 'true', '1') else 'no'
        source[m][key] = float(r['RMSE_cm'])

    labels_no = [m for m in method_order if source.get(m, {}).get('no') is not None]
    labels_z  = [m for m in method_order if source.get(m, {}).get('z')  is not None]
    vals_no   = [source[m]['no'] for m in labels_no]
    vals_z    = [source[m]['z']  for m in labels_z]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    _bar_chart(ax1, labels_no, vals_no, '3D RMSE (cm)', 'Unconstrained RMSE')
    _bar_chart(ax2, labels_z,  vals_z,  '3D RMSE (cm)', 'RMSE with Z-floor Prior')

    fig.suptitle('3-D Position Estimation: All Methods Comparison',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(run_dir, 'all_methods_rmse.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


# ── Plot 2: image-noise curve for DeepCNN ────────────────────────────────────

def plot_deep_noise(deep_rows: list[dict], run_dir: str):
    """RMSE vs image-intensity noise sigma for DeepCNN."""
    NOISE_SIGMAS = [0.02, 0.05, 0.10, 0.20]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors

    for i, row in enumerate(deep_rows):
        label = 'DeepCNN+Z' if row['z_prior'] in ('True','true','1') else 'DeepCNN'
        rmses = [float(row[f'NoiseRMSE_cm_{s}']) for s in NOISE_SIGMAS]
        ls    = '--' if row['z_prior'] in ('True','true','1') else '-'
        ax.plot(NOISE_SIGMAS, rmses, marker='o', linestyle=ls,
                color=colors[i], label=label, linewidth=1.8)

    # Reference line: clean RMSE
    clean_no = float(next(r for r in deep_rows
                          if r['z_prior'] not in ('True','true','1'))['RMSE_cm'])
    ax.axhline(clean_no, color='grey', linestyle=':', linewidth=1,
               label=f'Clean baseline ({clean_no:.2f} cm)')

    ax.set_xlabel('Image noise $\\sigma$ (fraction of max intensity)', fontsize=10)
    ax.set_ylabel('RMSE (cm)', fontsize=10)
    ax.set_title('DeepCNN: RMSE vs Image Noise', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    out = os.path.join(run_dir, 'deep_noise_curve.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deep-run', default=None)
    parser.add_argument('--all-run',  default=None)
    args = parser.parse_args()

    deep_run = args.deep_run or _latest('_deep')
    all_run  = args.all_run  or _latest('_all')
    print(f'Deep run : {deep_run}')
    print(f'All run  : {all_run}')

    deep_rows = _load(os.path.join(deep_run, 'results_deep.csv'))
    all_rows  = _load(os.path.join(all_run,  'results.csv'))

    plot_all_methods(all_rows, deep_rows, deep_run)
    plot_deep_noise(deep_rows, deep_run)


if __name__ == '__main__':
    main()
