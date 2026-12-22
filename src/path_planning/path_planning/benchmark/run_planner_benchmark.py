"""
benchmark/run_planner_benchmark.py

Off-line benchmark: runs all 6 planners on the same grid + start/goal pairs.
Records path length, plan time, node expansions (where applicable), success
rate, min clearance.

Output: path_planning/runs/<timestamp>_benchmark/
    results.csv
    summary.txt
    planner_comparison.png
    paths_visualization.png

Usage
-----
    # From the workspace root:
    source install/setup.bash
    python3 -m path_planning.benchmark.run_planner_benchmark
"""

import sys
import os
import time
import csv
import math
import datetime
from typing import List, Tuple

import numpy as np

# Make sure workspace is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..'))

from mapping.occupancy_grid import OccupancyGrid
from path_planning.planners import smoothing


# ── Arena config (matches map_params.yaml) ────────────────────────────────────

GRID_CFG = {
    'arena': {'x_min': -4.0, 'x_max': 4.0, 'y_min': -4.0, 'y_max': 4.0},
    'resolution': 0.05,
    'inflation_radius': 0.20,
    'obstacles': [
        {'x':  2.0, 'y':  1.5, 'size': 0.4},
        {'x': -2.0, 'y':  2.0, 'size': 0.4},
        {'x':  0.5, 'y': -2.5, 'size': 0.4},
    ],
}

SMOOTH_CFG = {
    'los_samples': 25, 'w_data': 0.3, 'w_smooth': 0.5,
    'smooth_iter': 500, 'resample_spacing': 0.10, 'min_turning_radius': 0.52,
}

# Start/goal pairs for the benchmark
SCENARIOS = [
    ((-3.0, -3.0), (3.0, 3.0)),    # long diagonal, crosses all obstacles
    ((-3.0,  3.0), (3.0, -3.0)),   # opposite diagonal
    (( 0.0, -3.5), (0.0,  3.5)),   # straight through centre
    ((-3.5,  0.0), (3.5,  0.0)),   # lateral
    (( 1.0, -3.0), (-1.0, 3.0)),   # near obstacle at (0.5,-2.5)
    ((-3.0, -1.0), (3.0,  1.0)),   # near obstacle at (-2.0, 2.0)
]

PLANNERS = ['astar', 'dijkstra', 'rrt', 'rrt_star', 'potential_field', 'dstar_lite']


def run():
    import importlib

    grid = OccupancyGrid.from_config(GRID_CFG)

    results = []
    for scenario_idx, (start, goal) in enumerate(SCENARIOS):
        for planner_name in PLANNERS:
            mod = importlib.import_module(f'path_planning.planners.{planner_name}')

            # Run planner
            t0 = time.perf_counter()
            try:
                raw = mod.plan(grid, start, goal)
            except Exception as e:
                raw = []
                print(f'[ERROR] {planner_name} scenario {scenario_idx}: {e}')
            t1 = time.perf_counter()
            plan_ms = (t1 - t0) * 1000.0

            success = len(raw) > 0

            if success:
                # Smooth
                t2 = time.perf_counter()
                smooth = smoothing.smooth_path(raw, grid, SMOOTH_CFG)
                t3 = time.perf_counter()
                smooth_ms = (t3 - t2) * 1000.0

                raw_len    = _path_length(raw)
                smooth_len = _path_length(smooth)
                clearance  = _min_clearance(smooth, grid)
            else:
                smooth = []
                smooth_ms  = 0.0
                raw_len    = 0.0
                smooth_len = 0.0
                clearance  = 0.0

            row = {
                'scenario':    scenario_idx,
                'start':       f'{start}',
                'goal':        f'{goal}',
                'planner':     planner_name,
                'success':     int(success),
                'raw_pts':     len(raw),
                'smooth_pts':  len(smooth),
                'raw_len_cm':  round(raw_len * 100, 2),
                'smooth_len_cm': round(smooth_len * 100, 2),
                'plan_ms':     round(plan_ms, 2),
                'smooth_ms':   round(smooth_ms, 2),
                'clearance_cm': round(clearance * 100, 2),
            }
            results.append((row, raw, smooth, start, goal))
            status = 'OK' if success else 'FAIL'
            print(f'  [{status}] {planner_name:18s} sc={scenario_idx}  '
                  f'len={smooth_len*100:6.1f} cm  '
                  f'plan={plan_ms:6.1f} ms  '
                  f'clearance={clearance*100:.1f} cm')

    _save_results(results, grid)


def _path_length(path):
    d = 0.0
    for i in range(1, len(path)):
        d += math.hypot(path[i][0]-path[i-1][0], path[i][1]-path[i-1][1])
    return d


def _min_clearance(path, grid):
    """Minimum distance from any waypoint to the nearest obstacle cell."""
    min_c = float('inf')
    for x, y in path:
        cell = grid.world_to_cell(x, y)
        if cell is None:
            continue
        r, c = cell
        # Search nearby cells
        radius_cells = 20
        for dr in range(-radius_cells, radius_cells+1):
            for dc in range(-radius_cells, radius_cells+1):
                nr, nc = r+dr, c+dc
                rows, cols = grid.data.shape
                if 0 <= nr < rows and 0 <= nc < cols and grid.data[nr, nc] == 100:
                    wx, wy = grid.cell_to_world(nr, nc)
                    d = math.hypot(x-wx, y-wy)
                    if d < min_c:
                        min_c = d
    return min_c if min_c < float('inf') else 0.0


def _save_results(results, grid):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tag     = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    out_dir = os.path.join('path_planning', 'runs', f'{tag}_benchmark')
    os.makedirs(out_dir, exist_ok=True)

    rows_only = [r for r, *_ in results]

    # CSV
    csv_path = os.path.join(out_dir, 'results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows_only[0].keys())
        writer.writeheader()
        writer.writerows(rows_only)

    # Summary
    _write_summary(rows_only, out_dir)

    # Comparison plot
    _plot_comparison(rows_only, out_dir)

    # Path visualization
    _plot_paths(results, grid, out_dir)

    print(f'\nResults saved to {out_dir}/')


def _write_summary(rows, out_dir):
    lines = ['Planner Benchmark Summary', '=' * 50, '']
    for planner in PLANNERS:
        p_rows = [r for r in rows if r['planner'] == planner]
        success = sum(r['success'] for r in p_rows)
        if success > 0:
            ok = [r for r in p_rows if r['success']]
            avg_len   = sum(r['smooth_len_cm'] for r in ok) / len(ok)
            avg_plan  = sum(r['plan_ms'] for r in ok) / len(ok)
            avg_clear = sum(r['clearance_cm'] for r in ok) / len(ok)
        else:
            avg_len = avg_plan = avg_clear = 0.0
        lines.append(
            f'{planner:20s}  success={success}/{len(SCENARIOS)}  '
            f'avg_len={avg_len:.1f} cm  '
            f'avg_plan={avg_plan:.1f} ms  '
            f'avg_clearance={avg_clear:.1f} cm'
        )
    summary_path = os.path.join(out_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


def _plot_comparison(rows, out_dir):
    import matplotlib.pyplot as plt

    planners = PLANNERS
    metrics  = ['smooth_len_cm', 'plan_ms', 'clearance_cm']
    titles   = ['Path Length (cm)', 'Plan Time (ms)', 'Min Clearance (cm)']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, title in zip(axes, metrics, titles):
        vals = []
        for p in planners:
            p_ok = [r[metric] for r in rows if r['planner'] == p and r['success']]
            vals.append(sum(p_ok)/len(p_ok) if p_ok else 0)
        bars = ax.bar(range(len(planners)), vals,
                      color=['#2196F3','#4CAF50','#FF9800','#9C27B0','#F44336','#00BCD4'])
        ax.set_xticks(range(len(planners)))
        ax.set_xticklabels(planners, rotation=25, ha='right', fontsize=9)
        ax.set_title(title)
        ax.set_ylabel(title)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=8)

    fig.suptitle('Path Planner Benchmark (6 scenarios, 6 planners)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'planner_comparison.png'), dpi=150)
    plt.close(fig)


def _plot_paths(results, grid, out_dir):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for pi, planner_name in enumerate(PLANNERS):
        ax = axes[pi]
        # Draw grid obstacles
        data = grid.data
        rows_g, cols_g = data.shape
        xs, ys = [], []
        for r in range(rows_g):
            for c in range(cols_g):
                if data[r, c] == 100:
                    wx, wy = grid.cell_to_world(r, c)
                    xs.append(wx); ys.append(wy)
        if xs:
            ax.scatter(xs, ys, c='gray', s=1, alpha=0.3, label='obstacles')

        # Draw paths for this planner
        colors = plt.cm.tab10(np.linspace(0, 1, len(SCENARIOS)))
        for row, raw, smooth, start, goal in results:
            if row['planner'] != planner_name:
                continue
            sc_idx = int(row['scenario'])
            if smooth:
                sx, sy = zip(*smooth)
                ax.plot(sx, sy, color=colors[sc_idx], lw=1.5, alpha=0.8)
            ax.plot(*start, 'go', ms=6)
            ax.plot(*goal,  'r*', ms=8)

        ax.set_xlim(-4.2, 4.2); ax.set_ylim(-4.2, 4.2)
        ax.set_aspect('equal')
        ax.set_title(planner_name, fontsize=11)
        ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
        ax.grid(True, alpha=0.3)

    fig.suptitle('Planned Paths — All Planners (6 scenarios)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'paths_visualization.png'), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    print('Running planner benchmark...')
    run()
