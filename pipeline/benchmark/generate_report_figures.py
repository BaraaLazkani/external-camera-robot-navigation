#!/usr/bin/env python3
"""
generate_report_figures.py
==========================

Generates every table (CSV) and every plot (PNG) for the Steps 8-12
navigation benchmark report (occupancy grid -> 6 planners -> 2 controllers).

Run from ~/ros2_ws:

    python3 pipeline/benchmark/generate_report_figures.py

Inputs
------
- pipeline/runs/2026-06-10_16-40-08_nav_benchmark/results.csv  (36 trials)
- Per-trial planner log data (plan_ms, smooth_ms, point counts, raw/smooth
  path lengths) hardcoded below, extracted from log_*_<planner>_<ctrl>.txt.

Outputs
-------
- pipeline/runs/2026-06-10_16-40-08_nav_benchmark/tables/t01..t08*.csv
- pipeline/runs/2026-06-10_16-40-08_nav_benchmark/plots/p01..p21*.png

Metric conventions (following PathBench-style planner benchmarks and
Pure-Pursuit/Stanley comparison studies):
- distances in cm, planning/smoothing time in ms, mission time in s
- CTE = cross-track error (lateral deviation from the smoothed reference path)
- steer_rate = mean |d(delta)/dt| in rad/s (steering effort / smoothness)
- path_ratio = driven path length / straight-line start-to-goal distance
- SPL = Success weighted by (normalised inverse) Path Length
        (Anderson et al., "On Evaluation of Embodied Navigation Agents")
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

RUN_DIR = os.path.join("pipeline", "runs", "2026-06-10_16-40-08_nav_benchmark")
RESULTS_CSV = os.path.join(RUN_DIR, "results.csv")
TABLES_DIR = os.path.join(RUN_DIR, "tables")
PLOTS_DIR = os.path.join(RUN_DIR, "plots")

DPI = 300

PLANNERS = ["astar", "dijkstra", "rrt", "rrt_star", "potential_field", "dstar_lite"]
PLANNER_LABEL = {
    "astar": "Theta* A*",
    "dijkstra": "Dijkstra",
    "rrt": "RRT",
    "rrt_star": "RRT*",
    "potential_field": "Pot. Field",
    "dstar_lite": "D* Lite",
}
# One consistent colour per planner across ALL plots (tab10).
PLANNER_COLOR = {
    "astar": "#1f77b4",
    "dijkstra": "#2ca02c",
    "rrt": "#d62728",
    "rrt_star": "#9467bd",
    "potential_field": "#8c564b",
    "dstar_lite": "#e377c2",
}
PLANNER_MARKER = {
    "astar": "o",
    "dijkstra": "s",
    "rrt": "^",
    "rrt_star": "D",
    "potential_field": "v",
    "dstar_lite": "P",
}

CONTROLLERS = ["pure_pursuit", "stanley"]
CTRL_LABEL = {"pure_pursuit": "Pure Pursuit", "stanley": "Stanley"}
# Blue family for Pure Pursuit, orange family for Stanley.
CTRL_COLOR = {"pure_pursuit": "#2b6cb0", "stanley": "#dd6b20"}
CTRL_COLOR_LIGHT = {"pure_pursuit": "#90cdf4", "stanley": "#fbd38d"}

SCENARIOS = ["obs1_ne", "obs2_nw", "obs3_s"]
SCENARIO_GOAL = {"obs1_ne": (2.0, 1.5), "obs2_nw": (-2.0, 1.5), "obs3_s": (0.5, -2.0)}
# straight-line distance from (0,0) to the goal, in cm
SCENARIO_STRAIGHT_CM = {
    s: 100.0 * float(np.hypot(*SCENARIO_GOAL[s])) for s in SCENARIOS
}
SCENARIO_LABEL = {
    "obs1_ne": "obs1_ne (2.0, 1.5)",
    "obs2_nw": "obs2_nw (-2.0, 1.5)",
    "obs3_s": "obs3_s (0.5, -2.0)",
}

# ----------------------------------------------------------------------------
# Planner log data (hardcoded; extracted from per-trial log files).
# One row per successful planning episode. The RRT obs3_s episode timed out
# before producing a path and therefore has no row.
# ----------------------------------------------------------------------------

LOG_COLUMNS = ["planner", "scenario", "plan_ms", "smooth_ms",
               "raw_pts", "smooth_pts", "raw_len_cm", "smooth_len_cm"]
LOG_ROWS = [
    ("astar",           "obs1_ne",   12.7,   96.3,  4,  4, 259.8, 259.8),
    ("astar",           "obs1_ne",   11.6,   88.5,  4,  4, 259.8, 259.8),
    ("astar",           "obs2_nw",   12.7,   92.5,  4,  4, 268.6, 268.6),
    ("astar",           "obs2_nw",   13.2,   89.8,  4,  4, 268.6, 268.6),
    ("astar",           "obs3_s",    11.8,   92.7,  5,  4, 226.3, 225.9),
    ("astar",           "obs3_s",    11.4,   91.4,  5,  4, 226.3, 225.9),
    ("dijkstra",        "obs1_ne",   64.7,    1.8, 48,  3, 278.5, 259.5),
    ("dijkstra",        "obs1_ne",   68.1,    1.8, 48,  3, 278.5, 259.5),
    ("dijkstra",        "obs2_nw",   71.6,    2.0, 49,  3, 287.6, 268.5),
    ("dijkstra",        "obs2_nw",   74.1,    2.0, 49,  3, 287.6, 268.5),
    ("dijkstra",        "obs3_s",    42.9,  106.4, 42,  4, 234.0, 227.4),
    ("dijkstra",        "obs3_s",    46.6,  112.8, 42,  4, 234.0, 227.4),
    ("rrt",             "obs1_ne",    1.1,    0.9, 16,  3, 410.7, 339.4),
    ("rrt",             "obs2_nw",    1.2,    0.9, 12,  3, 294.1, 282.1),
    # rrt obs3_s: planner timeout -> no path data
    ("rrt_star",        "obs1_ne", 5753.0,  101.5,  7, 27, 262.5, 268.8),
    ("rrt_star",        "obs1_ne", 5752.1,  101.3,  7,  4, 268.1, 268.0),
    ("rrt_star",        "obs2_nw", 5807.9,    0.8,  7,  3, 269.6, 268.5),
    ("rrt_star",        "obs2_nw", 6155.9,  104.7,  7,  4, 269.3, 269.2),
    ("rrt_star",        "obs3_s",  5673.2,   92.2,  6,  4, 229.4, 226.1),
    ("potential_field", "obs1_ne",    1.8,    3.4, 70,  3, 351.1, 290.9),
    ("potential_field", "obs1_ne",    1.8,    2.1, 70,  3, 351.2, 290.9),
    ("potential_field", "obs2_nw",    1.8,    2.6, 70,  3, 351.1, 290.9),
    ("potential_field", "obs2_nw",    2.0,    2.3, 76,  3, 382.8, 294.0),
    ("potential_field", "obs3_s",     1.8,    2.2, 91,  3, 457.3, 252.4),
    ("potential_field", "obs3_s",     1.9,    2.3, 91,  3, 457.3, 252.4),
    ("dstar_lite",      "obs1_ne",   47.1,    1.8, 48,  3, 278.5, 259.5),
    ("dstar_lite",      "obs1_ne",   48.0,    1.8, 48,  3, 278.5, 259.5),
    ("dstar_lite",      "obs2_nw",   46.5,    2.2, 49,  3, 287.6, 268.5),
    ("dstar_lite",      "obs2_nw",   48.9,    2.1, 49,  3, 287.6, 268.5),
    ("dstar_lite",      "obs3_s",    19.6,   94.5, 42,  4, 234.0, 227.4),
    ("dstar_lite",      "obs3_s",    36.3,    2.4, 42,  4, 229.0, 222.5),
]

WRITTEN_FILES = []


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def setup_style():
    """Publication-quality matplotlib style."""
    for style in ("seaborn-v0_8-paper", "seaborn-paper", "ggplot"):
        try:
            plt.style.use(style)
            break
        except OSError:
            continue
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })


def save_table(df, name, index=False):
    path = os.path.join(TABLES_DIR, name)
    df.to_csv(path, index=index, float_format="%.4f")
    WRITTEN_FILES.append(path)
    print(f"  [table] {path}")


def save_fig(fig, name):
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    WRITTEN_FILES.append(path)
    print(f"  [plot ] {path}")


def combo_label(planner, controller, short=True):
    c = "PP" if controller == "pure_pursuit" else "St"
    if not short:
        c = CTRL_LABEL[controller]
    return f"{PLANNER_LABEL[planner]} + {c}"


def minmax_norm(s):
    """Min-max normalise a pandas Series to [0, 1]; constant series -> 1.0."""
    lo, hi = s.min(), s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return pd.Series(1.0, index=s.index)
    return (s - lo) / (hi - lo)


# ----------------------------------------------------------------------------
# Data loading and per-trial derived metrics
# ----------------------------------------------------------------------------

def load_trials():
    df = pd.read_csv(RESULTS_CSV)
    df["success"] = df["success"].astype(bool)

    # --- derived per-trial metrics --------------------------------------
    df["straight_line_cm"] = df["scenario"].map(SCENARIO_STRAIGHT_CM)
    # driven path length reconstructed from path_ratio definition
    df["driven_len_cm"] = df["path_ratio"] * df["straight_line_cm"]
    # mean speed actually achieved (cm driven / mission time)
    df["avg_speed_mps"] = df["driven_len_cm"] / 100.0 / df["time_s"]
    # SPL (Anderson et al.): S * l / max(p, l); here p/l == path_ratio >= 1
    df["spl"] = np.where(df["success"], 1.0 / df["path_ratio"], 0.0)
    # time efficiency as requested: path_ratio / time_s
    df["time_eff"] = df["path_ratio"] / df["time_s"]
    # mission time normalised by ideal time at cruise speed (0.60 m/s)
    df["time_ratio"] = df["time_s"] / (df["straight_line_cm"] / 100.0 / 0.60)
    # CTE peak factor: how spiky is the error relative to its mean
    df["cte_peak_factor"] = df["max_cte_cm"] / df["mean_cte_cm"]
    return df


def load_planner_logs():
    logs = pd.DataFrame(LOG_ROWS, columns=LOG_COLUMNS)
    logs["len_compression"] = logs["smooth_len_cm"] / logs["raw_len_cm"]
    logs["pts_ratio"] = logs["smooth_pts"] / logs["raw_pts"]
    logs["straight_line_cm"] = logs["scenario"].map(SCENARIO_STRAIGHT_CM)
    # path efficiency index: straight-line distance / smoothed path length
    logs["path_eff_index"] = logs["straight_line_cm"] / logs["smooth_len_cm"]
    return logs


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------

CTE_METRICS = ["mean_cte_cm", "max_cte_cm", "rms_cte_cm"]


def make_tables(df, logs):
    print("\n== Tables ==")

    # t01: all 36 trials, all metrics (raw + derived) ----------------------
    t01 = df.copy()
    t01["combo"] = [combo_label(p, c) for p, c in zip(t01.planner, t01.controller)]
    save_table(t01, "t01_per_trial.csv")

    # t02: per-planner summary (both controllers pooled) -------------------
    rows = []
    plan_ms_by_planner = logs.groupby("planner")["plan_ms"].mean()
    for p in PLANNERS:
        sub = df[df.planner == p]
        ok = sub[sub.success]
        rows.append({
            "planner": PLANNER_LABEL[p],
            "n_trials": len(sub),
            "n_success": int(sub.success.sum()),
            "success_rate": sub.success.mean(),
            "mean_time_s": ok.time_s.mean(),
            "mean_cte_cm": ok.mean_cte_cm.mean(),
            "max_cte_cm": ok.max_cte_cm.max(),
            "rms_cte_cm": ok.rms_cte_cm.mean(),
            "cte_std_cm": ok.mean_cte_cm.std(ddof=1),
            "path_ratio": ok.path_ratio.mean(),
            "plan_ms": plan_ms_by_planner.get(p, np.nan),
            "steer_rate_rad_s": ok.steer_rate.mean(),
            "min_clr_cm": ok.min_clr_cm.min(),
            "mean_clr_cm": ok.min_clr_cm.mean(),
            "spl": sub.spl.mean(),
        })
    save_table(pd.DataFrame(rows), "t02_planner_summary.csv")

    # t03: per-controller summary across all planners ----------------------
    rows = []
    for c in CONTROLLERS:
        sub = df[df.controller == c]
        ok = sub[sub.success]
        rows.append({
            "controller": CTRL_LABEL[c],
            "n_trials": len(sub),
            "n_success": int(sub.success.sum()),
            "success_rate": sub.success.mean(),
            "mean_cte_cm": ok.mean_cte_cm.mean(),
            "median_cte_cm": ok.mean_cte_cm.median(),
            "max_cte_cm": ok.max_cte_cm.max(),
            "rms_cte_cm": ok.rms_cte_cm.mean(),
            "cte_std_cm": ok.mean_cte_cm.std(ddof=1),
            "mean_time_s": ok.time_s.mean(),
            "path_ratio": ok.path_ratio.mean(),
            "steer_rate_rad_s": ok.steer_rate.mean(),
            "min_clr_cm": ok.min_clr_cm.min(),
            "mean_clr_cm": ok.min_clr_cm.mean(),
            "avg_speed_mps": ok.avg_speed_mps.mean(),
            "spl": sub.spl.mean(),
        })
    save_table(pd.DataFrame(rows), "t03_controller_summary.csv")

    # t04: all 12 planner x controller combinations ------------------------
    t04 = make_combo_summary(df)
    save_table(t04, "t04_combination_summary.csv")

    # t05: planner timing / smoothing pipeline -----------------------------
    rows = []
    for p in PLANNERS:
        sub = logs[logs.planner == p]
        rows.append({
            "planner": PLANNER_LABEL[p],
            "n_episodes": len(sub),
            "plan_ms_mean": sub.plan_ms.mean(),
            "plan_ms_std": sub.plan_ms.std(ddof=1),
            "smooth_ms_mean": sub.smooth_ms.mean(),
            "smooth_ms_std": sub.smooth_ms.std(ddof=1),
            "raw_pts_mean": sub.raw_pts.mean(),
            "smooth_pts_mean": sub.smooth_pts.mean(),
            "pts_ratio": sub.pts_ratio.mean(),
            "raw_len_cm": sub.raw_len_cm.mean(),
            "smooth_len_cm": sub.smooth_len_cm.mean(),
            "compression_ratio": sub.len_compression.mean(),
            "path_eff_index": sub.path_eff_index.mean(),
        })
    save_table(pd.DataFrame(rows), "t05_planner_timing.csv")

    # t06: per-scenario breakdown ------------------------------------------
    t06 = df.copy()
    t06["combo"] = [combo_label(p, c) for p, c in zip(t06.planner, t06.controller)]
    cols = ["scenario", "combo", "planner", "controller", "success", "fail_reason",
            "time_s", "mean_cte_cm", "max_cte_cm", "rms_cte_cm", "path_ratio",
            "steer_rate", "min_clr_cm", "driven_len_cm", "avg_speed_mps", "spl"]
    t06 = t06[cols].sort_values(["scenario", "planner", "controller"])
    save_table(t06, "t06_scenario_breakdown.csv")

    # t07: Stanley vs Pure Pursuit CTE per planner --------------------------
    rows = []
    for p in PLANNERS:
        pp = df[(df.planner == p) & (df.controller == "pure_pursuit") & df.success]
        st = df[(df.planner == p) & (df.controller == "stanley") & df.success]
        common = sorted(set(pp.scenario) & set(st.scenario))
        if common:  # paired comparison on scenarios both controllers finished
            pp_m = pp[pp.scenario.isin(common)].mean_cte_cm.mean()
            st_m = st[st.scenario.isin(common)].mean_cte_cm.mean()
            basis = "paired"
        else:       # e.g. RRT: success sets do not overlap -> unpaired means
            pp_m = pp.mean_cte_cm.mean()
            st_m = st.mean_cte_cm.mean()
            basis = "unpaired"
        delta = pp_m - st_m
        rows.append({
            "planner": PLANNER_LABEL[p],
            "cte_pp_cm": pp_m,
            "cte_stanley_cm": st_m,
            "delta_cm": delta,
            "delta_pct": 100.0 * delta / pp_m if pp_m else np.nan,
            "winner": "Stanley" if st_m < pp_m else "Pure Pursuit",
            "n_common_scenarios": len(common),
            "comparison_basis": basis,
        })
    t07 = pd.DataFrame(rows)
    save_table(t07, "t07_cte_stanley_vs_pp.csv")

    # t08: rank all 12 combos on each metric separately ----------------------
    t08 = t04.copy()
    rank_spec = {  # metric -> ascending (True = lower is better)
        "success_rate": False,
        "mean_cte_cm": True,
        "rms_cte_cm": True,
        "max_cte_cm": True,
        "time_s": True,
        "path_ratio": True,
        "steer_rate": True,
        "min_clr_cm": False,
        "cte_std_cm": True,
        "spl": False,
        "composite_score": False,
    }
    out = t08[["combo", "planner", "controller"]].copy()
    for metric, asc in rank_spec.items():
        out[f"rank_{metric}"] = t08[metric].rank(ascending=asc, method="min")
        out[metric] = t08[metric]
    out = out.sort_values("rank_composite_score")
    save_table(out, "t08_ranked.csv")

    return t04, t07


def make_combo_summary(df):
    """12-row planner x controller summary averaged across the 3 scenarios."""
    rows = []
    for p in PLANNERS:
        for c in CONTROLLERS:
            sub = df[(df.planner == p) & (df.controller == c)]
            ok = sub[sub.success]
            rows.append({
                "combo": combo_label(p, c),
                "planner": p,
                "controller": c,
                "n_success": int(sub.success.sum()),
                "success_rate": sub.success.mean(),
                "time_s": ok.time_s.mean(),
                "mean_cte_cm": ok.mean_cte_cm.mean(),
                "max_cte_cm": ok.max_cte_cm.max(),
                "rms_cte_cm": ok.rms_cte_cm.mean(),
                "cte_std_cm": ok.mean_cte_cm.std(ddof=1),
                "path_ratio": ok.path_ratio.mean(),
                "steer_rate": ok.steer_rate.mean(),
                "min_clr_cm": ok.min_clr_cm.min(),
                "mean_clr_cm": ok.min_clr_cm.mean(),
                "avg_speed_mps": ok.avg_speed_mps.mean(),
                "spl": sub.spl.mean(),
                "time_eff": ok.time_eff.mean(),
            })
    t = pd.DataFrame(rows)
    # composite score: success 40% + accuracy 30% + speed 15% + path eff 15%
    t["composite_score"] = (
        0.40 * minmax_norm(t.success_rate)
        + 0.30 * minmax_norm(1.0 / t.rms_cte_cm)
        + 0.15 * minmax_norm(1.0 / t.time_s)
        + 0.15 * minmax_norm(1.0 / t.path_ratio)
    )
    return t


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------

def grouped_bar_by_controller(df, metric, ylabel, title, fname,
                              agg="mean", lower_better=True):
    """Grouped bar: planners on x, one bar per controller, mean +/- std
    across the 3 scenarios (successful trials only)."""
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(PLANNERS))
    w = 0.36
    for i, c in enumerate(CONTROLLERS):
        means, stds = [], []
        for p in PLANNERS:
            v = df[(df.planner == p) & (df.controller == c) & df.success][metric]
            means.append(v.mean() if len(v) else np.nan)
            stds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        pos = x + (i - 0.5) * w
        ax.bar(pos, means, w, yerr=stds, capsize=2.5,
               color=CTRL_COLOR[c], edgecolor="black", linewidth=0.4,
               label=CTRL_LABEL[c], error_kw={"linewidth": 0.8})
        for xx, m in zip(pos, means):
            if np.isnan(m):
                ax.text(xx, 0.02 * np.nanmax(means), "fail", ha="center",
                        va="bottom", fontsize=7, rotation=90, color="0.4")
    ax.set_xticks(x)
    ax.set_xticklabels([PLANNER_LABEL[p] for p in PLANNERS], rotation=15)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Planner")
    arrow = "lower is better" if lower_better else "higher is better"
    ax.set_title(f"{title} ({arrow})")
    ax.legend(frameon=True)
    fig.tight_layout()
    save_fig(fig, fname)


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def plot_success_heatmap(df):
    """p01: planner x controller success heatmap (successes out of 3)."""
    mat = np.zeros((len(PLANNERS), len(CONTROLLERS)))
    for i, p in enumerate(PLANNERS):
        for j, c in enumerate(CONTROLLERS):
            mat[i, j] = df[(df.planner == p) & (df.controller == c)].success.sum()
    fig, ax = plt.subplots(figsize=(3.6, 4.2))
    im = ax.imshow(mat / 3.0, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CONTROLLERS)))
    ax.set_xticklabels([CTRL_LABEL[c] for c in CONTROLLERS])
    ax.set_yticks(range(len(PLANNERS)))
    ax.set_yticklabels([PLANNER_LABEL[p] for p in PLANNERS])
    for i in range(len(PLANNERS)):
        for j in range(len(CONTROLLERS)):
            ax.text(j, i, f"{int(mat[i, j])}/3", ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="black" if mat[i, j] > 0.5 else "white")
    ax.set_title("Mission success per combination\n(3 scenarios each)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Success rate", fraction=0.046)
    fig.tight_layout()
    save_fig(fig, "p01_success_heatmap.png")


def plot_cte_boxplot(df):
    """p07: boxplot of mean CTE per combo across the 3 scenarios."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    data, labels, colors = [], [], []
    for p in PLANNERS:
        for c in CONTROLLERS:
            v = df[(df.planner == p) & (df.controller == c)
                   & df.success].mean_cte_cm.dropna().values
            data.append(v if len(v) else [np.nan])
            labels.append(combo_label(p, c))
            colors.append(CTRL_COLOR[c])
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="white",
                                   markeredgecolor="black", markersize=4))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Mean CTE (cm)")
    ax.set_title("Mean cross-track error distribution across scenarios "
                 "(lower is better)")
    ax.legend(handles=[Patch(facecolor=CTRL_COLOR[c], alpha=0.75,
                             label=CTRL_LABEL[c]) for c in CONTROLLERS],
              frameon=True)
    fig.tight_layout()
    save_fig(fig, "p07_cte_boxplot.png")


def plot_planning_time(logs):
    """p09: plan_ms per planner with std error bars (log scale: RRT* ~5.8 s)."""
    g = logs.groupby("planner")["plan_ms"]
    means = [g.mean().get(p, np.nan) for p in PLANNERS]
    stds = [g.std(ddof=1).get(p, 0.0) for p in PLANNERS]
    stds = [0.0 if not np.isfinite(s) else s for s in stds]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(PLANNERS))
    ax.bar(x, means, 0.6, yerr=stds, capsize=3,
           color=[PLANNER_COLOR[p] for p in PLANNERS],
           edgecolor="black", linewidth=0.4, error_kw={"linewidth": 0.8})
    for xx, m in zip(x, means):
        ax.text(xx, m * 1.25, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([PLANNER_LABEL[p] for p in PLANNERS], rotation=15)
    ax.set_ylabel("Planning time (ms, log scale)")
    ax.set_xlabel("Planner")
    ax.set_title("Mean planning time per planner (lower is better)")
    fig.tight_layout()
    save_fig(fig, "p09_planning_time_bar.png")


def plot_smoothing_time(logs):
    """p10: smooth_ms per planner with std error bars."""
    g = logs.groupby("planner")["smooth_ms"]
    means = [g.mean().get(p, np.nan) for p in PLANNERS]
    stds = [g.std(ddof=1).get(p, 0.0) for p in PLANNERS]
    stds = [0.0 if not np.isfinite(s) else s for s in stds]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(PLANNERS))
    ax.bar(x, means, 0.6, yerr=stds, capsize=3,
           color=[PLANNER_COLOR[p] for p in PLANNERS],
           edgecolor="black", linewidth=0.4, error_kw={"linewidth": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels([PLANNER_LABEL[p] for p in PLANNERS], rotation=15)
    ax.set_ylabel("Smoothing time (ms)")
    ax.set_xlabel("Planner")
    ax.set_title("Mean smoothing-pipeline time per planner\n"
                 "(LOS shortcut + gradient descent + B-spline)")
    fig.tight_layout()
    save_fig(fig, "p10_smoothing_time_bar.png")


def plot_raw_vs_smooth_length(logs):
    """p11: raw vs smoothed path length per planner, one panel per scenario."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=True)
    for ax, s in zip(axes, SCENARIOS):
        x = np.arange(len(PLANNERS))
        w = 0.38
        raw, smooth = [], []
        for p in PLANNERS:
            sub = logs[(logs.planner == p) & (logs.scenario == s)]
            raw.append(sub.raw_len_cm.mean() if len(sub) else np.nan)
            smooth.append(sub.smooth_len_cm.mean() if len(sub) else np.nan)
        ax.bar(x - w / 2, raw, w, color=[PLANNER_COLOR[p] for p in PLANNERS],
               alpha=0.45, hatch="//", edgecolor="black", linewidth=0.4,
               label="raw")
        ax.bar(x + w / 2, smooth, w,
               color=[PLANNER_COLOR[p] for p in PLANNERS],
               edgecolor="black", linewidth=0.4, label="smoothed")
        ax.axhline(SCENARIO_STRAIGHT_CM[s], color="0.3", ls="--", lw=0.9)
        ax.text(0.02, SCENARIO_STRAIGHT_CM[s] + 4, "straight line",
                fontsize=7, color="0.3", transform=ax.get_yaxis_transform())
        for xx, r in zip(x, raw):
            if np.isnan(r):
                ax.text(xx, 20, "timeout", ha="center", rotation=90,
                        fontsize=7, color="0.4")
        ax.set_xticks(x)
        ax.set_xticklabels([PLANNER_LABEL[p] for p in PLANNERS],
                           rotation=60, ha="right")
        ax.set_title(SCENARIO_LABEL[s], fontsize=9)
    axes[0].set_ylabel("Path length (cm)")
    handles = [Patch(facecolor="0.7", alpha=0.45, hatch="//",
                     edgecolor="black", label="raw plan"),
               Patch(facecolor="0.7", edgecolor="black", label="after smoothing")]
    axes[-1].legend(handles=handles, frameon=True, loc="upper right")
    fig.suptitle("Raw vs smoothed path length per planner and scenario",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "p11_path_length_raw_vs_smooth.png")


def plot_compression_ratio(logs):
    """p12: waypoint compression smooth_pts/raw_pts per planner."""
    g = logs.groupby("planner")["pts_ratio"]
    means = [g.mean().get(p, np.nan) for p in PLANNERS]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(PLANNERS))
    ax.bar(x, means, 0.6, color=[PLANNER_COLOR[p] for p in PLANNERS],
           edgecolor="black", linewidth=0.4)
    for xx, m, p in zip(x, means, PLANNERS):
        sub = logs[logs.planner == p]
        ax.text(xx, m + 0.02,
                f"{sub.raw_pts.mean():.0f}→{sub.smooth_pts.mean():.1f} pts",
                ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([PLANNER_LABEL[p] for p in PLANNERS], rotation=15)
    ax.set_ylabel("smooth_pts / raw_pts")
    ax.set_xlabel("Planner")
    ax.set_title("Waypoint compression by LOS shortcutting\n"
                 "(lower = more aggressive shortcutting)")
    fig.tight_layout()
    save_fig(fig, "p12_path_compression_ratio.png")


def plot_path_efficiency_index(logs):
    """p13: straight-line distance / smoothed path length per planner."""
    g = logs.groupby("planner")["path_eff_index"]
    means = [g.mean().get(p, np.nan) for p in PLANNERS]
    stds = [g.std(ddof=1).get(p, 0.0) for p in PLANNERS]
    stds = [0.0 if not np.isfinite(s) else s for s in stds]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(PLANNERS))
    ax.bar(x, means, 0.6, yerr=stds, capsize=3,
           color=[PLANNER_COLOR[p] for p in PLANNERS],
           edgecolor="black", linewidth=0.4, error_kw={"linewidth": 0.8})
    ax.axhline(1.0, color="0.3", ls="--", lw=0.9)
    ax.text(len(PLANNERS) - 0.5, 1.005, "ideal (straight line)",
            fontsize=7, color="0.3", ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_xticks(x)
    ax.set_xticklabels([PLANNER_LABEL[p] for p in PLANNERS], rotation=15)
    ax.set_ylabel("Path efficiency index")
    ax.set_xlabel("Planner")
    ax.set_title("Path efficiency: straight-line distance / smoothed length "
                 "(higher is better)")
    fig.tight_layout()
    save_fig(fig, "p13_path_efficiency_index.png")


def plot_controller_comparison(df):
    """p14: small-multiples PP vs Stanley across all key metrics."""
    metrics = [
        ("mean_cte_cm", "Mean CTE (cm)", True),
        ("max_cte_cm", "Max CTE (cm)", True),
        ("rms_cte_cm", "RMS CTE (cm)", True),
        ("steer_rate", "Steering rate (rad/s)", True),
        ("time_s", "Time to goal (s)", True),
        ("path_ratio", "Path ratio (-)", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 4.6))
    for ax, (m, label, lower) in zip(axes.flat, metrics):
        vals, errs = [], []
        for c in CONTROLLERS:
            v = df[(df.controller == c) & df.success][m]
            vals.append(v.mean())
            errs.append(v.std(ddof=1))
        ax.bar([0, 1], vals, 0.55, yerr=errs, capsize=3,
               color=[CTRL_COLOR[c] for c in CONTROLLERS],
               edgecolor="black", linewidth=0.4, error_kw={"linewidth": 0.8})
        ax.set_xticks([0, 1])
        ax.set_xticklabels([CTRL_LABEL[c] for c in CONTROLLERS], fontsize=8)
        ax.set_title(label + (" ↓" if lower else " ↑"), fontsize=9)
        for xx, v in zip([0, 1], vals):
            ax.text(xx, v, f" {v:.2f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Pure Pursuit vs Stanley — all metrics, successful trials, "
                 "all planners pooled (↓ lower is better)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "p14_controller_cte_comparison.png")


def plot_cte_improvement(t07):
    """p15: % mean-CTE improvement of Stanley over PP for each planner."""
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(t07))
    vals = t07.delta_pct.values
    colors = [CTRL_COLOR["stanley"] if v >= 0 else CTRL_COLOR["pure_pursuit"]
              for v in vals]
    ax.bar(x, vals, 0.6, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhline(0, color="black", lw=0.8)
    for xx, v, basis in zip(x, vals, t07.comparison_basis):
        ax.text(xx, v + (1.5 if v >= 0 else -4.0),
                f"{v:+.1f}%" + ("*" if basis == "unpaired" else ""),
                ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(t07.planner, rotation=15)
    ax.set_ylabel("Mean-CTE improvement of Stanley (%)")
    ax.set_xlabel("Planner")
    ax.set_title("Stanley vs Pure Pursuit: relative tracking improvement\n"
                 "(positive = Stanley more accurate; * unpaired scenarios)")
    fig.tight_layout()
    save_fig(fig, "p15_cte_improvement_stanley.png")


def plot_radar(t04):
    """p16: radar chart, 12 combos on 5 normalised axes (two panels)."""
    axes_names = ["Speed\n(1/time)", "Accuracy\n(1/RMS CTE)", "Success",
                  "Path eff.\n(1/path ratio)", "Smoothness\n(1/steer rate)"]
    t = t04.copy()
    t["ax_speed"] = minmax_norm(1.0 / t.time_s)
    t["ax_acc"] = minmax_norm(1.0 / t.rms_cte_cm)
    t["ax_succ"] = t.success_rate
    t["ax_peff"] = minmax_norm(1.0 / t.path_ratio)
    t["ax_smooth"] = minmax_norm(1.0 / t.steer_rate)
    cols = ["ax_speed", "ax_acc", "ax_succ", "ax_peff", "ax_smooth"]

    n = len(axes_names)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, axs = plt.subplots(1, 2, figsize=(8.5, 4.4),
                            subplot_kw=dict(polar=True))
    for ax, c in zip(axs, CONTROLLERS):
        for p in PLANNERS:
            row = t[(t.planner == p) & (t.controller == c)]
            vals = row[cols].values.flatten().tolist()
            vals += vals[:1]
            ax.plot(angles, vals, color=PLANNER_COLOR[p], lw=1.3,
                    label=PLANNER_LABEL[p])
            ax.fill(angles, vals, color=PLANNER_COLOR[p], alpha=0.06)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(axes_names, fontsize=7)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.5", "0.75", "1"], fontsize=6)
        ax.set_title(CTRL_LABEL[c], fontsize=10, pad=14)
    axs[1].legend(loc="upper right", bbox_to_anchor=(1.42, 1.10), fontsize=7)
    fig.suptitle("Multi-metric comparison (all axes normalised, "
                 "1 = best in field)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 0.92, 0.94])
    save_fig(fig, "p16_radar_chart.png")


def plot_scatter_time_cte(t04):
    """p17: time vs mean CTE; marker = planner, colour = controller,
    size = success rate."""
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for _, r in t04.iterrows():
        if not np.isfinite(r.time_s):
            continue
        ax.scatter(r.time_s, r.mean_cte_cm,
                   s=40 + 160 * r.success_rate,
                   marker=PLANNER_MARKER[r.planner],
                   color=CTRL_COLOR[r.controller],
                   edgecolors="black", linewidths=0.5, alpha=0.85, zorder=3)
    ax.set_xlabel("Time to goal (s)")
    ax.set_ylabel("Mean CTE (cm)")
    ax.set_title("Trade-off: mission time vs tracking accuracy\n"
                 "(marker size ∝ success rate; bottom-left is best)")
    planner_handles = [Line2D([], [], marker=PLANNER_MARKER[p], ls="none",
                              color="0.35", markeredgecolor="black",
                              label=PLANNER_LABEL[p]) for p in PLANNERS]
    ctrl_handles = [Line2D([], [], marker="o", ls="none",
                           color=CTRL_COLOR[c], markeredgecolor="black",
                           label=CTRL_LABEL[c]) for c in CONTROLLERS]
    leg1 = ax.legend(handles=planner_handles, loc="upper right", fontsize=7,
                     title="Planner", title_fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=ctrl_handles, loc="upper center", fontsize=7,
              title="Controller", title_fontsize=8)
    fig.tight_layout()
    save_fig(fig, "p17_scatter_time_vs_cte.png")


def plot_scatter_pathratio_cte(t04):
    """p18: path ratio vs RMS CTE, annotated with combo labels."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for _, r in t04.iterrows():
        if not np.isfinite(r.path_ratio):
            continue
        ax.scatter(r.path_ratio, r.rms_cte_cm,
                   s=55, marker=PLANNER_MARKER[r.planner],
                   color=CTRL_COLOR[r.controller],
                   edgecolors="black", linewidths=0.5, alpha=0.9, zorder=3)
        ax.annotate(r.combo, (r.path_ratio, r.rms_cte_cm),
                    textcoords="offset points", xytext=(5, 4), fontsize=6.5)
    ax.set_xlabel("Path ratio (driven length / straight line)")
    ax.set_ylabel("RMS CTE (cm)")
    ax.set_title("Trade-off: path efficiency vs tracking accuracy\n"
                 "(bottom-left is best)")
    fig.tight_layout()
    save_fig(fig, "p18_scatter_pathratio_vs_cte.png")


def plot_scenario_heatmap(df):
    """p19: heatmap rows = 12 combos, cols = 3 scenarios, value = mean CTE,
    failed trials shown grey."""
    rows = []
    mat = np.full((12, 3), np.nan)
    k = 0
    for p in PLANNERS:
        for c in CONTROLLERS:
            rows.append(combo_label(p, c))
            for j, s in enumerate(SCENARIOS):
                sub = df[(df.planner == p) & (df.controller == c)
                         & (df.scenario == s) & df.success]
                if len(sub):
                    mat[k, j] = sub.mean_cte_cm.iloc[0]
            k += 1
    masked = np.ma.masked_invalid(mat)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("0.75")
    fig, ax = plt.subplots(figsize=(5.2, 5.4))
    im = ax.imshow(masked, cmap=cmap, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels([SCENARIO_LABEL[s] for s in SCENARIOS],
                       rotation=12, fontsize=8)
    ax.set_yticks(range(12))
    ax.set_yticklabels(rows, fontsize=8)
    for i in range(12):
        for j in range(3):
            if np.isnan(mat[i, j]):
                ax.text(j, i, "fail", ha="center", va="center",
                        fontsize=7, color="0.25", style="italic")
            else:
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center",
                        fontsize=7.5,
                        color="white" if mat[i, j] > 0.6 * np.nanmax(mat)
                        else "black")
    ax.set_title("Mean CTE (cm) per combination and scenario\n"
                 "(grey = trial failed)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Mean CTE (cm)", fraction=0.046)
    fig.tight_layout()
    save_fig(fig, "p19_scenario_breakdown_heatmap.png")


def plot_violin(df):
    """p20: violin of per-scenario mean CTE for each combination.
    Combos with a single surviving scenario get a marker instead of a violin
    (KDE undefined for n=1)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    pos, labels = [], []
    k = 1
    for p in PLANNERS:
        for c in CONTROLLERS:
            v = df[(df.planner == p) & (df.controller == c)
                   & df.success].mean_cte_cm.dropna().values
            labels.append(combo_label(p, c))
            pos.append(k)
            if len(v) >= 2:
                parts = ax.violinplot([v], positions=[k], widths=0.7,
                                      showmeans=True, showextrema=True)
                for b in parts["bodies"]:
                    b.set_facecolor(CTRL_COLOR[c])
                    b.set_alpha(0.6)
                for key in ("cmeans", "cmins", "cmaxes", "cbars"):
                    parts[key].set_color("black")
                    parts[key].set_linewidth(0.8)
            ax.scatter(np.full(len(v), k), v, s=14, color=CTRL_COLOR[c],
                       edgecolors="black", linewidths=0.4, zorder=3)
            k += 1
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Mean CTE (cm)")
    ax.set_title("Per-scenario mean CTE distribution per combination\n"
                 "(points = individual scenarios; single-point combos have "
                 "no violin)")
    ax.legend(handles=[Patch(facecolor=CTRL_COLOR[c], alpha=0.6,
                             label=CTRL_LABEL[c]) for c in CONTROLLERS],
              frameon=True)
    fig.tight_layout()
    save_fig(fig, "p20_cte_distribution_violin.png")


def plot_overall_ranking(t04):
    """p21: horizontal bar chart of composite score for all 12 combos."""
    t = t04.sort_values("composite_score")
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    y = np.arange(len(t))
    ax.barh(y, t.composite_score,
            color=[CTRL_COLOR[c] for c in t.controller],
            edgecolor="black", linewidth=0.4)
    for yy, v in zip(y, t.composite_score):
        ax.text(v + 0.008, yy, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels(t.combo, fontsize=8)
    ax.set_xlabel("Composite score")
    ax.set_xlim(0, 1.08)
    ax.set_title("Overall ranking of planner + controller combinations\n"
                 "score = 0.40·success + 0.30·accuracy "
                 "+ 0.15·speed + 0.15·path efficiency (normalised)")
    ax.legend(handles=[Patch(facecolor=CTRL_COLOR[c],
                             label=CTRL_LABEL[c]) for c in CONTROLLERS],
              frameon=True, loc="lower right")
    fig.tight_layout()
    save_fig(fig, "p21_overall_ranking.png")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    if not os.path.isfile(RESULTS_CSV):
        sys.exit(f"results.csv not found: {RESULTS_CSV} (run from ~/ros2_ws)")
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    setup_style()

    df = load_trials()
    logs = load_planner_logs()
    print(f"Loaded {len(df)} trials "
          f"({int(df.success.sum())} success / {int((~df.success).sum())} failed) "
          f"and {len(logs)} planner log episodes.")

    t04, t07 = make_tables(df, logs)

    print("\n== Plots ==")
    # comparison plots
    plot_success_heatmap(df)                                            # p01
    grouped_bar_by_controller(df, "mean_cte_cm", "Mean CTE (cm)",
                              "Mean cross-track error",
                              "p02_cte_mean_grouped_bar.png")           # p02
    grouped_bar_by_controller(df, "rms_cte_cm", "RMS CTE (cm)",
                              "RMS cross-track error",
                              "p03_cte_rms_grouped_bar.png")            # p03
    grouped_bar_by_controller(df, "time_s", "Time to goal (s)",
                              "Mission time to goal",
                              "p04_time_to_goal_grouped_bar.png")       # p04
    grouped_bar_by_controller(df, "path_ratio",
                              "Path ratio (driven / straight line)",
                              "Path-length efficiency",
                              "p05_path_ratio_grouped_bar.png")         # p05
    grouped_bar_by_controller(df, "steer_rate", "Steering rate (rad/s)",
                              "Steering smoothness",
                              "p06_steer_rate_grouped_bar.png")         # p06
    plot_cte_boxplot(df)                                                # p07
    grouped_bar_by_controller(df, "min_clr_cm", "Min clearance (cm)",
                              "Minimum obstacle clearance "
                              "(to inflated boundary)",
                              "p08_clearance_grouped_bar.png",
                              lower_better=False)                       # p08
    # planner-focused
    plot_planning_time(logs)                                            # p09
    plot_smoothing_time(logs)                                           # p10
    plot_raw_vs_smooth_length(logs)                                     # p11
    plot_compression_ratio(logs)                                        # p12
    plot_path_efficiency_index(logs)                                    # p13
    # controller-focused
    plot_controller_comparison(df)                                      # p14
    plot_cte_improvement(t07)                                           # p15
    # trade-off / multi-metric
    plot_radar(t04)                                                     # p16
    plot_scatter_time_cte(t04)                                          # p17
    plot_scatter_pathratio_cte(t04)                                     # p18
    plot_scenario_heatmap(df)                                           # p19
    plot_violin(df)                                                     # p20
    # summary
    plot_overall_ranking(t04)                                           # p21

    print(f"\nDone. {len(WRITTEN_FILES)} files written:")
    for f in WRITTEN_FILES:
        print(f"  {f}")
    print(f"\nTables: {TABLES_DIR}")
    print(f"Plots:  {PLOTS_DIR}")


if __name__ == "__main__":
    main()
