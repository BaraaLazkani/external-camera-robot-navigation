"""
planners/smoothing.py

Mandatory post-processing pipeline applied to every raw planner output.

Pipeline (in order)
-------------------
1. LOS shortcutting (string-pulling) — collapses staircases into straight runs
2. Gradient-descent smoothing         — weighted data + curvature minimisation
3. B-spline fit + arc-length resample — C² continuity, uniform spacing
4. Curvature feasibility check        — flag segments violating min turn radius

Entry point
-----------
    smooth_path(raw_xy, grid, cfg) → list[(x, y)]

where raw_xy is a list of (x, y) world-frame waypoints and cfg is a dict
with optional keys (all have sensible defaults).
"""

from __future__ import annotations

import math
import numpy as np
from typing import List, Tuple


# ── 1. Line-of-sight shortcutting (string-pulling) ───────────────────────────

def los_shortcut(pts: List[Tuple[float, float]], grid) -> List[Tuple[float, float]]:
    """Greedily connect the furthest reachable waypoint by a collision-free
    straight segment, collapsing staircase paths into long straight runs."""
    if len(pts) <= 2:
        return list(pts)

    result = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        # Find the furthest j such that pts[i] → pts[j] is clear
        j = len(pts) - 1
        while j > i + 1:
            if _los_xy(grid, pts[i], pts[j]):
                break
            j -= 1
        result.append(pts[j])
        i = j
    return result


def _los_xy(grid, p0, p1):
    """LOS check sampling at least one point per grid cell so no cell is skipped."""
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    # Sample at half the grid resolution to guarantee no cell is missed
    n = max(4, int(dist / (grid.resolution * 0.5)) + 1)
    for t in np.linspace(0.0, 1.0, n):
        x = x0 + t * (x1 - x0)
        y = y0 + t * (y1 - y0)
        if not grid.is_free_xy(x, y):
            return False
    return True


# ── 2. Gradient-descent smoothing ────────────────────────────────────────────

def gradient_smooth(
    pts: List[Tuple[float, float]],
    grid,
    w_data: float = 0.3,
    w_smooth: float = 0.5,
    max_iter: int = 500,
    tol: float = 1e-5,
) -> List[Tuple[float, float]]:
    """Classic PythonRobotics / Udacity weighted smoother.

    Minimises:  Σ w_data*(p_i - p0_i)² + w_smooth*(p_{i-1} - 2*p_i + p_{i+1})²
    Each moved point is validated against the inflated grid; if moving it
    into an obstacle the step is skipped.
    """
    if len(pts) < 3:
        return list(pts)

    path   = np.array(pts, dtype=float)
    smooth = path.copy()
    n = len(path)

    for _ in range(max_iter):
        change = 0.0
        for i in range(1, n - 1):       # fixed endpoints
            old = smooth[i].copy()

            # data term: pull back toward original
            d0 = w_data * (path[i] - smooth[i])
            # smoothness term: pull toward midpoint of neighbours
            d1 = w_smooth * (smooth[i-1] + smooth[i+1] - 2*smooth[i])
            candidate = smooth[i] + d0 + d1

            # Only accept if still free
            if grid.is_free_xy(float(candidate[0]), float(candidate[1])):
                smooth[i] = candidate
                change += float(np.linalg.norm(smooth[i] - old))

        if change < tol:
            break

    return [tuple(p) for p in smooth]


# ── 3. B-spline fit + arc-length resample ────────────────────────────────────

def bspline_resample(
    pts: List[Tuple[float, float]],
    spacing: float = 0.10,
) -> List[Tuple[float, float]]:
    """Fit a cubic B-spline through the waypoints (SciPy) and resample at a
    fixed arc-length spacing.  Returns a uniformly-spaced smooth path."""
    if len(pts) < 4:
        return list(pts)

    try:
        from scipy.interpolate import splprep, splev
    except ImportError:
        return _catmull_rom_resample(pts, spacing)

    xy = np.array(pts).T            # shape (2, n)
    # Remove duplicate points (splprep requirement)
    diffs = np.linalg.norm(np.diff(xy, axis=1), axis=0)
    keep  = np.concatenate([[True], diffs > 1e-6])
    xy    = xy[:, keep]

    if xy.shape[1] < 4:
        return list(pts)

    k = min(3, xy.shape[1] - 1)    # cubic if enough points
    tck, _ = splprep(xy, s=0, k=k)

    # Estimate total arc length
    u_dense = np.linspace(0, 1, 500)
    x_dense, y_dense = splev(u_dense, tck)
    seg_len = np.sqrt(np.diff(x_dense)**2 + np.diff(y_dense)**2)
    arc_len = np.concatenate([[0], np.cumsum(seg_len)])
    total   = arc_len[-1]

    if total < spacing:
        return [pts[0], pts[-1]]

    n_pts = max(2, int(total / spacing) + 1)
    u_new = np.interp(np.linspace(0, total, n_pts), arc_len, u_dense)
    x_new, y_new = splev(u_new, tck)
    return list(zip(x_new.tolist(), y_new.tolist()))


def _catmull_rom_resample(
    pts: List[Tuple[float, float]],
    spacing: float = 0.10,
) -> List[Tuple[float, float]]:
    """NumPy-only fallback: Catmull-Rom spline (C¹)."""
    if len(pts) < 4:
        return list(pts)
    pts_np = np.array(pts, dtype=float)
    # Extend endpoints for the spline boundary
    ext = np.vstack([2*pts_np[0] - pts_np[1],
                     pts_np,
                     2*pts_np[-1] - pts_np[-2]])
    result = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i-1], ext[i], ext[i+1], ext[i+2]
        for t in np.linspace(0, 1, 20, endpoint=False):
            t2 = t*t; t3 = t2*t
            pt = 0.5*(( 2*p1) +
                      (-p0 + p2)*t +
                      (2*p0 - 5*p1 + 4*p2 - p3)*t2 +
                      (-p0 + 3*p1 - 3*p2 + p3)*t3)
            result.append(tuple(pt))
    result.append(tuple(pts_np[-1]))

    # Resample at uniform arc length
    result = np.array(result)
    seg = np.linalg.norm(np.diff(result, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    total = arc[-1]
    if total < spacing:
        return [pts[0], pts[-1]]
    n_pts = max(2, int(total / spacing) + 1)
    t_new = np.linspace(0, total, n_pts)
    x_new = np.interp(t_new, arc, result[:, 0])
    y_new = np.interp(t_new, arc, result[:, 1])
    return list(zip(x_new.tolist(), y_new.tolist()))


# ── 4. Curvature feasibility check ───────────────────────────────────────────

def check_curvature(
    pts: List[Tuple[float, float]],
    min_radius: float = 0.52,
) -> Tuple[List[Tuple[float, float]], int]:
    """Check every triple of consecutive points for curvature violations.
    Returns (path, n_violations).  Violations are logged but the path is
    returned unchanged — the caller decides whether to apply Dubins."""
    if len(pts) < 3:
        return list(pts), 0

    violations = 0
    for i in range(1, len(pts) - 1):
        ax, ay = pts[i-1]
        bx, by = pts[i]
        cx, cy = pts[i+1]
        # Menger curvature: κ = 2|ab×bc| / (|ab|·|bc|·|ac|)
        ab = np.array([bx-ax, by-ay])
        bc = np.array([cx-bx, cy-by])
        cross = abs(ab[0]*bc[1] - ab[1]*bc[0])
        dab   = np.linalg.norm(ab)
        dbc   = np.linalg.norm(bc)
        dac   = np.linalg.norm([cx-ax, cy-ay])
        if dab < 1e-9 or dbc < 1e-9 or dac < 1e-9:
            continue
        kappa = 2 * cross / (dab * dbc * dac)
        if kappa > 1.0 / min_radius:
            violations += 1

    return list(pts), violations


# ── Linear resample fallback ─────────────────────────────────────────────────

def _path_collision_free(pts: List[Tuple[float, float]], grid) -> bool:
    """Return True if every point AND every segment between consecutive points is free.

    Sample count is computed per segment so long segments (e.g. after LOS
    shortcutting) are checked every ~5 cm rather than at a fixed 5 points."""
    for i, (x, y) in enumerate(pts):
        if not grid.is_free_xy(x, y):
            return False
        if i > 0:
            x0, y0 = pts[i-1]
            seg_len = math.hypot(x - x0, y - y0)
            n_samples = max(5, int(seg_len / 0.05) + 1)
            for t in np.linspace(0.0, 1.0, n_samples):
                xi = x0 + t * (x - x0)
                yi = y0 + t * (y - y0)
                if not grid.is_free_xy(xi, yi):
                    return False
    return True


def _linear_resample(
    pts: List[Tuple[float, float]],
    spacing: float,
) -> List[Tuple[float, float]]:
    """Resample a polyline at uniform arc-length spacing using linear interp.
    Used as fallback when B-spline output intersects an obstacle."""
    if len(pts) < 2:
        return list(pts)
    pts_np = np.array(pts, dtype=float)
    seg = np.linalg.norm(np.diff(pts_np, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = arc[-1]
    if total < spacing:
        return [tuple(pts_np[0]), tuple(pts_np[-1])]
    n = max(2, int(total / spacing) + 1)
    t_new = np.linspace(0.0, total, n)
    x_new = np.interp(t_new, arc, pts_np[:, 0])
    y_new = np.interp(t_new, arc, pts_np[:, 1])
    return list(zip(x_new.tolist(), y_new.tolist()))


# ── Main entry point ──────────────────────────────────────────────────────────

def smooth_path(
    raw_xy: List[Tuple[float, float]],
    grid,
    cfg: dict | None = None,
) -> List[Tuple[float, float]]:
    """Run the full 4-stage post-processing pipeline on a raw planner path.

    Parameters
    ----------
    raw_xy : list of (x, y) world-frame waypoints from any planner
    grid   : OccupancyGrid (used for LOS checks)
    cfg    : optional overrides for pipeline parameters

    Returns
    -------
    List of smooth, uniformly-spaced (x, y) waypoints
    """
    if cfg is None:
        cfg = {}

    if len(raw_xy) < 2:
        return list(raw_xy)

    # 1. LOS shortcutting — dense sampling (half grid resolution) guarantees no
    #    cell is skipped; los_shortcut now computes sample count from distance.
    los_path = los_shortcut(raw_xy, grid)   # safe base: every segment validated

    path = los_path

    # 2. Gradient-descent smoothing
    path = gradient_smooth(
        path, grid,
        w_data=cfg.get('w_data', 0.3),
        w_smooth=cfg.get('w_smooth', 0.5),
        max_iter=cfg.get('smooth_iter', 500),
    )

    # 3. B-spline resample — validate every point AND segment; if the spline or
    #    the gradient-smoothed path cut an obstacle, fall back to los_path.
    spline_spacing = cfg.get('resample_spacing', 0.10)
    splined = bspline_resample(path, spacing=spline_spacing)
    if _path_collision_free(splined, grid):
        path = splined
    elif _path_collision_free(path, grid):
        path = _linear_resample(path, spline_spacing)
    else:
        path = los_path   # guaranteed safe; controller handles non-uniform spacing

    # 4. Curvature check
    min_r = cfg.get('min_turning_radius', 0.52)
    path, n_viol = check_curvature(path, min_radius=min_r)
    if n_viol > 0:
        import logging
        logging.getLogger('smoothing').warning(
            f'{n_viol} curvature violation(s) remain after B-spline smoothing '
            f'(min_radius={min_r} m). Consider increasing w_smooth or enabling '
            'the Dubins fallback.'
        )

    return path
