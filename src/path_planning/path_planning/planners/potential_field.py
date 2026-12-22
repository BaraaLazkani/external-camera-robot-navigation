"""
planners/potential_field.py

Artificial Potential Field (APF) planner.
Attractive potential pulls toward the goal; repulsive potentials push away
from inflated obstacles.

The robot descends the gradient in small steps.  A local-minima escape
mechanism: if the robot is stuck (progress < tol for a window of steps),
it takes a random perturbation step to escape.

Interface
---------
    plan(grid, start_xy, goal_xy, ...) -> list[(x, y)]
    Returns [] if the goal cannot be reached within max_iter steps.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

from .utils import line_of_sight


def plan(
    grid,
    start_xy:   Tuple[float, float],
    goal_xy:    Tuple[float, float],
    max_iter:   int   = 3000,
    step:       float = 0.05,      # gradient step size [m]
    goal_tol:   float = 0.15,      # goal reached threshold [m]
    k_att:      float = 1.0,       # attractive gain
    k_rep:      float = 0.5,       # repulsive gain
    rep_radius: float = 0.60,      # repulsion influence radius [m]
    stuck_window: int = 30,        # steps without progress before escape
    escape_step:  float = 0.20,    # random escape step size [m]
) -> List[Tuple[float, float]]:

    if not grid.is_free_xy(*start_xy) or not grid.is_free_xy(*goal_xy):
        return []

    pos  = list(start_xy)
    path = [tuple(pos)]
    best_dist = math.hypot(pos[0]-goal_xy[0], pos[1]-goal_xy[1])
    stuck_ctr = 0

    # Pre-compute obstacle positions from inflated grid for efficiency
    obs_centres = _obstacle_samples(grid, rep_radius)

    for _ in range(max_iter):
        d_goal = math.hypot(pos[0]-goal_xy[0], pos[1]-goal_xy[1])
        if d_goal <= goal_tol:
            path.append(goal_xy)
            return path

        # Attractive gradient
        fx = -k_att * (pos[0] - goal_xy[0]) / max(d_goal, 1e-6)
        fy = -k_att * (pos[1] - goal_xy[1]) / max(d_goal, 1e-6)

        # Repulsive gradient from sampled obstacle boundary cells
        for ox, oy in obs_centres:
            d = math.hypot(pos[0]-ox, pos[1]-oy)
            if d < rep_radius and d > 1e-6:
                mag = k_rep * (1/d - 1/rep_radius) / (d*d)
                fx += mag * (pos[0]-ox) / d
                fy += mag * (pos[1]-oy) / d

        # Normalise and step
        mag = math.hypot(fx, fy)
        if mag < 1e-9:
            mag = 1.0
        nx = pos[0] + step * fx / mag
        ny = pos[1] + step * fy / mag

        if grid.is_free_xy(nx, ny):
            pos = [nx, ny]
        else:
            # Try smaller step
            for frac in [0.5, 0.25]:
                nx2 = pos[0] + frac*step*fx/mag
                ny2 = pos[1] + frac*step*fy/mag
                if grid.is_free_xy(nx2, ny2):
                    pos = [nx2, ny2]
                    break

        path.append(tuple(pos))

        # Local-minima detection
        new_dist = math.hypot(pos[0]-goal_xy[0], pos[1]-goal_xy[1])
        if new_dist < best_dist - 1e-4:
            best_dist = new_dist
            stuck_ctr = 0
        else:
            stuck_ctr += 1

        if stuck_ctr >= stuck_window:
            # Random escape — accept the jump only if the whole segment to
            # the escape point is collision-free, not just the endpoint.
            angle = random.uniform(0, 2*math.pi)
            ex = pos[0] + escape_step * math.cos(angle)
            ey = pos[1] + escape_step * math.sin(angle)
            c0 = grid.world_to_cell(pos[0], pos[1])
            c1 = grid.world_to_cell(ex, ey)
            if (c0 is not None and c1 is not None
                    and line_of_sight(grid, c0[0], c0[1], c1[0], c1[1])):
                pos = [ex, ey]
            path.append(tuple(pos))
            stuck_ctr = 0

    return []


def _obstacle_samples(grid, radius: float):
    """Return a list of (x, y) world-frame points sampled from the boundary
    of the inflated obstacle region, spaced ~2 cells apart."""
    import numpy as np
    centres = []
    data = grid.data
    rows, cols = data.shape
    step = max(1, int(radius / grid.resolution / 2))

    for r in range(0, rows, step):
        for c in range(0, cols, step):
            if data[r, c] == 100:
                centres.append(grid.cell_to_world(r, c))
    return centres
