"""
planners/rrt.py

Rapidly-exploring Random Tree (RRT).  Naturally any-angle — no grid
quantisation artefacts.  Includes goal biasing and collision-checked edges.

Interface
---------
    plan(grid, start_xy, goal_xy, max_iter=5000, step=0.3,
         goal_bias=0.1, goal_tol=0.2) -> list[(x, y)]
    Returns [] if max_iter exceeded without reaching the goal.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple, Optional


def plan(
    grid,
    start_xy: Tuple[float, float],
    goal_xy:  Tuple[float, float],
    max_iter: int   = 5000,
    step:     float = 0.30,
    goal_bias: float = 0.10,
    goal_tol:  float = 0.20,
) -> List[Tuple[float, float]]:

    if not grid.is_free_xy(*start_xy) or not grid.is_free_xy(*goal_xy):
        return []

    # Derive arena bounds from grid
    x_min = grid.origin_x - grid.resolution / 2
    y_min = grid.origin_y - grid.resolution / 2
    x_max = x_min + grid.width
    y_max = y_min + grid.height

    nodes  = [start_xy]
    parent = {0: None}

    for _ in range(max_iter):
        # Sample
        if random.random() < goal_bias:
            sample = goal_xy
        else:
            sample = (random.uniform(x_min, x_max),
                      random.uniform(y_min, y_max))

        # Nearest node
        nearest_idx = min(range(len(nodes)),
                          key=lambda i: _dist(nodes[i], sample))
        nearest = nodes[nearest_idx]

        # Steer
        d = _dist(nearest, sample)
        if d < 1e-9:
            continue
        ratio = min(step, d) / d
        new_pt = (nearest[0] + ratio * (sample[0] - nearest[0]),
                  nearest[1] + ratio * (sample[1] - nearest[1]))

        # Collision check on the edge
        if not _edge_free(grid, nearest, new_pt):
            continue

        new_idx = len(nodes)
        nodes.append(new_pt)
        parent[new_idx] = nearest_idx

        # Goal check
        if _dist(new_pt, goal_xy) <= goal_tol:
            if _edge_free(grid, new_pt, goal_xy):
                goal_idx = len(nodes)
                nodes.append(goal_xy)
                parent[goal_idx] = new_idx
                return _extract_path(nodes, parent, goal_idx)

    return []


def _dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def _edge_free(grid, p0, p1, n=20):
    x0, y0 = p0
    x1, y1 = p1
    for t in [i/(n-1) for i in range(n)]:
        if not grid.is_free_xy(x0 + t*(x1-x0), y0 + t*(y1-y0)):
            return False
    return True


def _extract_path(nodes, parent, goal_idx):
    path = []
    idx  = goal_idx
    while idx is not None:
        path.append(nodes[idx])
        idx = parent[idx]
    path.reverse()
    return path
