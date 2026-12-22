"""
planners/rrt_star.py

RRT* — RRT with rewiring for asymptotically optimal paths.

Interface
---------
    plan(grid, start_xy, goal_xy, max_iter=6000, step=0.30,
         goal_bias=0.10, goal_tol=0.20, rewire_radius=0.80) -> list[(x, y)]
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple


def plan(
    grid,
    start_xy:  Tuple[float, float],
    goal_xy:   Tuple[float, float],
    max_iter:  int   = 6000,
    step:      float = 0.30,
    goal_bias: float = 0.10,
    goal_tol:  float = 0.20,
    rewire_radius: float = 0.80,
) -> List[Tuple[float, float]]:

    if not grid.is_free_xy(*start_xy) or not grid.is_free_xy(*goal_xy):
        return []

    x_min = grid.origin_x - grid.resolution / 2
    y_min = grid.origin_y - grid.resolution / 2
    x_max = x_min + grid.width
    y_max = y_min + grid.height

    nodes  = [start_xy]
    parent = {0: None}
    cost   = {0: 0.0}

    best_goal_idx  = None
    best_goal_cost = float('inf')

    for it in range(max_iter):
        # Sample
        if random.random() < goal_bias:
            sample = goal_xy
        else:
            sample = (random.uniform(x_min, x_max),
                      random.uniform(y_min, y_max))

        # Nearest
        nearest_idx = min(range(len(nodes)),
                          key=lambda i: _dist(nodes[i], sample))
        nearest     = nodes[nearest_idx]

        # Steer
        d = _dist(nearest, sample)
        if d < 1e-9:
            continue
        ratio  = min(step, d) / d
        new_pt = (nearest[0] + ratio*(sample[0]-nearest[0]),
                  nearest[1] + ratio*(sample[1]-nearest[1]))

        if not _edge_free(grid, nearest, new_pt):
            continue

        # Find near neighbours for choose-parent + rewire
        near_idxs = [i for i, p in enumerate(nodes)
                     if _dist(p, new_pt) <= rewire_radius]

        # Choose best parent
        best_parent = nearest_idx
        best_cost   = cost[nearest_idx] + _dist(nearest, new_pt)
        for ni in near_idxs:
            c = cost[ni] + _dist(nodes[ni], new_pt)
            if c < best_cost and _edge_free(grid, nodes[ni], new_pt):
                best_cost   = c
                best_parent = ni

        new_idx        = len(nodes)
        nodes.append(new_pt)
        parent[new_idx] = best_parent
        cost[new_idx]   = best_cost

        # Rewire neighbours through the new node if cheaper
        for ni in near_idxs:
            c = cost[new_idx] + _dist(new_pt, nodes[ni])
            if c < cost.get(ni, float('inf')) and _edge_free(grid, new_pt, nodes[ni]):
                delta = c - cost[ni]
                parent[ni] = new_idx
                cost[ni]   = c
                # Propagate the cost reduction to all descendants of ni,
                # otherwise the subtree keeps stale (too-high) costs.
                _propagate_cost(parent, cost, ni, delta)

        # Goal check
        if _dist(new_pt, goal_xy) <= goal_tol:
            if _edge_free(grid, new_pt, goal_xy):
                c_goal = cost[new_idx] + _dist(new_pt, goal_xy)
                if c_goal < best_goal_cost:
                    best_goal_cost = c_goal
                    best_goal_idx  = new_idx

    if best_goal_idx is None:
        return []

    # Append the actual goal
    goal_node_idx = len(nodes)
    nodes.append(goal_xy)
    parent[goal_node_idx] = best_goal_idx

    path = []
    idx  = goal_node_idx
    while idx is not None:
        path.append(nodes[idx])
        idx = parent[idx]
    path.reverse()
    return path


def _dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def _propagate_cost(parent: dict, cost: dict, root: int, delta: float) -> None:
    """BFS through the tree applying `delta` to every descendant of `root`
    (root itself is assumed already updated)."""
    if abs(delta) < 1e-12:
        return
    # children lookup built on demand — tree is small relative to max_iter
    children: dict = {}
    for child, par in parent.items():
        if par is not None:
            children.setdefault(par, []).append(child)
    stack = list(children.get(root, []))
    while stack:
        n = stack.pop()
        cost[n] += delta
        stack.extend(children.get(n, []))


def _edge_free(grid, p0, p1, n=20):
    x0, y0 = p0; x1, y1 = p1
    for t in [i/(n-1) for i in range(n)]:
        if not grid.is_free_xy(x0 + t*(x1-x0), y0 + t*(y1-y0)):
            return False
    return True
