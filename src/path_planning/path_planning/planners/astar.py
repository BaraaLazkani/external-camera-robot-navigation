"""
planners/astar.py

Theta* (any-angle A*) — avoids 45°-quantised paths by doing a line-of-sight
parent check on every node expansion.  Heuristic: Euclidean distance.

Interface
---------
    plan(grid, start_xy, goal_xy) -> list[(x, y)]   world-frame waypoints
    Returns [] if no path is found.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Tuple, Optional

from .utils import neighbours8, line_of_sight, reconstruct_path


def plan(grid, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]) -> List[Tuple[float, float]]:
    """Theta* path from start_xy to goal_xy (world metres).
    Returns a list of (x, y) cell-centre world-frame waypoints, or [] on failure.
    """
    s_cell = grid.world_to_cell(*start_xy)
    g_cell = grid.world_to_cell(*goal_xy)

    if s_cell is None or g_cell is None:
        return []
    if not grid.is_free(*s_cell) or not grid.is_free(*g_cell):
        return []

    def h(r, c):
        gr, gc = g_cell
        return math.hypot(r - gr, c - gc)

    open_heap = []          # (f, (r, c))
    g_score   = {s_cell: 0.0}
    parent    = {s_cell: s_cell}  # Theta*: start's parent is itself

    heapq.heappush(open_heap, (h(*s_cell), s_cell))
    closed = set()

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)

        if cur == g_cell:
            cell_path = reconstruct_path(parent, s_cell, g_cell)
            return [grid.cell_to_world(r, c) for r, c in cell_path]

        for nr, nc, move_cost in neighbours8(*cur, grid):
            nb = (nr, nc)
            if nb in closed:
                continue

            # ── Theta* line-of-sight check ─────────────────────────────
            par = parent[cur]
            if line_of_sight(grid, par[0], par[1], nr, nc):
                # Link nb directly to cur's parent (any-angle)
                new_g = g_score[par] + math.hypot(nr - par[0], nc - par[1])
                if new_g < g_score.get(nb, float('inf')):
                    g_score[nb] = new_g
                    parent[nb]  = par
                    heapq.heappush(open_heap, (new_g + h(nr, nc), nb))
            else:
                # Standard A* step
                new_g = g_score[cur] + move_cost
                if new_g < g_score.get(nb, float('inf')):
                    g_score[nb] = new_g
                    parent[nb]  = cur
                    heapq.heappush(open_heap, (new_g + h(nr, nc), nb))

    return []   # no path found
