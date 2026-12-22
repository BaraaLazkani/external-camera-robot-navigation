"""
planners/dijkstra.py

Uniform-cost Dijkstra on the 8-connected grid.  LOS shortcutting is
applied in the smoothing pipeline (this planner itself is grid-confined).

Interface
---------
    plan(grid, start_xy, goal_xy) -> list[(x, y)]
    Returns [] if no path is found.
"""

from __future__ import annotations

import heapq
from typing import List, Tuple

from .utils import neighbours8, reconstruct_path


def plan(grid, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]) -> List[Tuple[float, float]]:
    s_cell = grid.world_to_cell(*start_xy)
    g_cell = grid.world_to_cell(*goal_xy)

    if s_cell is None or g_cell is None:
        return []
    if not grid.is_free(*s_cell) or not grid.is_free(*g_cell):
        return []

    dist   = {s_cell: 0.0}
    parent = {s_cell: None}
    heap   = [(0.0, s_cell)]
    closed = set()

    while heap:
        d, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)

        if cur == g_cell:
            path = []
            node = g_cell
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return [grid.cell_to_world(r, c) for r, c in path]

        for nr, nc, cost in neighbours8(*cur, grid):
            nb    = (nr, nc)
            new_d = d + cost
            if new_d < dist.get(nb, float('inf')):
                dist[nb]   = new_d
                parent[nb] = cur
                heapq.heappush(heap, (new_d, nb))

    return []
