"""
planners/utils.py

Shared geometry utilities used by all planners and the smoothing pipeline.

Key exports
-----------
neighbours8(row, col, rows, cols)   → list of (r, c) 8-connected free cells
line_of_sight(grid, r0, c0, r1, c1) → bool  (Bresenham ray-cast)
"""

from __future__ import annotations
import numpy as np
from typing import List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from mapping.occupancy_grid import OccupancyGrid


# 8-connected offsets (dr, dc)
_OFFSETS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def neighbours8(
    row: int,
    col: int,
    grid,          # OccupancyGrid
) -> List[Tuple[int, int, float]]:
    """Return (r, c, cost) for all free 8-connected neighbours.

    Diagonal moves are only allowed when BOTH orthogonal cells are free,
    preventing corner-cutting through obstacle corners."""
    result = []
    for dr, dc in _OFFSETS:
        r2, c2 = row + dr, col + dc
        if not grid.is_free(r2, c2):
            continue
        if dr != 0 and dc != 0:
            # Diagonal: require both orthogonal neighbours to be free
            if not (grid.is_free(row + dr, col) and grid.is_free(row, col + dc)):
                continue
            cost = 1.4142
        else:
            cost = 1.0
        result.append((r2, c2, cost))
    return result


def line_of_sight(
    grid,          # OccupancyGrid
    r0: int, c0: int,
    r1: int, c1: int,
) -> bool:
    """Thick Bresenham ray-cast: True if the segment (r0,c0)→(r1,c1) is
    entirely within free cells in `grid`.

    At every diagonal step both orthogonal neighbour cells are checked as
    well, so the ray cannot slip between two diagonally-adjacent obstacle
    cells (corner-cutting)."""
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    r, c = r0, c0
    sr = 1 if r1 > r0 else -1
    sc = 1 if c1 > c0 else -1

    if dc > dr:
        err = dc / 2
        while c != c1:
            if not grid.is_free(r, c):
                return False
            err -= dr
            if err < 0:
                # Diagonal transition: also test both orthogonal neighbours
                if not (grid.is_free(r + sr, c) and grid.is_free(r, c + sc)):
                    return False
                r += sr
                err += dc
            c += sc
    else:
        err = dr / 2
        while r != r1:
            if not grid.is_free(r, c):
                return False
            err -= dc
            if err < 0:
                # Diagonal transition: also test both orthogonal neighbours
                if not (grid.is_free(r, c + sc) and grid.is_free(r + sr, c)):
                    return False
                c += sc
                err += dr
            r += sr

    return grid.is_free(r1, c1)


def line_of_sight_xy(
    grid,
    x0: float, y0: float,
    x1: float, y1: float,
    n_samples: int = 20,
) -> bool:
    """World-coordinate LOS check by sampling `n_samples` points along the
    segment and testing each against the inflated grid."""
    for t in np.linspace(0.0, 1.0, n_samples):
        x = x0 + t * (x1 - x0)
        y = y0 + t * (y1 - y0)
        if not grid.is_free_xy(x, y):
            return False
    return True


def reconstruct_path(parent: dict, start: tuple, goal: tuple) -> List[tuple]:
    """Walk `parent` pointers from goal back to start."""
    path = []
    cur = goal
    while cur != start:
        path.append(cur)
        cur = parent[cur]
    path.append(start)
    path.reverse()
    return path
