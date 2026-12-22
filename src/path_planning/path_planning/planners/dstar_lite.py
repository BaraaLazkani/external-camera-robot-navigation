"""
planners/dstar_lite.py

D* Lite — incremental replanning algorithm by Koenig & Likhachev (2002).
Searches backward from the goal so replanning is cheap on map changes.

Key optimisation vs naive D* Lite: an `_in_open` dict tracks the best key
currently in the heap for each node.  A stale heap entry (key > current
best) is discarded on pop without re-expanding — prevents the O(n²) heap
bloat that makes pure-Python D* Lite slow on large grids.

Interface
---------
    planner = DStarLite(grid)
    path = planner.plan(start_xy, goal_xy)     → list[(x, y)]

    # After a map change:
    planner.update_cell(r, c, occupied=True)
    path = planner.plan_cached(start_xy)       → list[(x, y)]

Or the module-level convenience wrapper:
    plan(grid, start_xy, goal_xy)              → list[(x, y)]

Node representation: all nodes are (row, col) tuples.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Tuple, Dict, Optional, Set

from .utils import neighbours8


class DStarLite:
    """D* Lite planner — optimised for Python with open-set deduplication."""

    def __init__(self, grid):
        self.grid   = grid
        self._goal:  Optional[Tuple[int,int]] = None
        self._start: Optional[Tuple[int,int]] = None
        self._reset()

    def _reset(self):
        self._g:       Dict[Tuple,float] = {}
        self._rhs:     Dict[Tuple,float] = {}
        self._open:    list  = []          # min-heap of (key_tuple, node)
        self._in_open: Dict[Tuple, tuple] = {}  # node → best key in heap
        self._km:      float = 0.0
        self._s_last:  Optional[Tuple[int,int]] = None  # start cell at last search

    # ── Public API ────────────────────────────────────────────────────

    def plan(
        self,
        start_xy: Tuple[float, float],
        goal_xy:  Tuple[float, float],
    ) -> List[Tuple[float, float]]:
        s = self.grid.world_to_cell(*start_xy)
        g = self.grid.world_to_cell(*goal_xy)
        if s is None or g is None:
            return []
        if not self.grid.is_free(*s) or not self.grid.is_free(*g):
            return []

        self._reset()
        self._goal  = g
        self._start = s
        self._s_last = s
        self._rhs[g] = 0.0
        self._insert(g, self._key(g))
        self._compute_shortest()
        return self._extract_path(s, g)

    def plan_cached(self, start_xy: Tuple[float, float]) -> List[Tuple[float, float]]:
        s = self.grid.world_to_cell(*start_xy)
        if s is None or self._goal is None:
            return []
        # D* Lite requirement: when the start moves, km += h(s_last, s_new)
        # so that keys computed before the move remain lower bounds.
        if self._s_last is not None and s != self._s_last:
            self._km += self._h(self._s_last, s)
        self._s_last = s
        self._start = s
        self._compute_shortest()
        return self._extract_path(s, self._goal)

    def update_cell(self, row: int, col: int, occupied: bool) -> None:
        old_occ = self.grid.data[row, col] == 100
        if occupied == old_occ:
            return
        self.grid.data[row, col] = 100 if occupied else 0
        self._update_vertex((row, col))
        for nb, _ in self._successors((row, col)):
            self._update_vertex(nb)

    # ── Priority queue with deduplication ────────────────────────────

    def _insert(self, u: Tuple, k: tuple) -> None:
        """Insert u with key k, or update if k is better than current."""
        old = self._in_open.get(u)
        if old is None or k < old:
            self._in_open[u] = k
            heapq.heappush(self._open, (k, u))

    def _pop(self) -> Optional[Tuple[tuple, Tuple]]:
        """Pop and return (key, node), skipping stale entries."""
        while self._open:
            k, u = heapq.heappop(self._open)
            if self._in_open.get(u) == k:
                del self._in_open[u]
                return k, u
        return None

    def _top_key(self) -> Optional[tuple]:
        """Return the minimum key in the queue, or None if empty."""
        while self._open:
            k, u = self._open[0]
            if self._in_open.get(u) == k:
                return k
            heapq.heappop(self._open)  # stale entry
        return None

    # ── Successor / cost functions ────────────────────────────────────

    def _successors(self, u: Tuple[int,int]) -> List[Tuple[Tuple[int,int], float]]:
        return [((nr, nc), cost)
                for nr, nc, cost in neighbours8(u[0], u[1], self.grid)]

    def _predecessors(self, u):
        return self._successors(u)   # symmetric 8-connected grid

    # ── D* Lite internals ─────────────────────────────────────────────

    def _g_val(self, u) -> float:
        return self._g.get(u, float('inf'))

    def _rhs_val(self, u) -> float:
        return self._rhs.get(u, float('inf'))

    def _h(self, a, b) -> float:
        return math.hypot(a[0]-b[0], a[1]-b[1])

    def _key(self, u) -> tuple:
        g, rhs = self._g_val(u), self._rhs_val(u)
        v = min(g, rhs)
        return (v + self._h(self._start, u) + self._km, v)

    def _update_vertex(self, u) -> None:
        if u != self._goal:
            best = float('inf')
            for s2, cost in self._predecessors(u):
                v = self._g_val(s2) + cost
                if v < best:
                    best = v
            self._rhs[u] = best

        g_u, rhs_u = self._g_val(u), self._rhs_val(u)
        if abs(g_u - rhs_u) > 1e-9:
            self._insert(u, self._key(u))
        elif u in self._in_open:
            # Mark as removed (lazy: will be skipped on pop)
            del self._in_open[u]

    def _compute_shortest(self) -> None:
        s = self._start
        for _ in range(self.grid.rows * self.grid.cols * 4):
            tk = self._top_key()
            if tk is None:
                break    # queue exhausted

            ks = self._key(s)
            g_s, rhs_s = self._g_val(s), self._rhs_val(s)
            # Termination: start is locally consistent AND no better key exists
            if tk >= ks and abs(g_s - rhs_s) < 1e-9 and not math.isinf(g_s):
                break

            result = self._pop()
            if result is None:
                break
            k_old, u = result

            k_new = self._key(u)
            if k_old < k_new:
                self._insert(u, k_new)
                continue

            g_u, rhs_u = self._g_val(u), self._rhs_val(u)
            if g_u > rhs_u:
                self._g[u] = rhs_u
                for nb, _ in self._predecessors(u):
                    self._update_vertex(nb)
            else:
                self._g[u] = float('inf')
                self._update_vertex(u)
                for nb, _ in self._predecessors(u):
                    self._update_vertex(nb)

    def _extract_path(self, start, goal) -> List[Tuple[float, float]]:
        if math.isinf(self._g_val(start)):
            return []
        path_cells = [start]
        cur = start
        max_steps = self.grid.rows * self.grid.cols
        for _ in range(max_steps):
            if cur == goal:
                break
            best_cost = float('inf')
            best_nb   = None
            for nb, move_cost in self._successors(cur):
                c = move_cost + self._g_val(nb)
                if c < best_cost:
                    best_cost = c
                    best_nb   = nb
            if best_nb is None:
                return []
            path_cells.append(best_nb)
            cur = best_nb
        else:
            return []

        return [self.grid.cell_to_world(r, c) for r, c in path_cells]


# ── Module-level convenience wrapper ─────────────────────────────────────────

def plan(grid, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]) -> List[Tuple[float, float]]:
    """Single-shot D* Lite plan (no cached state)."""
    return DStarLite(grid).plan(start_xy, goal_xy)
