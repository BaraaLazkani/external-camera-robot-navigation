"""
occupancy_grid.py

Pure-NumPy occupancy grid for the 8×8 m arena.  No ROS imports — this module
is the algorithm layer; the ROS node wraps it.

Usage
-----
    grid = OccupancyGrid.from_config(cfg)       # build from a dict
    cell = grid.world_to_cell(x, y)             # (row, col)  or None if OOB
    xy   = grid.cell_to_world(r, c)             # (x, y) centre of cell
    free = grid.is_free(r, c)                   # True if not occupied/inflated
    grid.inflate(radius_m)                      # grow obstacles by radius_m

The grid stores int8 values in ROS occupancy convention:
    0   — free
    100 — occupied / inflated
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class ObstacleSpec:
    x: float          # world X of centre
    y: float          # world Y of centre
    size: float       # full edge length of the (square) obstacle [m]


@dataclass
class OccupancyGrid:
    """2-D occupancy grid for a rectangular arena."""

    # Grid data — row 0 is the BOTTOM of the world (y = origin_y)
    data: np.ndarray          # shape (rows, cols), int8, 0=free / 100=occupied

    # Geometry
    resolution: float         # m per cell
    origin_x: float           # world X of cell (0, 0) centre
    origin_y: float           # world Y of cell (0, 0) centre

    # Metadata stored for callers
    width: float              # arena width  in X [m]
    height: float             # arena height in Y [m]
    obstacles: List[ObstacleSpec] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: dict) -> "OccupancyGrid":
        """Build a grid from a config dict.

        Expected keys
        -------------
        arena:
          x_min, x_max, y_min, y_max  — world bounds [m]
        resolution: float             — cell size [m]
        inflation_radius: float       — obstacle inflation [m]
        obstacles:
          - {x: …, y: …, size: …}
        """
        arena    = cfg['arena']
        res      = float(cfg['resolution'])
        x_min    = float(arena['x_min'])
        x_max    = float(arena['x_max'])
        y_min    = float(arena['y_min'])
        y_max    = float(arena['y_max'])

        width_m  = x_max - x_min
        height_m = y_max - y_min
        cols     = int(round(width_m  / res))
        rows     = int(round(height_m / res))

        data = np.zeros((rows, cols), dtype=np.int8)

        obstacles = []
        for obs in cfg.get('obstacles', []):
            obstacles.append(ObstacleSpec(
                x=float(obs['x']),
                y=float(obs['y']),
                size=float(obs['size']),
            ))

        grid = cls(
            data=data,
            resolution=res,
            origin_x=x_min + res / 2.0,   # centre of cell (0,0)
            origin_y=y_min + res / 2.0,
            width=width_m,
            height=height_m,
            obstacles=obstacles,
        )

        # Mark raw obstacles
        for obs in obstacles:
            half = obs.size / 2.0
            r0, c0 = grid._world_to_cell_raw(obs.x - half, obs.y - half)
            r1, c1 = grid._world_to_cell_raw(obs.x + half, obs.y + half)
            r0 = max(0, r0); c0 = max(0, c0)
            r1 = min(rows - 1, r1); c1 = min(cols - 1, c1)
            data[r0:r1+1, c0:c1+1] = 100

        # Inflate
        infl = float(cfg.get('inflation_radius', 0.20))
        if infl > 0:
            grid.inflate(infl)

        return grid

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _world_to_cell_raw(self, x: float, y: float) -> Tuple[int, int]:
        """Convert without bounds check — caller clips.

        Uses math.floor(v + 0.5) (round-half-up) instead of int(v + 0.5):
        int() truncates toward zero, which is asymmetric for negative
        offsets (int(-0.4) == 0, not -1) and mis-binned the negative half
        of the arena."""
        col = math.floor((x - self.origin_x) / self.resolution + 0.5)
        row = math.floor((y - self.origin_y) / self.resolution + 0.5)
        return row, col

    def world_to_cell(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Return (row, col) for world (x, y), or None if out of bounds."""
        rows, cols = self.data.shape
        row, col = self._world_to_cell_raw(x, y)
        if 0 <= row < rows and 0 <= col < cols:
            return row, col
        return None

    def cell_to_world(self, row: int, col: int) -> Tuple[float, float]:
        """Return (x, y) world-frame centre of the given cell."""
        x = self.origin_x + col * self.resolution
        y = self.origin_y + row * self.resolution
        return x, y

    def is_free(self, row: int, col: int) -> bool:
        """Return True if the cell exists and is free (value == 0)."""
        rows, cols = self.data.shape
        if 0 <= row < rows and 0 <= col < cols:
            return int(self.data[row, col]) == 0
        return False

    def is_free_xy(self, x: float, y: float) -> bool:
        """Convenience: is world position (x, y) in a free cell?"""
        cell = self.world_to_cell(x, y)
        if cell is None:
            return False
        return self.is_free(*cell)

    # ------------------------------------------------------------------
    # Inflation
    # ------------------------------------------------------------------

    def inflate(self, radius_m: float) -> None:
        """Grow all occupied cells by `radius_m` using a circular structuring
        element — Minkowski sum with a disc of the given radius."""
        import scipy.ndimage as ndi
        radius_cells = radius_m / self.resolution
        struct_size  = int(2 * radius_cells + 1)
        cx = struct_size // 2
        cy = struct_size // 2
        ys, xs = np.ogrid[:struct_size, :struct_size]
        struct = ((xs - cx)**2 + (ys - cy)**2) <= radius_cells**2
        occupied = (self.data == 100).astype(bool)
        inflated  = ndi.binary_dilation(occupied, structure=struct)
        self.data[inflated] = 100

    # ------------------------------------------------------------------
    # nav_msgs/OccupancyGrid-compatible flat array
    # ------------------------------------------------------------------

    def to_ros_data(self) -> list:
        """Return a flat list suitable for nav_msgs/OccupancyGrid.data.
        ROS convention: row-major, row 0 = bottom (y_min) of the world."""
        return self.data.flatten().tolist()

    @property
    def rows(self) -> int:
        return self.data.shape[0]

    @property
    def cols(self) -> int:
        return self.data.shape[1]
