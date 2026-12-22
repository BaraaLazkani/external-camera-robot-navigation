"""
controllers/stanley.py

Stanley controller for Ackermann steering (front-axle formulation).
Used in the Stanford DARPA Grand Challenge vehicle.

Steering law:
    δ = ψ + atan(k · e / (v + ε))

where ψ = heading error (robot heading vs path tangent)
      e = cross-track error at the front axle (signed, +left)
      k = gain
      ε = small constant to avoid division by zero at low speed
      v = current speed

Interface
---------
    ctrl = Stanley(wheelbase=0.3, gain=1.0, speed=0.35, goal_tol=0.25)
    ctrl.set_path(path_xy)
    speed, steer = ctrl.compute(x, y, theta)

Returns (0.0, 0.0) when no path is set or goal is reached.
"""

from __future__ import annotations

import math
from typing import List, Tuple, Optional


class Stanley:
    """Stanley path-following controller for an Ackermann vehicle."""

    def __init__(
        self,
        wheelbase:  float = 0.30,
        gain:       float = 1.5,    # cross-track gain k
        speed:      float = 0.35,   # cruise speed [m/s]
        max_steer:  float = 0.52,   # max |steering angle| [rad]
        goal_tol:   float = 0.25,   # goal reached threshold [m]
        eps:        float = 0.10,   # velocity softening constant [m/s]
        curvature_slowdown: bool = True,
    ):
        self.L         = wheelbase
        self.k         = gain
        self.speed     = speed
        self.max_steer = max_steer
        self.goal_tol  = goal_tol
        self.eps       = eps
        self.curvature_slowdown = curvature_slowdown

        self._path:      Optional[List[Tuple[float,float]]] = None
        self._goal_done: bool = False

    # ── Public API ────────────────────────────────────────────────────

    def set_path(self, path_xy: List[Tuple[float,float]]) -> None:
        self._path      = list(path_xy)
        self._goal_done = False

    @property
    def goal_reached(self) -> bool:
        return self._goal_done

    def compute(
        self,
        x: float,
        y: float,
        theta: float,
    ) -> Tuple[float, float]:
        """Return (speed [m/s], steering_angle [rad])."""

        if self._path is None or self._goal_done:
            return 0.0, 0.0

        goal = self._path[-1]
        d_goal = math.hypot(x - goal[0], y - goal[1])
        if d_goal <= self.goal_tol:
            self._goal_done = True
            return 0.0, 0.0

        # Front-axle position
        fa_x = x + self.L * math.cos(theta)
        fa_y = y + self.L * math.sin(theta)

        # Find closest path point to front axle
        best_i = 0; best_d = float('inf')
        for i in range(len(self._path)):
            d = math.hypot(fa_x - self._path[i][0], fa_y - self._path[i][1])
            if d < best_d:
                best_d = d; best_i = i

        # Path tangent heading at best_i
        if best_i < len(self._path) - 1:
            dx = self._path[best_i+1][0] - self._path[best_i][0]
            dy = self._path[best_i+1][1] - self._path[best_i][1]
        else:
            dx = self._path[-1][0] - self._path[-2][0]
            dy = self._path[-1][1] - self._path[-2][1]
        path_theta = math.atan2(dy, dx)

        # Heading error ψ
        psi = _angle_diff(path_theta, theta)

        # Cross-track error e (signed: positive = robot left of path)
        e = _cross_track_error(fa_x, fa_y, self._path[best_i],
                               path_theta)

        # Speed: reduce when far off-track or large heading error.
        # Computed BEFORE the steering law so the Stanley formula uses the
        # same speed that is actually commanded (control law and published
        # speed must agree).
        v = self.speed
        if self.curvature_slowdown:
            v = max(0.05, self.speed * math.cos(psi))

        # Stanley control law
        delta = psi + math.atan2(self.k * e, v + self.eps)
        delta = max(-self.max_steer, min(self.max_steer, delta))

        return v, delta


# ── Helpers ───────────────────────────────────────────────────────────────────

def _angle_diff(a, b):
    """Return a - b normalised to (-π, π)."""
    d = a - b
    return math.atan2(math.sin(d), math.cos(d))


def _cross_track_error(fa_x, fa_y, path_pt, path_theta):
    """Signed cross-track error per the Stanley paper convention:
    positive when the front axle is to the RIGHT of the path tangent
    (i.e., the path is to the left → steer left to correct).
    With the Stanley law δ = ψ + atan(k·e/v):
      e > 0 → front axle right of path → δ pulls vehicle left  ✓
      e < 0 → front axle left of path  → δ pulls vehicle right ✓
    """
    dx = fa_x - path_pt[0]
    dy = fa_y - path_pt[1]
    # Perpendicular component in path frame; sign: +right of path
    perp = math.sin(path_theta) * dx - math.cos(path_theta) * dy
    return perp
