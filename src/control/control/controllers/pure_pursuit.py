"""
controllers/pure_pursuit.py

Pure Pursuit controller adapted for Ackermann steering (kinematic bicycle model).
Based on the carrot-point geometry from the old waypoint_follower.py (diff-drive),
converted to produce a steering angle instead of angular velocity.

Steering law (rear-axle formulation):
    α = angle from robot heading to the carrot point (in robot frame)
    δ = atan(2 · L · sin(α) / L_d)

where L   = wheelbase [m]
      L_d = lookahead distance [m]

Interface
---------
    ctrl = PurePursuit(wheelbase=0.3, lookahead=0.6, speed=0.4, goal_tol=0.25)
    ctrl.set_path(path_xy)
    speed, steer = ctrl.compute(x, y, theta)

Returns (0.0, 0.0) when no path is set or goal is reached.
"""

from __future__ import annotations

import math
from typing import List, Tuple, Optional


class PurePursuit:
    """Pure Pursuit path-following controller for an Ackermann vehicle."""

    def __init__(
        self,
        wheelbase:   float = 0.30,
        lookahead:   float = 0.60,   # L_d [m]
        speed:       float = 0.35,   # cruise speed [m/s]
        max_steer:   float = 0.52,   # max |steering angle| [rad]
        goal_tol:    float = 0.25,   # goal reached threshold [m]
        min_speed:   float = 0.05,   # floor speed when path following
        curvature_slowdown: bool = True,  # slow down for sharp curves
    ):
        self.L          = wheelbase
        self.L_d        = lookahead
        self.speed      = speed
        self.max_steer  = max_steer
        self.goal_tol   = goal_tol
        self.min_speed  = min_speed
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
        """Return (speed [m/s], steering_angle [rad]).
        Call at a fixed rate (≥ 10 Hz) as long as the path is active."""

        if self._path is None or self._goal_done:
            return 0.0, 0.0

        goal = self._path[-1]
        d_goal = math.hypot(x - goal[0], y - goal[1])
        if d_goal <= self.goal_tol:
            self._goal_done = True
            return 0.0, 0.0

        # Find carrot point L_d ahead along the path
        carrot = self._carrot_point(x, y)

        # Angle from rear axle to carrot in robot frame
        alpha = math.atan2(carrot[1] - y, carrot[0] - x) - theta
        # Normalise to (-π, π)
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))

        # Steering angle — δ = atan(2L·sinα / L_d) with the CONFIGURED
        # lookahead L_d in the denominator. Using the chord to the carrot
        # (d_car) instead makes steering far too aggressive when the robot
        # is well off the path (d_car << L_d).
        delta = math.atan2(2.0 * self.L * math.sin(alpha), self.L_d)
        delta = max(-self.max_steer, min(self.max_steer, delta))

        # Speed: reduce for sharp steering
        v = self.speed
        if self.curvature_slowdown:
            v = max(self.min_speed,
                    self.speed * math.cos(alpha))

        return v, delta

    # ── Internals ─────────────────────────────────────────────────────

    def _carrot_point(self, x: float, y: float) -> Tuple[float, float]:
        """Find the point L_d ahead along the path.

        Algorithm (adapted from waypoint_follower.py):
        1. Find the path segment closest to the robot.
        2. Project the robot onto that segment.
        3. Walk ahead L_d along the remaining path.
        """
        path = self._path

        # Find closest segment
        best_i  = 0
        best_t  = 0.0
        best_d2 = float('inf')
        for i in range(len(path) - 1):
            ax, ay = path[i]
            bx, by = path[i+1]
            dx, dy = bx - ax, by - ay
            seg_len2 = dx*dx + dy*dy
            if seg_len2 < 1e-9:
                continue
            t = ((x-ax)*dx + (y-ay)*dy) / seg_len2
            t = max(0.0, min(1.0, t))
            px = ax + t*dx
            py = ay + t*dy
            d2 = (x-px)**2 + (y-py)**2
            if d2 < best_d2:
                best_d2 = d2; best_i = i; best_t = t

        # Walk L_d ahead from the projection
        # Start position along path
        ax, ay = path[best_i]
        bx, by = path[best_i+1]
        proj_x = ax + best_t*(bx-ax)
        proj_y = ay + best_t*(by-ay)

        remaining = self.L_d
        cx, cy    = proj_x, proj_y

        for j in range(best_i, len(path)-1):
            if j == best_i:
                nx, ny = path[j+1]
                start_x, start_y = proj_x, proj_y
            else:
                nx, ny = path[j+1]
                start_x, start_y = path[j]

            seg = math.hypot(nx-start_x, ny-start_y)
            if seg >= remaining:
                t = remaining / max(seg, 1e-9)
                cx = start_x + t*(nx-start_x)
                cy = start_y + t*(ny-start_y)
                remaining = 0.0
                break
            remaining -= seg
            cx, cy = nx, ny

        # If L_d overshot the end, use the goal
        if remaining > 0:
            cx, cy = path[-1]

        return cx, cy
