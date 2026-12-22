"""
planner_node.py

ROS 2 node that subscribes to /map and /robot/pose_fused, runs the selected
path planner to a fixed goal, applies the smoothing pipeline, and publishes
the result as nav_msgs/Path on /plan.

Subscriptions
-------------
  /map                  nav_msgs/OccupancyGrid           (TRANSIENT_LOCAL — latched)
  /robot/pose_fused     geometry_msgs/PoseWithCovarianceStamped

Publications
------------
  /plan                 nav_msgs/Path

Services / topics consumed by mission_node
------------------------------------------
  /replan               std_msgs/Empty   → triggers a new plan from current pose

Usage
-----
  ros2 run path_planning planner_node
  ros2 run path_planning planner_node --ros-args \
      --params-file src/path_planning/config/planner_params.yaml
"""

import time
import math
import importlib
from typing import List, Tuple, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid as OGMsg, Path
from std_msgs.msg import Empty

from mapping.occupancy_grid import OccupancyGrid
from path_planning.planners import smoothing


class PlannerNode(Node):

    def __init__(self):
        super().__init__('planner_node')

        # ── Parameters ────────────────────────────────────────────────
        self.declare_parameter('goal_x',   2.5)
        self.declare_parameter('goal_y',   2.5)
        self.declare_parameter('planner',  'astar')
        # Smoothing params
        self.declare_parameter('smooth.los_samples',       25)
        self.declare_parameter('smooth.w_data',            0.30)
        self.declare_parameter('smooth.w_smooth',          0.50)
        self.declare_parameter('smooth.smooth_iter',       500)
        self.declare_parameter('smooth.resample_spacing',  0.10)
        self.declare_parameter('smooth.min_turning_radius', 0.52)
        # RRT params
        self.declare_parameter('rrt.max_iter',      5000)
        self.declare_parameter('rrt.step',          0.30)
        self.declare_parameter('rrt.goal_bias',     0.10)
        self.declare_parameter('rrt.goal_tol',      0.20)
        self.declare_parameter('rrt.rewire_radius', 0.80)
        # Potential field params
        self.declare_parameter('potential_field.max_iter',  3000)
        self.declare_parameter('potential_field.step',      0.05)
        self.declare_parameter('potential_field.goal_tol',  0.15)
        self.declare_parameter('potential_field.k_att',     1.0)
        self.declare_parameter('potential_field.k_rep',     0.5)
        self.declare_parameter('potential_field.rep_radius', 0.60)

        self._goal_xy  = (
            float(self.get_parameter('goal_x').value),
            float(self.get_parameter('goal_y').value),
        )
        self._planner_name = str(self.get_parameter('planner').value)
        self._smooth_cfg = {
            'los_samples':      int(self.get_parameter('smooth.los_samples').value),
            'w_data':           float(self.get_parameter('smooth.w_data').value),
            'w_smooth':         float(self.get_parameter('smooth.w_smooth').value),
            'smooth_iter':      int(self.get_parameter('smooth.smooth_iter').value),
            'resample_spacing': float(self.get_parameter('smooth.resample_spacing').value),
            'min_turning_radius': float(self.get_parameter('smooth.min_turning_radius').value),
        }
        self._rrt_cfg = {
            'max_iter':     int(self.get_parameter('rrt.max_iter').value),
            'step':         float(self.get_parameter('rrt.step').value),
            'goal_bias':    float(self.get_parameter('rrt.goal_bias').value),
            'goal_tol':     float(self.get_parameter('rrt.goal_tol').value),
            'rewire_radius': float(self.get_parameter('rrt.rewire_radius').value),
        }
        self._pf_cfg = {
            'max_iter':   int(self.get_parameter('potential_field.max_iter').value),
            'step':       float(self.get_parameter('potential_field.step').value),
            'goal_tol':   float(self.get_parameter('potential_field.goal_tol').value),
            'k_att':      float(self.get_parameter('potential_field.k_att').value),
            'k_rep':      float(self.get_parameter('potential_field.k_rep').value),
            'rep_radius': float(self.get_parameter('potential_field.rep_radius').value),
        }

        # ── Load planner module ───────────────────────────────────────
        try:
            self._planner_mod = importlib.import_module(
                f'path_planning.planners.{self._planner_name}'
            )
            self.get_logger().info(f'Loaded planner: {self._planner_name}')
        except ImportError as e:
            self.get_logger().error(f'Cannot load planner "{self._planner_name}": {e}')
            raise

        # ── State ─────────────────────────────────────────────────────
        self._grid:      Optional[OccupancyGrid] = None
        self._start_xy:  Optional[Tuple[float,float]] = None
        self._plan_done: bool = False
        self._last_attempt: float = 0.0   # monotonic time of last plan attempt
        self._min_attempt_period: float = 0.5   # s — rate-limit retries from /robot/pose_fused

        # ── QoS ───────────────────────────────────────────────────────
        latched_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── Subscriptions ─────────────────────────────────────────────
        self.create_subscription(OGMsg, '/map', self._map_cb, latched_qos)
        self.create_subscription(PoseWithCovarianceStamped, '/robot/pose_fused',
                                 self._pose_cb, reliable_qos)
        self.create_subscription(Empty, '/replan', self._replan_cb, reliable_qos)

        # ── Publisher ─────────────────────────────────────────────────
        self._pub = self.create_publisher(Path, '/plan', reliable_qos)

        self.get_logger().info(
            f'Planner node ready  planner={self._planner_name}  '
            f'goal=({self._goal_xy[0]:.2f}, {self._goal_xy[1]:.2f})'
        )

    # ── Callbacks ─────────────────────────────────────────────────────

    def _map_cb(self, msg: OGMsg) -> None:
        """Reconstruct OccupancyGrid from the ROS message."""
        rows = msg.info.height
        cols = msg.info.width
        res  = msg.info.resolution
        ox   = msg.info.origin.position.x + res / 2.0
        oy   = msg.info.origin.position.y + res / 2.0

        data = np.array(msg.data, dtype=np.int8).reshape(rows, cols)
        from mapping.occupancy_grid import OccupancyGrid as Grid
        self._grid = Grid(
            data=data,
            resolution=res,
            origin_x=ox,
            origin_y=oy,
            width=cols * res,
            height=rows * res,
        )
        self.get_logger().info(
            f'Map received: {cols}×{rows} cells, res={res} m'
        )
        if not self._plan_done:
            self._try_plan()

    def _pose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        self._start_xy = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
        )
        if self._plan_done or self._grid is None:
            return   # don't hammer _try_plan at pose rate while map is missing / plan exists
        if time.monotonic() - self._last_attempt < self._min_attempt_period:
            return   # rate-limit retries (pose arrives at ~100 Hz)
        self._try_plan()

    def _replan_cb(self, _) -> None:
        self._plan_done = False
        self._try_plan()

    # ── Planning ──────────────────────────────────────────────────────

    def _try_plan(self) -> None:
        self._last_attempt = time.monotonic()
        if self._grid is None:
            self.get_logger().warn('Cannot plan: map not received yet (waiting for /map)')
            return
        if self._start_xy is None:
            self.get_logger().warn('Cannot plan: pose not received yet (waiting for /robot/pose_fused)')
            return

        # Never plan from inside an occupied/inflated cell — nudge to the
        # nearest free cell instead (EKF may report a pose inside the
        # inflation zone after a collision or teleport).
        start_xy = self._start_xy
        if not self._grid.is_free_xy(*start_xy):
            nudged = self._nearest_free_xy(*start_xy)
            if nudged is None:
                self.get_logger().warn(
                    f'Start {start_xy} is inside an occupied cell and no free '
                    f'cell found within 0.5 m — skipping plan'
                )
                return
            self.get_logger().warn(
                f'Start ({start_xy[0]:.3f}, {start_xy[1]:.3f}) is occupied/inflated — '
                f'nudged to nearest free cell ({nudged[0]:.3f}, {nudged[1]:.3f})'
            )
            start_xy = nudged

        t0  = time.perf_counter()
        raw = self._call_planner(start_xy, self._goal_xy)
        t1  = time.perf_counter()

        if not raw:
            self.get_logger().warn(
                f'Planner {self._planner_name} found no path from '
                f'{start_xy} to {self._goal_xy}'
            )
            return

        raw_len = self._path_length(raw)

        # Smoothing
        t2  = time.perf_counter()
        smooth = smoothing.smooth_path(raw, self._grid, self._smooth_cfg)
        t3  = time.perf_counter()

        smooth_len = self._path_length(smooth)

        self.get_logger().info(
            f'Plan: planner={self._planner_name}  '
            f'raw_pts={len(raw)}  smooth_pts={len(smooth)}  '
            f'raw_len={raw_len*100:.1f} cm  '
            f'smooth_len={smooth_len*100:.1f} cm  '
            f'plan_ms={1000*(t1-t0):.1f}  smooth_ms={1000*(t3-t2):.1f}'
        )

        self._publish_plan(smooth)
        self._plan_done = True

    def _nearest_free_xy(
        self, x: float, y: float, max_radius_m: float = 0.5,
    ) -> Optional[Tuple[float, float]]:
        """Find the free cell nearest to world (x, y) within max_radius_m.
        Searches outward ring by ring; returns its world centre, or None."""
        cell = self._grid.world_to_cell(x, y)
        if cell is None:
            return None
        r0, c0 = cell
        max_cells = max(1, int(max_radius_m / self._grid.resolution + 0.5))
        for radius in range(1, max_cells + 1):
            best = None
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if max(abs(dr), abs(dc)) != radius:
                        continue   # only the ring at this radius
                    if self._grid.is_free(r0 + dr, c0 + dc):
                        wx, wy = self._grid.cell_to_world(r0 + dr, c0 + dc)
                        d = math.hypot(wx - x, wy - y)
                        if best is None or d < best[0]:
                            best = (d, (wx, wy))
            if best is not None:
                return best[1]
        return None

    def _call_planner(
        self,
        start_xy: Tuple[float,float],
        goal_xy:  Tuple[float,float],
    ) -> List[Tuple[float,float]]:
        mod = self._planner_mod
        name = self._planner_name

        if name in ('rrt', 'rrt_star'):
            c = self._rrt_cfg
            if name == 'rrt':
                return mod.plan(self._grid, start_xy, goal_xy,
                                max_iter=c['max_iter'], step=c['step'],
                                goal_bias=c['goal_bias'], goal_tol=c['goal_tol'])
            else:
                return mod.plan(self._grid, start_xy, goal_xy,
                                max_iter=c['max_iter'], step=c['step'],
                                goal_bias=c['goal_bias'], goal_tol=c['goal_tol'],
                                rewire_radius=c['rewire_radius'])
        elif name == 'potential_field':
            c = self._pf_cfg
            return mod.plan(self._grid, start_xy, goal_xy,
                            max_iter=c['max_iter'], step=c['step'],
                            goal_tol=c['goal_tol'], k_att=c['k_att'],
                            k_rep=c['k_rep'], rep_radius=c['rep_radius'])
        else:
            return mod.plan(self._grid, start_xy, goal_xy)

    def _publish_plan(self, path: List[Tuple[float,float]]) -> None:
        msg = Path()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        for x, y in path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self._pub.publish(msg)

    @staticmethod
    def _path_length(path: List[Tuple[float,float]]) -> float:
        d = 0.0
        for i in range(1, len(path)):
            dx = path[i][0] - path[i-1][0]
            dy = path[i][1] - path[i-1][1]
            d += math.hypot(dx, dy)
        return d


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
