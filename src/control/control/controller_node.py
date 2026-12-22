"""
controller_node.py

ROS 2 node that subscribes to /plan and /robot/pose_fused, runs the selected
path-following controller at a fixed rate, and publishes AckermannDriveStamped
on /cmd_ackermann.

Subscriptions
-------------
  /plan               nav_msgs/Path
  /robot/pose_fused   geometry_msgs/PoseWithCovarianceStamped

Publications
------------
  /cmd_ackermann      ackermann_msgs/AckermannDriveStamped  @ control_hz Hz
  /goal_reached       std_msgs/Bool

Usage
-----
  ros2 run control controller_node
  ros2 run control controller_node --ros-args \
      --params-file src/control/config/controller_params.yaml
"""

import math
import importlib
from typing import List, Tuple, Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Path
from std_msgs.msg import Bool
from ackermann_msgs.msg import AckermannDriveStamped


class ControllerNode(Node):

    def __init__(self):
        super().__init__('controller_node')

        # ── Parameters ────────────────────────────────────────────────
        self.declare_parameter('controller',   'pure_pursuit')
        self.declare_parameter('wheelbase',    0.30)
        self.declare_parameter('max_steer',    0.52)
        self.declare_parameter('speed',        0.35)
        self.declare_parameter('goal_tol',     0.25)
        self.declare_parameter('control_hz',   20)
        # Pure Pursuit
        self.declare_parameter('pure_pursuit.lookahead',          0.60)
        self.declare_parameter('pure_pursuit.min_speed',          0.05)
        self.declare_parameter('pure_pursuit.curvature_slowdown', True)
        # Stanley
        self.declare_parameter('stanley.gain',               1.5)
        self.declare_parameter('stanley.eps',                0.10)
        self.declare_parameter('stanley.curvature_slowdown', True)

        ctrl_name = str(self.get_parameter('controller').value)
        L         = float(self.get_parameter('wheelbase').value)
        max_steer = float(self.get_parameter('max_steer').value)
        speed     = float(self.get_parameter('speed').value)
        goal_tol  = float(self.get_parameter('goal_tol').value)
        hz        = int(self.get_parameter('control_hz').value)

        # ── Instantiate controller ────────────────────────────────────
        if ctrl_name == 'pure_pursuit':
            from control.controllers.pure_pursuit import PurePursuit
            self._ctrl = PurePursuit(
                wheelbase=L,
                lookahead=float(self.get_parameter('pure_pursuit.lookahead').value),
                speed=speed,
                max_steer=max_steer,
                goal_tol=goal_tol,
                min_speed=float(self.get_parameter('pure_pursuit.min_speed').value),
                curvature_slowdown=bool(self.get_parameter('pure_pursuit.curvature_slowdown').value),
            )
        elif ctrl_name == 'stanley':
            from control.controllers.stanley import Stanley
            self._ctrl = Stanley(
                wheelbase=L,
                gain=float(self.get_parameter('stanley.gain').value),
                speed=speed,
                max_steer=max_steer,
                goal_tol=goal_tol,
                eps=float(self.get_parameter('stanley.eps').value),
                curvature_slowdown=bool(self.get_parameter('stanley.curvature_slowdown').value),
            )
        else:
            raise ValueError(f'Unknown controller: {ctrl_name}')

        self._ctrl_name = ctrl_name
        self._pose: Optional[Tuple[float,float,float]] = None   # (x, y, theta)
        self._pose_time = None          # rclpy.time.Time of last received pose
        self._pose_timeout = 1.0        # [s] — stale-pose safety stop
        self._goal_notified = False

        # ── QoS ───────────────────────────────────────────────────────
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── Subscriptions ─────────────────────────────────────────────
        self.create_subscription(Path, '/plan', self._plan_cb, reliable_qos)
        self.create_subscription(PoseWithCovarianceStamped, '/robot/pose_fused',
                                 self._pose_cb, reliable_qos)

        # ── Publishers ────────────────────────────────────────────────
        self._cmd_pub  = self.create_publisher(AckermannDriveStamped,
                                               '/cmd_ackermann', reliable_qos)
        self._goal_pub = self.create_publisher(Bool, '/goal_reached', reliable_qos)

        # ── Control timer ─────────────────────────────────────────────
        self.create_timer(1.0 / hz, self._control_cb)

        self.get_logger().info(
            f'Controller node ready  ctrl={ctrl_name}  '
            f'L={L} m  speed={speed} m/s  hz={hz}'
        )

    # ── Callbacks ─────────────────────────────────────────────────────

    def _plan_cb(self, msg: Path) -> None:
        path = [(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses]
        if len(path) < 2:
            self.get_logger().warn('Received empty/trivial plan, ignoring.')
            return
        self._ctrl.set_path(path)
        self._goal_notified = False
        self.get_logger().info(f'New plan received: {len(path)} waypoints')

    def _pose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        # Extract yaw from quaternion
        oz = msg.pose.pose.orientation.z
        ow = msg.pose.pose.orientation.w
        theta = 2.0 * math.atan2(oz, ow)
        self._pose = (x, y, theta)
        self._pose_time = self.get_clock().now()

    def _control_cb(self) -> None:
        if self._pose is None:
            self._publish_cmd(0.0, 0.0)
            return

        # Safety: if the pose stream is stale (EKF died), stop instead of
        # steering from an old pose at full speed forever.
        age = (self.get_clock().now() - self._pose_time).nanoseconds * 1e-9
        if age > self._pose_timeout:
            self._publish_cmd(0.0, 0.0)
            self.get_logger().warn(
                f'Pose stale ({age:.1f} s > {self._pose_timeout} s) — '
                'publishing zero command.',
                throttle_duration_sec=2.0,
            )
            return

        x, y, theta = self._pose
        v, delta = self._ctrl.compute(x, y, theta)

        self._publish_cmd(v, delta)

        if self._ctrl.goal_reached and not self._goal_notified:
            self._goal_notified = True
            self._goal_pub.publish(Bool(data=True))
            self.get_logger().info(
                f'Goal reached at ({x:.3f}, {y:.3f}) m'
            )

    # ── Publisher ─────────────────────────────────────────────────────

    def _publish_cmd(self, speed: float, steer: float) -> None:
        msg = AckermannDriveStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.drive.speed          = float(speed)
        msg.drive.steering_angle = float(steer)
        self._cmd_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
