"""
ekf_node.py

ROS 2 node that fuses IMU predictions (100 Hz) with vision position
updates (~30 Hz) from the triangulation_node to produce a continuous,
drift-corrected pose estimate.

Subscriptions:
  /imu/data               sensor_msgs/Imu             @ 100 Hz
  /robot/pose_estimate    geometry_msgs/PoseWithCovarianceStamped  @ ~30 Hz

Publications:
  /robot/pose_fused       geometry_msgs/PoseWithCovarianceStamped  @ 100 Hz

Usage:
  ros2 run ekf_fusion ekf_node
  ros2 run ekf_fusion ekf_node --ros-args --params-file src/ekf_fusion/config/ekf_params.yaml
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu

from ekf_fusion.ekf import EKF6


class EKFNode(Node):

    def __init__(self):
        super().__init__('ekf_node')

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter('Q_diag',      [1e-3, 1e-3, 1e-4, 1e-2, 1e-2, 1e-3])
        self.declare_parameter('R_diag',      [4e-4, 4e-4])
        self.declare_parameter('gating_chi2', 5.991)
        # Adaptive R parameters
        self.declare_parameter('adaptive_R',           False)
        self.declare_parameter('adaptive_window',      30)
        self.declare_parameter('adaptive_min_samples', 10)
        self.declare_parameter('adaptive_forgetting',  0.95)
        self.declare_parameter('adaptive_R_floor',     5e-5)
        self.declare_parameter('adaptive_R_ceiling',   1e-2)

        Q   = self.get_parameter('Q_diag').value
        R   = self.get_parameter('R_diag').value
        g   = self.get_parameter('gating_chi2').value
        aR  = self.get_parameter('adaptive_R').value
        aw  = self.get_parameter('adaptive_window').value
        ams = self.get_parameter('adaptive_min_samples').value
        afo = self.get_parameter('adaptive_forgetting').value
        afl = self.get_parameter('adaptive_R_floor').value
        ace = self.get_parameter('adaptive_R_ceiling').value

        self._ekf = EKF6(
            list(Q), list(R), float(g),
            adaptive_R=bool(aR),
            adaptive_window=int(aw),
            adaptive_min_samples=int(ams),
            adaptive_forgetting=float(afo),
            adaptive_R_floor=float(afl),
            adaptive_R_ceiling=float(ace),
        )
        self._adaptive_R_enabled = bool(aR)
        self._last_imu_stamp: float | None = None

        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(Imu, '/imu/data',
                                 self._imu_cb, best_effort_qos)
        self.create_subscription(PoseWithCovarianceStamped, '/robot/pose_estimate',
                                 self._vision_cb, reliable_qos)
        self.create_subscription(PoseWithCovarianceStamped, '/robot/reset_pose',
                                 self._reset_cb, reliable_qos)

        self._pub = self.create_publisher(
            PoseWithCovarianceStamped, '/robot/pose_fused', reliable_qos
        )

        self._rejected = 0
        self._accepted = 0
        self.get_logger().info(
            f'EKF node ready  Q={list(Q)}  R={list(R)}  gate={g}  '
            f'adaptive_R={bool(aR)}'
        )

    # ── IMU callback — prediction step ────────────────────────────────────────

    def _imu_cb(self, msg: Imu):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self._last_imu_stamp is None:
            self._last_imu_stamp = stamp
            return

        dt = stamp - self._last_imu_stamp
        self._last_imu_stamp = stamp

        if dt <= 0 or dt > 0.5:
            return

        ax = msg.linear_acceleration.x
        ay = msg.linear_acceleration.y
        oz = msg.angular_velocity.z

        self._ekf.predict(oz, ax, ay, dt)

        if self._ekf.initialized:
            self._publish(msg.header.stamp)

    # ── Hard reset callback ───────────────────────────────────────────────────

    def _reset_cb(self, msg: PoseWithCovarianceStamped):
        """Force the EKF state to the given pose (used by benchmark after teleport)."""
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self._ekf.initialize(x, y, yaw)
        self._last_imu_stamp = None
        self._accepted = 0
        self._rejected = 0
        self.get_logger().info(
            f'EKF hard-reset to ({x:.3f}, {y:.3f}) m, yaw={yaw:.3f} rad'
        )

    # ── Vision callback — update step ─────────────────────────────────────────

    def _vision_cb(self, msg: PoseWithCovarianceStamped):
        x_meas = msg.pose.pose.position.x
        y_meas = msg.pose.pose.position.y

        if not self._ekf.initialized:
            # Yaw unknown from vision (position-only measurement) → starts at 0
            self._ekf.initialize(x_meas, y_meas)
            self.get_logger().info(
                f'EKF initialised at ({x_meas:.3f}, {y_meas:.3f}) m'
            )
            return

        accepted = self._ekf.update(np.array([x_meas, y_meas]))
        if accepted:
            self._accepted += 1
            # Publish on accepted vision updates too — otherwise the fused
            # pose freezes if the IMU stream stalls.
            self._publish(msg.header.stamp)
            # Periodic diagnostic: adaptive R values + mean NIS
            if self._accepted % 50 == 0:
                nis  = self._ekf.mean_nis()
                rdiag = self._ekf.R_diag
                msg_parts = [
                    f'accepted={self._accepted}  rejected={self._rejected}',
                    f'meanNIS={nis:.2f} (target≈2)',
                ]
                if self._adaptive_R_enabled:
                    msg_parts.append(
                        f'R_diag=[{rdiag[0]*1e4:.2f},{rdiag[1]*1e4:.2f}]×10⁻⁴ m²'
                    )
                self.get_logger().info('  '.join(msg_parts))
        else:
            self._rejected += 1
            if self._rejected % 10 == 1:
                self.get_logger().warn(
                    f'Vision gate rejections: {self._rejected} '
                    f'(accepted {self._accepted})'
                )

    # ── Publisher ─────────────────────────────────────────────────────────────

    def _publish(self, stamp):
        state = self._ekf.state   # [x, y, θ, vx, vy, ω]
        P     = self._ekf.covariance

        msg = PoseWithCovarianceStamped()
        msg.header.stamp    = stamp
        msg.header.frame_id = 'world'

        msg.pose.pose.position.x = state[0]
        msg.pose.pose.position.y = state[1]
        msg.pose.pose.position.z = 0.15     # floor prior

        th  = state[2]
        msg.pose.pose.orientation.z = math.sin(th / 2.0)
        msg.pose.pose.orientation.w = math.cos(th / 2.0)

        # 6×6 covariance (row-major): [x, y, z, roll, pitch, yaw]
        # EKF P covers [x, y, θ, vx, vy, ω] — map what we can
        cov = [0.0] * 36
        cov[0]  = P[0, 0]   # x-x
        cov[1]  = P[0, 1]   # x-y
        cov[6]  = P[1, 0]   # y-x
        cov[7]  = P[1, 1]   # y-y
        cov[35] = P[2, 2]   # yaw-yaw
        msg.pose.covariance = cov

        self._pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = EKFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
