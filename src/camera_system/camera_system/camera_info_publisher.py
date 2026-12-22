"""
camera_info_publisher.py

Publishes sensor_msgs/CameraInfo for each of the 3 external cameras.

Gazebo does not reliably publish camera_info via ros_gz_bridge for our
sensor setup, so we compute and publish it ourselves from the known SDF
parameters stored in camera_params.yaml.

The K matrix is computed analytically from image size and FOV:
    fx = fy = (width / 2) / tan(fov_h / 2)
    cx = width  / 2
    cy = height / 2

No distortion (D = zeros) because Gazebo cameras are ideal pinhole cameras.

Published topics (30 Hz each):
    /cam1/camera_info  (sensor_msgs/CameraInfo)
    /cam2/camera_info
    /cam3/camera_info
"""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo
import yaml
import os
from ament_index_python.packages import get_package_share_directory


class CameraInfoPublisher(Node):

    def __init__(self):
        super().__init__('camera_info_publisher')

        # Load camera params
        params_file = os.path.join(
            get_package_share_directory('camera_system'),
            'config', 'camera_params.yaml'
        )
        with open(params_file, 'r') as f:
            config = yaml.safe_load(f)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self._publishers = []
        self._msgs = []

        for cam_name, cam in config['cameras'].items():
            pub = self.create_publisher(CameraInfo, cam['info_topic'], qos)
            msg = self._build_camera_info(cam, cam_name)
            self._publishers.append(pub)
            self._msgs.append(msg)
            self.get_logger().info(
                f"{cam_name}: publishing on {cam['info_topic']}  "
                f"fx={msg.k[0]:.1f}  cx={msg.k[2]:.1f}  cy={msg.k[5]:.1f}"
            )

        # Publish at 30 Hz
        self.create_timer(1.0 / 30.0, self._publish)

    def _build_camera_info(self, cam: dict, cam_name: str) -> CameraInfo:
        """Build a CameraInfo message from SDF camera parameters."""
        W = cam['width']
        H = cam['height']
        fov_h = cam['fov_h']

        # Focal lengths in pixels
        fx = (W / 2.0) / math.tan(fov_h / 2.0)
        fy = fx          # square pixels
        cx = W / 2.0
        cy = H / 2.0

        msg = CameraInfo()
        msg.header.frame_id = cam['frame_id']
        msg.width  = W
        msg.height = H

        # Distortion model — no distortion in simulation
        msg.distortion_model = 'plumb_bob'
        msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]

        # Intrinsic matrix K (3x3, row-major)
        msg.k = [
            fx,  0.0, cx,
            0.0, fy,  cy,
            0.0, 0.0, 1.0
        ]

        # Rectification matrix R = identity (monocular)
        msg.r = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        ]

        # Projection matrix P = [K | 0] (3x4, row-major)
        msg.p = [
            fx,  0.0, cx,  0.0,
            0.0, fy,  cy,  0.0,
            0.0, 0.0, 1.0, 0.0
        ]

        return msg

    def _publish(self):
        now = self.get_clock().now().to_msg()
        for pub, msg in zip(self._publishers, self._msgs):
            msg.header.stamp = now
            pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = CameraInfoPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
