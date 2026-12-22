"""
robot_detector.py

ROS2 node that runs the trained robot detection CNN on all 3 camera feeds
and publishes the detected robot centroid in pixel coordinates.

Subscriptions:
    /cam1/image_raw, /cam2/image_raw, /cam3/image_raw  (sensor_msgs/Image)

Publications (one per camera):
    /cam1/robot_detection  (geometry_msgs/PointStamped)
    /cam2/robot_detection
    /cam3/robot_detection

    Message:
        x = pixel column of robot centre (in original 640×480 image)
        y = pixel row    of robot centre (in original 640×480 image)
        z = detection confidence (IoU proxy — always 1.0 for now)

    The (x, y) pixel coordinates are what Step 6 triangulation needs.

Usage:
    ros2 run camera_system robot_detector
"""

import os
import time

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge

# Model input size — must match config.yaml model.input_width/height
CNN_W = 320
CNN_H = 240

# Original camera resolution
CAM_W = 640
CAM_H = 480

MODEL_PATH = os.path.expanduser('~/ros2_ws/models/robot_detector.onnx')


class RobotDetector(Node):

    def __init__(self):
        super().__init__('robot_detector')

        if not os.path.exists(MODEL_PATH):
            self.get_logger().error(
                f'Model not found: {MODEL_PATH}\n'
                'Run: cd ~/ros2_ws/training/robot_detection && python3 train.py'
            )
            raise FileNotFoundError(MODEL_PATH)

        # ONNX Runtime session — prefer CUDA, fall back to CPU
        providers = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if 'CUDAExecutionProvider' in ort.get_available_providers()
            else ['CPUExecutionProvider']
        )
        self._session = ort.InferenceSession(MODEL_PATH, providers=providers)
        self._in_name = self._session.get_inputs()[0].name
        self.get_logger().info(
            f'ONNX loaded ({providers[0]}) — input: {self._in_name}'
        )

        self._bridge = CvBridge()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._pubs = {}
        for name in ['cam1', 'cam2', 'cam3']:
            self.create_subscription(
                Image, f'/{name}/image_raw',
                lambda msg, n=name: self._image_cb(msg, n),
                qos,
            )
            self._pubs[name] = self.create_publisher(
                PointStamped, f'/{name}/robot_detection', 10
            )

        self._fps_t = {}   # for FPS logging
        self.get_logger().info('Robot detector ready.')

    # ------------------------------------------------------------------
    def _image_cb(self, msg: Image, cam_name: str):
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        except Exception as e:
            self.get_logger().warn(f'{cam_name} decode error: {e}')
            return

        # Preprocess: resize → float32 → NCHW → normalise
        resized = cv2.resize(frame, (CNN_W, CNN_H), interpolation=cv2.INTER_LINEAR)
        inp = resized.astype(np.float32) / 255.0          # HWC float [0,1]
        inp = np.transpose(inp, (2, 0, 1))[np.newaxis]    # 1×3×H×W

        # Inference
        (bbox,) = self._session.run(None, {self._in_name: inp})
        cx_n, cy_n, w_n, h_n = bbox[0]   # normalized [0,1]

        # Scale back to original image coordinates (640×480)
        cx_px = cx_n * CAM_W
        cy_px = cy_n * CAM_H

        # Publish centroid
        pt = PointStamped()
        pt.header.stamp    = msg.header.stamp
        pt.header.frame_id = cam_name
        pt.point.x = float(cx_px)
        pt.point.y = float(cy_px)
        pt.point.z = 1.0   # confidence placeholder
        self._pubs[cam_name].publish(pt)

        # FPS logging (every 30 frames)
        now = time.time()
        if cam_name not in self._fps_t:
            self._fps_t[cam_name] = (now, 0)
        t0, count = self._fps_t[cam_name]
        count += 1
        if count >= 30:
            fps = count / (now - t0 + 1e-6)
            self.get_logger().info(f'{cam_name} detection: {fps:.1f} Hz  '
                                   f'centroid=({cx_px:.0f},{cy_px:.0f})')
            self._fps_t[cam_name] = (now, 0)
        else:
            self._fps_t[cam_name] = (t0, count)


def main(args=None):
    rclpy.init(args=args)
    node = RobotDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
