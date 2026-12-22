"""
triangulation_node.py

Subscribes to the three synchronized camera feeds, runs the Learnable
Triangulation ONNX backbone to get per-camera soft-argmax coordinates,
then triangulates a 3-D world position via a NumPy DLT solver and
publishes it as a PoseWithCovarianceStamped.

The ONNX model outputs uvs_norm (B, 3, 2) in [0,1].  The node rescales
to pixel coordinates (640×480), builds the DLT system, solves via SVD,
and publishes the XYZ estimate.

Topics
  Subscriptions:
    /cam1/image_raw, /cam2/image_raw, /cam3/image_raw  sensor_msgs/Image
  Publications:
    /robot/pose_estimate  geometry_msgs/PoseWithCovarianceStamped

Usage:
  ros2 run camera_system triangulation_node
"""

import os

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseWithCovarianceStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

# ── Constants ─────────────────────────────────────────────────────────────────

_WS         = os.path.expanduser('~/ros2_ws')
MODEL_PATH  = os.path.join(_WS, 'models', 'learnable_triangulation.onnx')
P_YAML      = os.path.join(_WS, 'install', 'camera_system', 'share',
                           'camera_system', 'config', 'projection_matrices.yaml')
CNN_W, CNN_H = 160, 120       # backbone input size
CAM_W, CAM_H = 640.0, 480.0  # original camera resolution

# Vision measurement uncertainty (2.05 cm RMSE from benchmark)
_SIGMA_XY  = 0.0205
_SIGMA_Z   = 0.0205
_COV_DIAG  = [_SIGMA_XY**2, _SIGMA_XY**2, _SIGMA_Z**2,
              1e4, 1e4, 1e4,  # orientation — vision gives no heading
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4,
              1e4, 1e4, 1e4]


def _load_Ps(yaml_path: str) -> np.ndarray:
    """Load projection matrices from YAML → (3, 3, 4) float32."""
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)
    return np.array(
        [np.array(raw[c]['P'], dtype=np.float64).reshape(3, 4)
         for c in ['cam1', 'cam2', 'cam3']],
        dtype=np.float32,
    )


def _dlt(uvs_px: np.ndarray, Ps: np.ndarray) -> np.ndarray:
    """
    Cross-product DLT triangulation.
    uvs_px : (3, 2)  pixel coords in original 640×480 space
    Ps     : (3, 3, 4)  projection matrices
    Returns: (3,) XYZ in metres
    """
    rows = []
    for i in range(len(Ps)):
        u, v = uvs_px[i]
        rows.append(u * Ps[i, 2] - Ps[i, 0])
        rows.append(v * Ps[i, 2] - Ps[i, 1])
    A = np.stack(rows, axis=0)              # (6, 4)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return (X[:3] / (X[3] + 1e-8)).astype(np.float32)


class TriangulationNode(Node):

    def __init__(self):
        super().__init__('triangulation_node')

        # ONNX session
        if not os.path.exists(MODEL_PATH):
            self.get_logger().error(
                f'ONNX model not found: {MODEL_PATH}\n'
                'Run: cd ~/ros2_ws && source venv/bin/activate && '
                'python -m training.deep_learning.train'
            )
            raise FileNotFoundError(MODEL_PATH)

        providers = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if 'CUDAExecutionProvider' in ort.get_available_providers()
            else ['CPUExecutionProvider']
        )
        self._sess    = ort.InferenceSession(MODEL_PATH, providers=providers)
        self._in_name = self._sess.get_inputs()[0].name
        self.get_logger().info(
            f'ONNX loaded ({providers[0]}) — input: {self._in_name}'
        )

        # Projection matrices for DLT
        self._Ps = _load_Ps(P_YAML)

        self._bridge = CvBridge()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        subs = [
            Subscriber(self, Image, f'/cam{i}/image_raw', qos_profile=qos)
            for i in range(1, 4)
        ]
        self._sync = ApproximateTimeSynchronizer(subs, queue_size=5, slop=0.05)
        self._sync.registerCallback(self._images_cb)

        self._pub = self.create_publisher(
            PoseWithCovarianceStamped, '/robot/pose_estimate', 10
        )
        self._uvs_pub = self.create_publisher(
            Float32MultiArray, '/robot/detection_uvs', 10
        )
        self.get_logger().info('Triangulation node ready.')

    # ──────────────────────────────────────────────────────────────────────────

    def _preprocess(self, msg: Image) -> np.ndarray:
        """Decode ROS image → float32 (3, CNN_H, CNN_W) in [0, 1]."""
        frame   = self._bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        resized = cv2.resize(frame, (CNN_W, CNN_H), interpolation=cv2.INTER_LINEAR)
        return (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)  # CHW

    def _images_cb(self, msg1: Image, msg2: Image, msg3: Image):
        try:
            imgs = np.stack(
                [self._preprocess(m) for m in (msg1, msg2, msg3)],
                axis=0,
            )[np.newaxis]                     # (1, 3, 3, CNN_H, CNN_W)

            (uvs_norm,) = self._sess.run(None, {self._in_name: imgs})
            uvs_norm    = uvs_norm[0]         # (3, 2) in [0, 1]
            uvs_px      = uvs_norm * np.array([[CAM_W, CAM_H]], dtype=np.float32)

            # Publish per-camera UV pixel coordinates for video annotation
            uv_msg = Float32MultiArray()
            uv_msg.data = uvs_px.flatten().tolist()   # [u1,v1, u2,v2, u3,v3]
            self._uvs_pub.publish(uv_msg)

            xyz = _dlt(uvs_px, self._Ps)      # (3,) metres

        except Exception as e:
            self.get_logger().warn(f'Triangulation failed: {e}')
            return

        msg = PoseWithCovarianceStamped()
        msg.header.stamp    = msg1.header.stamp
        msg.header.frame_id = 'world'
        msg.pose.pose.position.x    = float(xyz[0])
        msg.pose.pose.position.y    = float(xyz[1])
        msg.pose.pose.position.z    = float(xyz[2])
        msg.pose.pose.orientation.w = 1.0
        msg.pose.covariance = _COV_DIAG
        self._pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TriangulationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
