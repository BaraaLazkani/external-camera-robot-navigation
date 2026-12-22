"""
video_recorder_node.py

Records annotated video from all three cameras during a live navigation run.
Each video frame shows:
  - Green circle/crosshair : CNN centroid (u,v) from Learnable Triangulation backbone
                             published by triangulation_node on /robot/detection_uvs
  - Red filled circle      : EKF fused world position projected back onto the camera
  - Header bar             : camera name, planner+controller label, mean CTE, EKF XY

Subscriptions
-------------
  /cam1/image_raw, /cam2/image_raw, /cam3/image_raw  sensor_msgs/Image
  /robot/detection_uvs     std_msgs/Float32MultiArray  [u1,v1, u2,v2, u3,v3] px
  /robot/pose_fused        geometry_msgs/PoseWithCovarianceStamped
  /plan                    nav_msgs/Path
  /goal_reached            std_msgs/Bool

Parameters
----------
  label : str  annotation label shown in the header (default 'RRT* + Stanley')

Output
------
  ~/ros2_ws/docs/videos/<YYYYMMDD_HHMMSS>_cam{1,2,3}.mp4

Usage
-----
  ros2 run pipeline video_recorder_node
  ros2 run pipeline video_recorder_node --ros-args -p label:='RRT* + Stanley'
"""

import math
import os
from datetime import datetime
from typing import Optional, List

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseWithCovarianceStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32MultiArray

# ── Constants ─────────────────────────────────────────────────────────────────

_WS     = os.path.expanduser('~/ros2_ws')
P_YAML  = os.path.join(_WS, 'install', 'camera_system', 'share',
                       'camera_system', 'config', 'projection_matrices.yaml')
VID_DIR = os.path.join(_WS, 'docs', 'videos')

CAM_W, CAM_H = 640, 480
FPS          = 30.0

# Annotation colours (BGR)
_GREEN  = (0, 220, 0)
_RED    = (0, 50, 255)
_WHITE  = (255, 255, 255)
_YELLOW = (0, 200, 255)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_Ps(yaml_path: str) -> List[np.ndarray]:
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)
    return [
        np.array(raw[f'cam{i}']['P'], dtype=np.float64).reshape(3, 4)
        for i in range(1, 4)
    ]


def _project(xyz: tuple, P: np.ndarray) -> Optional[tuple]:
    """Project 3-D world point through P.  Returns (u, v) or None if outside frame."""
    pt = P @ np.array([xyz[0], xyz[1], xyz[2], 1.0])
    if abs(pt[2]) < 1e-6 or pt[2] < 0:
        return None
    u, v = pt[0] / pt[2], pt[1] / pt[2]
    if 0 <= u < CAM_W and 0 <= v < CAM_H:
        return int(round(u)), int(round(v))
    return None


def _cte_instant(path_xy: list, rx: float, ry: float) -> float:
    """Minimum perpendicular distance from (rx, ry) to the nearest path segment [m]."""
    min_d = float('inf')
    for i in range(len(path_xy) - 1):
        ax, ay = path_xy[i]
        bx, by = path_xy[i + 1]
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        if seg2 < 1e-9:
            d = math.hypot(rx - ax, ry - ay)
        else:
            t = max(0.0, min(1.0, ((rx - ax) * dx + (ry - ay) * dy) / seg2))
            d = math.hypot(rx - (ax + t * dx), ry - (ay + t * dy))
        if d < min_d:
            min_d = d
    return min_d


def _draw_crosshair(img, cx, cy, r, color, thickness=1):
    cv2.line(img, (cx - r, cy), (cx + r, cy), color, thickness, cv2.LINE_AA)
    cv2.line(img, (cx, cy - r), (cx, cy + r), color, thickness, cv2.LINE_AA)


def _annotate(frame_bgr: np.ndarray, cam_idx: int,
              uvs: Optional[list], ekf_px: Optional[tuple],
              cte_mean_cm: Optional[float], inst_cte_cm: Optional[float],
              ekf_xyz: Optional[tuple], label: str) -> None:
    """Annotate a BGR frame in-place."""
    h, w = frame_bgr.shape[:2]

    # ── CNN centroid (green circle + crosshair) ───────────────────────
    if uvs is not None:
        u = int(round(uvs[cam_idx][0]))
        v = int(round(uvs[cam_idx][1]))
        if 0 <= u < w and 0 <= v < h:
            cv2.circle(frame_bgr, (u, v), 9, _GREEN, 2, cv2.LINE_AA)
            _draw_crosshair(frame_bgr, u, v, 15, _GREEN)

    # ── EKF projected position (red filled circle + white crosshair) ──
    if ekf_px is not None:
        eu, ev = ekf_px
        cv2.circle(frame_bgr, (eu, ev), 7, _RED, -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (eu, ev), 7, _WHITE, 1, cv2.LINE_AA)
        _draw_crosshair(frame_bgr, eu, ev, 14, _WHITE)

    # ── Semi-transparent header bar ───────────────────────────────────
    bar_h = 46
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.58, frame_bgr, 0.42, 0, frame_bgr)

    cam_str  = f'cam{cam_idx + 1}'
    cte_mean = f'{cte_mean_cm:.1f} cm' if cte_mean_cm is not None else '--'
    cte_inst = f'{inst_cte_cm:.1f} cm' if inst_cte_cm is not None else '--'
    ekf_str  = (f'EKF ({ekf_xyz[0]:.2f}, {ekf_xyz[1]:.2f}) m'
                if ekf_xyz is not None else 'EKF --')
    line1 = f'{cam_str}  |  {label}'
    line2 = f'CTE mean: {cte_mean}  inst: {cte_inst}  |  {ekf_str}'
    cv2.putText(frame_bgr, line1, (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, _YELLOW, 1, cv2.LINE_AA)
    cv2.putText(frame_bgr, line2, (6, 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, _WHITE, 1, cv2.LINE_AA)

    # ── Legend (bottom-right) ─────────────────────────────────────────
    lx, ly = w - 175, h - 8
    cv2.circle(frame_bgr, (lx, ly - 15), 6, _GREEN, 2, cv2.LINE_AA)
    cv2.putText(frame_bgr, 'CNN centroid', (lx + 10, ly - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, _GREEN, 1, cv2.LINE_AA)
    cv2.circle(frame_bgr, (lx, ly), 5, _RED, -1, cv2.LINE_AA)
    cv2.putText(frame_bgr, 'EKF projected', (lx + 10, ly + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, _RED, 1, cv2.LINE_AA)


# ── Node ──────────────────────────────────────────────────────────────────────

class VideoRecorderNode(Node):

    def __init__(self):
        super().__init__('video_recorder_node')

        self.declare_parameter('label', 'RRT* + Stanley')
        self._label = str(self.get_parameter('label').value)

        # ── Projection matrices ───────────────────────────────────────
        try:
            self._Ps = _load_Ps(P_YAML)
        except FileNotFoundError:
            self.get_logger().error(f'Projection matrices not found: {P_YAML}')
            raise

        # ── Output video writers ──────────────────────────────────────
        os.makedirs(VID_DIR, exist_ok=True)
        ts     = datetime.now().strftime('%Y%m%d_%H%M%S')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._filenames = [
            os.path.join(VID_DIR, f'{ts}_cam{i + 1}.mp4') for i in range(3)
        ]
        self._writers = [
            cv2.VideoWriter(fn, fourcc, FPS, (CAM_W, CAM_H))
            for fn in self._filenames
        ]
        if not all(w.isOpened() for w in self._writers):
            self.get_logger().error('VideoWriter failed to open — check OpenCV codec support.')
        self.get_logger().info(f'Recording → {VID_DIR}/{ts}_cam*.mp4')

        # ── Shared state ──────────────────────────────────────────────
        self._uvs:      Optional[list]  = None   # [[u1,v1],[u2,v2],[u3,v3]] px
        self._pose_xyz: Optional[tuple] = None   # (x, y, z) world m
        self._path_xy:  Optional[list]  = None   # [(x,y) ...] world m
        self._cte_sum   = 0.0
        self._cte_cnt   = 0
        self._done      = False

        self._bridge = CvBridge()

        # ── QoS ───────────────────────────────────────────────────────
        be_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1,
        )
        rel_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=10,
        )

        # ── Asynchronous subscriptions ────────────────────────────────
        self.create_subscription(
            Float32MultiArray, '/robot/detection_uvs', self._uvs_cb, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, '/robot/pose_fused',
            self._pose_cb, rel_qos)
        self.create_subscription(
            Path, '/plan', self._plan_cb, rel_qos)
        self.create_subscription(
            Bool, '/goal_reached', self._goal_cb, rel_qos)

        # ── Synchronised camera subscriptions ────────────────────────
        subs = [
            Subscriber(self, Image, f'/cam{i}/image_raw', qos_profile=be_qos)
            for i in range(1, 4)
        ]
        self._sync = ApproximateTimeSynchronizer(subs, queue_size=6, slop=0.07)
        self._sync.registerCallback(self._images_cb)

        self.get_logger().info('Video recorder ready — waiting for camera frames...')

    # ── Asynchronous callbacks ────────────────────────────────────────

    def _uvs_cb(self, msg: Float32MultiArray) -> None:
        d = list(msg.data)
        if len(d) >= 6:
            self._uvs = [[d[0], d[1]], [d[2], d[3]], [d[4], d[5]]]

    def _pose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        self._pose_xyz = (p.x, p.y, p.z)

    def _plan_cb(self, msg: Path) -> None:
        self._path_xy = [
            (ps.pose.position.x, ps.pose.position.y)
            for ps in msg.poses
        ]

    def _goal_cb(self, msg: Bool) -> None:
        if msg.data and not self._done:
            self._done = True
            self._release()
            self.get_logger().info('Goal reached — recording stopped.')

    # ── Synchronised image callback ───────────────────────────────────

    def _images_cb(self, img1: Image, img2: Image, img3: Image) -> None:
        if self._done:
            return

        try:
            frames_bgr = [
                cv2.cvtColor(
                    self._bridge.imgmsg_to_cv2(m, desired_encoding='rgb8'),
                    cv2.COLOR_RGB2BGR,
                )
                for m in (img1, img2, img3)
            ]
        except Exception as exc:
            self.get_logger().warn(f'Image decode error: {exc}', throttle_duration_sec=2.0)
            return

        # Instantaneous CTE
        inst_cte_cm = None
        cte_mean_cm = None
        if self._path_xy and self._pose_xyz and len(self._path_xy) >= 2:
            rx, ry  = self._pose_xyz[0], self._pose_xyz[1]
            inst_m  = _cte_instant(self._path_xy, rx, ry)
            inst_cte_cm = inst_m * 100.0
            self._cte_sum += inst_m
            self._cte_cnt += 1
            cte_mean_cm = (self._cte_sum / self._cte_cnt) * 100.0

        for i, frame in enumerate(frames_bgr):
            ekf_px = _project(self._pose_xyz, self._Ps[i]) if self._pose_xyz else None
            _annotate(
                frame, i,
                self._uvs, ekf_px,
                cte_mean_cm, inst_cte_cm,
                self._pose_xyz, self._label,
            )
            self._writers[i].write(frame)

    # ── Cleanup ───────────────────────────────────────────────────────

    def _release(self) -> None:
        for w in self._writers:
            if w.isOpened():
                w.release()
        self.get_logger().info('Videos saved:')
        for fn in self._filenames:
            self.get_logger().info(f'  {fn}')

    def destroy_node(self) -> None:
        if not self._done:
            self._done = True
            self._release()
        super().destroy_node()


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = VideoRecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
