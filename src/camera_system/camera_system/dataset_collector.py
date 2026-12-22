"""
dataset_collector.py

Automatically collects a labeled robot detection dataset by:
  1. Teleporting the robot to 500 random positions in the room
  2. Capturing synchronized frames from all 3 external cameras
  3. Computing ground-truth bounding boxes from projection matrices + GT pose
  4. Saving images + COCO-format JSON annotations

Ground truth is ONLY used here to label training data.
The CNN trained on this data will later produce detections
without any ground-truth knowledge.

Output structure:
    ros2_ws/data/robot_detection/
    ├── images/
    │   ├── cam1/  00001.jpg ... 00500.jpg
    │   ├── cam2/
    │   └── cam3/
    └── annotations/
        ├── cam1.json   (COCO format)
        ├── cam2.json
        └── cam3.json

Usage:
    ros2 run camera_system dataset_collector
"""

import os
import json
import math
import time
import random
import subprocess
import threading

import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory
import tf2_ros

from camera_system.projection_matrix_builder import project_point


# ── Robot geometry (from ackermann_robot.urdf.xacro) ──────────────────────
ROBOT_HALF_L = 0.20    # half chassis_length  (0.4 m)
ROBOT_HALF_W = 0.125   # half chassis_width   (0.25 m)
ROBOT_HALF_H = 0.05    # half chassis_height  (0.1 m)

# 8 corners of the robot's 3D bounding box, relative to base_link
ROBOT_CORNERS = np.array([
    [sl * ROBOT_HALF_L, sw * ROBOT_HALF_W, sh * ROBOT_HALF_H]
    for sl in (1, -1)
    for sw in (1, -1)
    for sh in (1, -1)
], dtype=np.float64)

# ── Simulation parameters ──────────────────────────────────────────────────
WORLD_NAME  = 'empty_room'
ROBOT_MODEL = 'ackermann_robot'
SPAWN_Z     = 0.1          # model root z to keep wheels on ground

# ── Collection parameters ──────────────────────────────────────────────────
N_POSITIONS  = 500
ROOM_LIMIT   = 3.2         # max |x|, |y| — 0.8 m margin from walls
SETTLE_TIME  = 0.5         # seconds to wait for sim to settle after teleport
FRAME_TIMEOUT = 2.0        # seconds to wait for fresh frames

# Static obstacles (x, y) with clearance radius
OBSTACLES = [
    (2.0,   1.5,  0.65),
    (-2.0,  2.0,  0.65),
    (0.5,  -2.5,  0.65),
]

# ── Output paths ───────────────────────────────────────────────────────────
WS_ROOT    = os.path.expanduser('~/ros2_ws')
DATA_DIR   = os.path.join(WS_ROOT, 'data', 'robot_detection')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
ANN_DIR    = os.path.join(DATA_DIR, 'annotations')


# ── Helpers ────────────────────────────────────────────────────────────────

def _make_dirs():
    for cam in ['cam1', 'cam2', 'cam3']:
        os.makedirs(os.path.join(IMAGES_DIR, cam), exist_ok=True)
    os.makedirs(ANN_DIR, exist_ok=True)
    print(f'\nDataset directory: {DATA_DIR}\n')


def _random_positions(n: int) -> list:
    """Generate n random (x, y, yaw) positions, avoiding walls and obstacles."""
    positions = []
    rng = random.Random(42)   # fixed seed for reproducibility
    while len(positions) < n:
        x   = rng.uniform(-ROOM_LIMIT, ROOM_LIMIT)
        y   = rng.uniform(-ROOM_LIMIT, ROOM_LIMIT)
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        clear = all(math.hypot(x - ox, y - oy) > r
                    for ox, oy, r in OBSTACLES)
        if clear:
            positions.append((x, y, yaw))
    return positions


def _teleport(x: float, y: float, yaw: float):
    """Move the robot to (x, y, yaw) instantly via gz service."""
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    req = (
        f'name: "{ROBOT_MODEL}" '
        f'position {{x: {x:.4f} y: {y:.4f} z: {SPAWN_Z}}} '
        f'orientation {{x: 0.0 y: 0.0 z: {qz:.6f} w: {qw:.6f}}}'
    )
    subprocess.run(
        ['gz', 'service',
         '-s', f'/world/{WORLD_NAME}/set_pose',
         '--reqtype', 'gz.msgs.Pose',
         '--reptype', 'gz.msgs.Boolean',
         '--timeout', '500',
         '--req', req],
        capture_output=True,
    )


def _compute_bbox(P: np.ndarray, robot_pos: np.ndarray, robot_yaw: float,
                  img_w: int, img_h: int):
    """
    Project 8 robot corners through P, return tight (x, y, w, h) bounding box.
    Returns None if the robot is not visible in this camera.
    """
    cy, sy = math.cos(robot_yaw), math.sin(robot_yaw)
    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [ 0,   0, 1]], dtype=np.float64)

    us, vs = [], []
    for corner in ROBOT_CORNERS:
        world_pt = robot_pos + Rz @ corner
        u, v, depth = project_point(P, world_pt)
        if math.isnan(u) or depth <= 0:
            continue
        # Clamp to image bounds
        u = max(0.0, min(float(img_w - 1), u))
        v = max(0.0, min(float(img_h - 1), v))
        us.append(u)
        vs.append(v)

    if len(us) < 2:
        return None

    x1, y1 = min(us), min(vs)
    x2, y2 = max(us), max(vs)
    bw, bh = x2 - x1, y2 - y1
    if bw < 3 or bh < 3:
        return None
    return (x1, y1, bw, bh)


# ── ROS2 Node ──────────────────────────────────────────────────────────────

class DatasetCollector(Node):

    def __init__(self):
        super().__init__('dataset_collector')

        self._bridge = CvBridge()
        self._frames = {'cam1': None, 'cam2': None, 'cam3': None}
        self._lock   = threading.Lock()
        self._P      = {}
        self._cam_cfg = {}

        self._load_projection_matrices()

        self._tf_buffer   = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        for name in ['cam1', 'cam2', 'cam3']:
            self.create_subscription(
                Image, f'/{name}/image_raw',
                lambda msg, n=name: self._image_cb(msg, n),
                qos,
            )

        self.get_logger().info('Dataset collector initialised.')

    def _load_projection_matrices(self):
        pkg     = get_package_share_directory('camera_system')
        P_file  = os.path.join(pkg, 'config', 'projection_matrices.yaml')
        Cp_file = os.path.join(pkg, 'config', 'camera_params.yaml')
        with open(P_file,  'r') as f:
            p_data = yaml.safe_load(f)
        with open(Cp_file, 'r') as f:
            c_data = yaml.safe_load(f)
        for cam_name, d in p_data.items():
            self._P[cam_name]        = np.array(d['P'], dtype=np.float64).reshape(3, 4)
            self._cam_cfg[cam_name]  = c_data['cameras'][cam_name]

    def _image_cb(self, msg: Image, cam_name: str):
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            with self._lock:
                self._frames[cam_name] = frame
        except Exception as e:
            self.get_logger().warn(f'{cam_name} decode error: {e}')

    def _clear_frames(self):
        with self._lock:
            for k in self._frames:
                self._frames[k] = None

    def _wait_for_frames(self) -> dict | None:
        """Block until fresh frames arrive from all cameras (or timeout)."""
        deadline = time.time() + FRAME_TIMEOUT
        while time.time() < deadline:
            with self._lock:
                if all(self._frames[c] is not None for c in ['cam1', 'cam2', 'cam3']):
                    return {k: v.copy() for k, v in self._frames.items()}
            time.sleep(0.03)
        return None

    def _get_robot_pose(self):
        """Return (position, yaw) from TF, trying world then odom frame."""
        for parent in ('world', 'odom'):
            try:
                tf = self._tf_buffer.lookup_transform(
                    parent, 'base_link',
                    rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=0.15),
                )
                t = tf.transform.translation
                q = tf.transform.rotation
                yaw = math.atan2(
                    2.0 * (q.w * q.z + q.x * q.y),
                    1.0 - 2.0 * (q.y * q.y + q.z * q.z),
                )
                return np.array([t.x, t.y, t.z]), yaw
            except Exception:
                continue
        return None, None

    # ------------------------------------------------------------------
    def collect(self):
        """
        Main collection loop.  Runs in a background thread while rclpy.spin()
        processes callbacks in the main thread.
        """
        _make_dirs()
        positions = _random_positions(N_POSITIONS)

        # Initialise COCO structures
        coco = {}
        for cam in ['cam1', 'cam2', 'cam3']:
            coco[cam] = {
                'info': {
                    'description': 'Robot Detection Dataset — Gazebo Harmonic sim',
                    'version': '1.0',
                },
                'categories': [
                    {'id': 1, 'name': 'robot', 'supercategory': 'vehicle'},
                ],
                'images':      [],
                'annotations': [],
            }
        ann_id      = 1
        saved_count = 0
        skipped     = 0

        self.get_logger().info(
            f'Collecting {N_POSITIONS} positions → {DATA_DIR}'
        )
        time.sleep(1.5)   # let TF buffer fill

        for idx, (x, y, yaw) in enumerate(positions):

            # 1. Clear stale frames, teleport, wait for sim to settle
            self._clear_frames()
            _teleport(x, y, yaw)
            time.sleep(SETTLE_TIME)

            # 2. Wait for fresh frames from all cameras
            frames = self._wait_for_frames()
            if frames is None:
                self.get_logger().warn(
                    f'[{idx+1}/{N_POSITIONS}] Frame timeout — skipping'
                )
                skipped += 1
                continue

            # 3. Ground-truth pose = the teleport coordinates we just set.
            #    base_link sits wheel_radius (0.05m) above base_footprint,
            #    which is spawned at z=SPAWN_Z, so base_link z = 0.15m.
            BASE_LINK_Z = SPAWN_Z + 0.05   # 0.15 m
            pos       = np.array([x, y, BASE_LINK_Z])
            robot_yaw = yaw

            # 4. Save image + annotation per camera
            sample_id    = idx + 1
            saved_this   = 0

            for cam in ['cam1', 'cam2', 'cam3']:
                frame = frames[cam]
                cfg   = self._cam_cfg[cam]
                W, H  = cfg['width'], cfg['height']

                bbox = _compute_bbox(self._P[cam], pos, robot_yaw, W, H)
                if bbox is None:
                    continue   # robot not visible in this camera

                fname = f'{sample_id:05d}.jpg'
                fpath = os.path.join(IMAGES_DIR, cam, fname)
                cv2.imwrite(fpath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

                img_id = len(coco[cam]['images']) + 1
                coco[cam]['images'].append({
                    'id':        img_id,
                    'file_name': f'{cam}/{fname}',
                    'width':     W,
                    'height':    H,
                })
                bx, by, bw, bh = bbox
                coco[cam]['annotations'].append({
                    'id':          ann_id,
                    'image_id':    img_id,
                    'category_id': 1,
                    'bbox':        [round(bx, 1), round(by, 1),
                                    round(bw, 1), round(bh, 1)],
                    'area':        round(bw * bh, 1),
                    'iscrowd':     0,
                })
                ann_id     += 1
                saved_this += 1

            saved_count += 1

            if (idx + 1) % 50 == 0 or (idx + 1) == N_POSITIONS:
                self.get_logger().info(
                    f'[{idx+1}/{N_POSITIONS}]  saved={saved_count}  skipped={skipped}'
                )

        # 5. Write COCO JSON files
        self.get_logger().info('Writing annotation files...')
        for cam in ['cam1', 'cam2', 'cam3']:
            out = os.path.join(ANN_DIR, f'{cam}.json')
            with open(out, 'w') as f:
                json.dump(coco[cam], f, indent=2)
            n = len(coco[cam]['images'])
            self.get_logger().info(f'  {cam}: {n} annotated images → {out}')

        self.get_logger().info(
            f'\nDone. {saved_count} positions collected, {skipped} skipped.\n'
            f'Dataset at: {DATA_DIR}'
        )


# ── Entry point ────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = DatasetCollector()

    # Collection runs in background; ROS callbacks run in main thread
    t = threading.Thread(target=node.collect, daemon=True)
    t.start()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
