"""
triangulation_dataset_collector.py

Collects a triangulation evaluation dataset by teleporting the robot to
N_POSITIONS random positions, capturing synchronized frames from all 3
cameras, and saving the images with their ground-truth (X, Y, Z) to disk.

CNN detection is intentionally NOT run here — it requires PyTorch (venv).
After collection, run:
    source ~/ros2_ws/venv/bin/activate
    python -m localization.scripts.run_detection

to produce data/triangulation/samples.json with predicted (u, v) per camera.

Output structure:
    ros2_ws/data/triangulation/
    ├── images/
    │   ├── cam1/  00001.jpg ... 05000.jpg
    │   ├── cam2/
    │   └── cam3/
    └── gt_poses.json     { position_id: {x, y, z} }

Usage:
    ros2 run camera_system triangulation_dataset_collector
    ros2 run camera_system triangulation_dataset_collector --n 20   (smoke test)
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

# ── Simulation parameters ──────────────────────────────────────────────────
WORLD_NAME  = 'empty_room'
ROBOT_MODEL = 'ackermann_robot'
SPAWN_Z     = 0.1
BASE_LINK_Z = SPAWN_Z + 0.05    # 0.15 m — base_link height above ground

# ── Collection parameters ──────────────────────────────────────────────────
N_POSITIONS_DEFAULT = 5000
ROOM_LIMIT          = 3.2
SETTLE_TIME         = 0.5
FRAME_TIMEOUT       = 2.0
SEED                = 99         # different seed from CNN dataset (42)

OBSTACLES = [
    (2.0,   1.5,  0.65),
    (-2.0,  2.0,  0.65),
    (0.5,  -2.5,  0.65),
]

# ── Output paths ───────────────────────────────────────────────────────────
WS_ROOT    = os.path.expanduser('~/ros2_ws')
DATA_DIR   = os.path.join(WS_ROOT, 'data', 'triangulation')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')


# ── Robot geometry (same as dataset_collector.py) ─────────────────────────
ROBOT_HALF_L = 0.20
ROBOT_HALF_W = 0.125
ROBOT_HALF_H = 0.05
ROBOT_CORNERS = np.array([
    [sl * ROBOT_HALF_L, sw * ROBOT_HALF_W, sh * ROBOT_HALF_H]
    for sl in (1, -1) for sw in (1, -1) for sh in (1, -1)
], dtype=np.float64)


def _robot_visible(P: np.ndarray, pos: np.ndarray, yaw: float,
                   img_w: int, img_h: int) -> bool:
    """Return True if at least 2 robot corners project inside the image."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    visible = 0
    for corner in ROBOT_CORNERS:
        wp  = pos + Rz @ corner
        w_h = np.append(wp, 1.0)
        uvw = P @ w_h
        if uvw[2] <= 0:
            continue
        u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
        if 0 <= u < img_w and 0 <= v < img_h:
            visible += 1
    return visible >= 2


# ── Helpers ────────────────────────────────────────────────────────────────

def _make_dirs():
    for cam in ['cam1', 'cam2', 'cam3']:
        os.makedirs(os.path.join(IMAGES_DIR, cam), exist_ok=True)
    print(f'\nDataset directory: {DATA_DIR}')


def _random_positions(n: int) -> list:
    positions = []
    rng = random.Random(SEED)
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


# ── ROS2 Node ──────────────────────────────────────────────────────────────

class TriangulationDatasetCollector(Node):

    def __init__(self, n_positions: int = N_POSITIONS_DEFAULT):
        super().__init__('triangulation_dataset_collector')
        self._n   = n_positions
        self._bridge  = CvBridge()
        self._frames  = {'cam1': None, 'cam2': None, 'cam3': None}
        self._lock    = threading.Lock()
        self._cam_cfg = {}

        self._load_camera_config()
        self._P = {}

        pkg = get_package_share_directory('camera_system')
        with open(os.path.join(pkg, 'config', 'projection_matrices.yaml')) as f:
            p_data = yaml.safe_load(f)
        for cam_name, d in p_data.items():
            self._P[cam_name] = np.array(d['P'], dtype=np.float64).reshape(3, 4)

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

        self.get_logger().info(
            f'Triangulation dataset collector ready — N={self._n} positions'
        )

    def _load_camera_config(self):
        pkg = get_package_share_directory('camera_system')
        with open(os.path.join(pkg, 'config', 'camera_params.yaml')) as f:
            c_data = yaml.safe_load(f)
        self._cam_cfg = c_data['cameras']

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
        deadline = time.time() + FRAME_TIMEOUT
        while time.time() < deadline:
            with self._lock:
                if all(self._frames[c] is not None for c in ['cam1', 'cam2', 'cam3']):
                    return {k: v.copy() for k, v in self._frames.items()}
            time.sleep(0.03)
        return None

    # ------------------------------------------------------------------
    def collect(self):
        _make_dirs()
        positions = _random_positions(self._n)
        gt_poses  = {}
        saved = skipped = 0

        self.get_logger().info(f'Collecting {self._n} positions → {DATA_DIR}')
        time.sleep(1.5)

        for idx, (x, y, yaw) in enumerate(positions):
            self._clear_frames()
            _teleport(x, y, yaw)
            time.sleep(SETTLE_TIME)

            frames = self._wait_for_frames()
            if frames is None:
                self.get_logger().warn(
                    f'[{idx+1}/{self._n}] Frame timeout — skipping'
                )
                skipped += 1
                continue

            # Skip if robot isn't visible in all 3 cameras
            pos = np.array([x, y, BASE_LINK_Z])
            cfg = self._cam_cfg
            all_visible = all(
                _robot_visible(self._P[cam],
                               pos, yaw,
                               cfg[cam]['width'], cfg[cam]['height'])
                for cam in ['cam1', 'cam2', 'cam3']
            )
            if not all_visible:
                skipped += 1
                continue

            sample_id = f'{idx + 1:05d}'
            for cam in ['cam1', 'cam2', 'cam3']:
                fpath = os.path.join(IMAGES_DIR, cam, f'{sample_id}.jpg')
                cv2.imwrite(fpath, frames[cam], [cv2.IMWRITE_JPEG_QUALITY, 95])

            gt_poses[sample_id] = {'x': round(x, 6),
                                   'y': round(y, 6),
                                   'z': round(BASE_LINK_Z, 6)}
            saved += 1

            if (idx + 1) % 100 == 0 or (idx + 1) == self._n:
                self.get_logger().info(
                    f'[{idx+1}/{self._n}]  saved={saved}  skipped={skipped}'
                )

        # Write GT poses
        out_path = os.path.join(DATA_DIR, 'gt_poses.json')
        with open(out_path, 'w') as f:
            json.dump({
                'info': {
                    'n_positions': saved,
                    'base_link_z': BASE_LINK_Z,
                    'room_limit':  ROOM_LIMIT,
                    'seed':        SEED,
                },
                'poses': gt_poses,
            }, f, indent=2)

        self.get_logger().info(
            f'\nDone. {saved} positions, {skipped} skipped.\n'
            f'GT poses → {out_path}\n'
            f'Next: source ~/ros2_ws/venv/bin/activate && '
            f'python -m localization.scripts.run_detection'
        )


# ── Entry point ────────────────────────────────────────────────────────────

def main(args=None):
    import sys as _sys

    # Parse --n before rclpy sees the args (rclpy rejects unknown flags)
    n   = N_POSITIONS_DEFAULT
    raw = list(_sys.argv[1:])
    if '--n' in raw:
        idx = raw.index('--n')
        n   = int(raw[idx + 1])
        del raw[idx:idx + 2]   # strip --n <value> so rclpy doesn't choke
    _sys.argv[1:] = raw        # put cleaned args back

    rclpy.init(args=args)

    node = TriangulationDatasetCollector(n_positions=n)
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
