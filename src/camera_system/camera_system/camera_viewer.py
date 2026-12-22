"""
camera_viewer.py

Live viewer for all 3 external cameras in a single OpenCV window.
Displays the 3 feeds side-by-side with labels, FPS counters, and
(when projection matrices are loaded) the reprojected robot ground-truth
position drawn as a crosshair — the Step 3 live validation test.

In future steps, add overlays (CNN centroids, bounding boxes, etc.)
in draw_overlays().

Usage:
    ros2 run camera_system camera_viewer

Controls:
    q — quit
    p — toggle projection reprojection overlay (requires projection_matrices.yaml)

Window layout:
    [ CAM1 (red) | CAM2 (green) | CAM3 (blue) ]
"""

import os
import time
import math

import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import TransformStamped
import tf2_ros
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory

from camera_system.projection_matrix_builder import project_point


# Colours per camera (BGR for OpenCV) — match Gazebo sphere colours
CAM_COLOURS = {
    'cam1': (0,   0,   255),
    'cam2': (0,   200, 0  ),
    'cam3': (255, 80,  0  ),
}

DISPLAY_W = 480
DISPLAY_H = 360


class CameraViewer(Node):

    def __init__(self):
        super().__init__('camera_viewer')

        self._bridge  = CvBridge()
        self._frames  = {'cam1': None, 'cam2': None, 'cam3': None}
        self._last_t  = {'cam1': 0.0,  'cam2': 0.0,  'cam3': 0.0}
        self._fps     = {'cam1': 0.0,  'cam2': 0.0,  'cam3': 0.0}

        # Projection matrices (loaded if available)
        self._P = {}
        self._cam_cfg = {}
        self._show_projection = False
        self._robot_pos_world = None   # (x, y, z) from /tf

        self._load_projection_matrices()

        # TF buffer for robot ground-truth pose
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
                qos
            )

        self.create_timer(1.0 / 30.0, self._render)
        self.get_logger().info(
            "Camera viewer started. Press 'q' to quit, 'p' to toggle projection overlay."
        )

    # ------------------------------------------------------------------
    def _load_projection_matrices(self):
        try:
            pkg = get_package_share_directory('camera_system')
            P_file  = os.path.join(pkg, 'config', 'projection_matrices.yaml')
            Cp_file = os.path.join(pkg, 'config', 'camera_params.yaml')

            if not os.path.exists(P_file):
                self.get_logger().info(
                    "projection_matrices.yaml not found yet — "
                    "run 'ros2 run camera_system build_projection_matrices' first."
                )
                return

            with open(P_file,  'r') as f:
                p_data = yaml.safe_load(f)
            with open(Cp_file, 'r') as f:
                c_data = yaml.safe_load(f)

            for cam_name, d in p_data.items():
                self._P[cam_name] = np.array(d['P'], dtype=np.float64).reshape(3, 4)
                self._cam_cfg[cam_name] = c_data['cameras'][cam_name]

            self._show_projection = True
            self.get_logger().info(
                f"Loaded projection matrices for: {list(self._P.keys())}. "
                "Reprojection overlay enabled."
            )
        except Exception as e:
            self.get_logger().warn(f"Could not load projection matrices: {e}")

    # ------------------------------------------------------------------
    def _get_robot_position(self):
        """Read robot world position from /tf (world → base_link)."""
        try:
            tf: TransformStamped = self._tf_buffer.lookup_transform(
                'world', 'base_link',
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05)
            )
            t = tf.transform.translation
            return np.array([t.x, t.y, t.z])
        except Exception:
            # Fall back to odom frame if world frame not available
            try:
                tf: TransformStamped = self._tf_buffer.lookup_transform(
                    'odom', 'base_link',
                    rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=0.05)
                )
                t = tf.transform.translation
                return np.array([t.x, t.y, t.z])
            except Exception:
                return None

    # ------------------------------------------------------------------
    def _image_cb(self, msg: Image, cam_name: str):
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            now = time.time()
            dt  = now - self._last_t[cam_name]
            if dt > 0:
                self._fps[cam_name] = 0.9 * self._fps[cam_name] + 0.1 / dt
            self._last_t[cam_name] = now
            self._frames[cam_name] = frame
        except Exception as e:
            self.get_logger().warn(f'{cam_name} decode error: {e}')

    # ------------------------------------------------------------------
    def draw_overlays(self, frame: np.ndarray, cam_name: str,
                      robot_pos: np.ndarray | None) -> np.ndarray:
        """
        Draw overlays on a camera frame.
        - Reprojected robot ground-truth position (cyan crosshair + circle)

        Future steps will add:
        - CNN-detected robot centroid (Phase 2)
        - Triangulated 3D position reprojection (Phase 3)
        - Path waypoints (Phase 7)
        """
        if not self._show_projection:
            return frame
        if robot_pos is None or cam_name not in self._P:
            return frame

        P = self._P[cam_name]
        cfg = self._cam_cfg[cam_name]
        W, H = cfg['width'], cfg['height']

        u, v, depth = project_point(P, robot_pos)

        if math.isnan(u) or depth <= 0:
            return frame

        # Scale from original image res to display res
        scale_x = DISPLAY_W / W
        scale_y = DISPLAY_H / H
        px = int(u * scale_x)
        py = int(v * scale_y)

        # Draw only if within display frame
        if 0 <= px < DISPLAY_W and 0 <= py < DISPLAY_H:
            # Outer circle
            cv2.circle(frame, (px, py), 14, (0, 0, 0),    3, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 14, (0, 255, 255), 2, cv2.LINE_AA)
            # Crosshair
            cv2.line(frame, (px - 18, py), (px + 18, py), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.line(frame, (px, py - 18), (px, py + 18), (0, 255, 255), 1, cv2.LINE_AA)
            # Depth label
            label = f'{depth:.2f}m'
            cv2.putText(frame, label, (px + 16, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0),      2, cv2.LINE_AA)
            cv2.putText(frame, label, (px + 16, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255),  1, cv2.LINE_AA)
        else:
            # Robot outside FOV — show arrow toward it at frame edge
            cx, cy_c = DISPLAY_W // 2, DISPLAY_H // 2
            dx, dy = px - cx, py - cy_c
            angle  = math.atan2(dy, dx)
            ax = int(cx + 200 * math.cos(angle))
            ay = int(cy_c + 200 * math.sin(angle))
            ax = max(10, min(DISPLAY_W - 10, ax))
            ay = max(10, min(DISPLAY_H - 10, ay))
            cv2.arrowedLine(frame, (cx, cy_c), (ax, ay),
                            (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.15)

        return frame

    # ------------------------------------------------------------------
    def _render(self):
        robot_pos = self._get_robot_position() if self._show_projection else None

        panels = []
        for name in ['cam1', 'cam2', 'cam3']:
            frame = self._frames[name]

            if frame is None:
                panel = np.full((DISPLAY_H, DISPLAY_W, 3), 50, dtype=np.uint8)
                cv2.putText(panel, f'{name.upper()} — waiting...',
                            (10, DISPLAY_H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (180, 180, 180), 1, cv2.LINE_AA)
            else:
                panel = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
                panel = self.draw_overlays(panel, name, robot_pos)

                # FPS counter
                fps_txt = f'{self._fps[name]:.1f} Hz'
                cv2.putText(panel, fps_txt, (DISPLAY_W - 82, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0),       2)
                cv2.putText(panel, fps_txt, (DISPLAY_W - 82, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Coloured label bar
            colour = CAM_COLOURS[name]
            cv2.rectangle(panel, (0, 0), (DISPLAY_W, 26), colour, -1)
            cv2.putText(panel, name.upper(), (8, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)

            # Show robot position if available
            if robot_pos is not None:
                pos_txt = f'robot ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})'
                cv2.putText(panel, pos_txt, (8, DISPLAY_H - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (0, 0, 0),       2, cv2.LINE_AA)
                cv2.putText(panel, pos_txt, (8, DISPLAY_H - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (0, 255, 255),   1, cv2.LINE_AA)

            panels.append(panel)

        combined = np.hstack(panels)

        # Status bar at bottom
        status = "Projection: ON  (p=toggle)" if self._show_projection else "Projection: OFF (p=toggle)"
        cv2.putText(combined, status, (8, combined.shape[0] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)

        cv2.imshow('External Cameras', combined)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            cv2.destroyAllWindows()
            rclpy.shutdown()
        elif key == ord('p'):
            self._show_projection = not self._show_projection
            self.get_logger().info(
                f"Projection overlay: {'ON' if self._show_projection else 'OFF'}"
            )


def main(args=None):
    rclpy.init(args=args)
    node = CameraViewer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
