"""
projection_matrix_builder.py

Computes the 3×4 projection matrices P1, P2, P3 for each external camera
from the known SDF parameters (no checkerboard needed in simulation).

Coordinate system handling
--------------------------
Gazebo camera frame: X=forward (optical axis), Y=left, Z=up
OpenCV camera frame: X=right,  Y=down,          Z=forward (optical axis)

Transform from Gazebo cam frame → CV cam frame:
    R_gz2cv = [[ 0, -1,  0],
               [ 0,  0, -1],
               [ 1,  0,  0]]

SDF RPY convention (extrinsic XYZ):
    R_cam_to_world = R_z(yaw) @ R_y(pitch) @ R_x(roll)

Full projection:
    R_world_to_cv = R_gz2cv @ R_cam_to_world.T
    t             = -R_world_to_cv @ position_world
    P             = K @ [R_world_to_cv | t]

Saved to: camera_system/config/projection_matrices.yaml

Run:
    ros2 run camera_system build_projection_matrices
"""

import math
import os
import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory


# Fixed transform: Gazebo camera frame → OpenCV camera frame
#
# Gazebo cam: X=forward, Y=left,  Z=up
# OpenCV cam: X=right,   Y=down,  Z=forward
#
# X_cv =  -Y_gz   (right  = -left)
# Y_cv =  -Z_gz   (down   = -up)
# Z_cv =   X_gz   (forward = forward)
R_GZ2CV = np.array([
    [ 0., -1.,  0.],
    [ 0.,  0., -1.],
    [ 1.,  0.,  0.]
], dtype=np.float64)


def rpy_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Gazebo SDF RPY → R_cam_to_world.
    Convention: R = R_z(yaw) @ R_y(pitch) @ R_x(roll)   (extrinsic XYZ)
    """
    cr, sr = math.cos(roll),  math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw),   math.sin(yaw)

    Rx = np.array([[1,  0,   0 ],
                   [0,  cr, -sr],
                   [0,  sr,  cr]], dtype=np.float64)

    Ry = np.array([[ cp, 0, sp],
                   [  0, 1,  0],
                   [-sp, 0, cp]], dtype=np.float64)

    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [ 0,   0, 1]], dtype=np.float64)

    return Rz @ Ry @ Rx


def build_K(width: int, height: int, fov_h: float) -> np.ndarray:
    """
    Build 3×3 intrinsic matrix from image dimensions and horizontal FOV.
    fx = fy = (width/2) / tan(fov_h/2)   (square pixels, no distortion)
    """
    fx = (width / 2.0) / math.tan(fov_h / 2.0)
    cx = width  / 2.0
    cy = height / 2.0
    return np.array([[fx,  0., cx],
                     [ 0., fx, cy],
                     [ 0.,  0., 1.]], dtype=np.float64)


def build_projection_matrix(cam: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (P, K, R_world_to_cv, t_world_to_cv) for a camera config dict.
    P is the 3×4 matrix such that [u,v,1] ~ P @ [X,Y,Z,1]
    """
    pos = np.array(cam['position'], dtype=np.float64)
    roll, pitch, yaw = cam['rpy']

    K  = build_K(cam['width'], cam['height'], cam['fov_h'])
    R_cam_to_world = rpy_to_rotation_matrix(roll, pitch, yaw)
    R_world_to_gz  = R_cam_to_world.T
    R_world_to_cv  = R_GZ2CV @ R_world_to_gz
    t              = -R_world_to_cv @ pos            # (3,)

    P = K @ np.hstack([R_world_to_cv, t.reshape(3, 1)])   # (3,4)
    return P, K, R_world_to_cv, t


def project_point(P: np.ndarray, world_point: np.ndarray) -> tuple[float, float, float]:
    """
    Project a 3D world point through P.
    Returns (u, v, depth_in_cv_frame).
    depth < 0 means the point is behind the camera.
    """
    p_h = np.append(world_point, 1.0)           # homogeneous (4,)
    uvw = P @ p_h                                # (3,)
    depth = uvw[2]
    if abs(depth) < 1e-9:
        return float('nan'), float('nan'), depth
    u = uvw[0] / depth
    v = uvw[1] / depth
    return u, v, depth


def validate(cameras: dict, projection_matrices: dict) -> bool:
    """
    Validate projection matrices against known world points.
    Known points: room corners at floor level + room centre.
    Returns True if all points project within image bounds and in front of cameras.
    """
    print("\n" + "="*60)
    print("VALIDATION — projecting known floor points")
    print("="*60)

    test_points = {
        'centre':    np.array([0.0,  0.0,  0.0]),
        'NE corner': np.array([3.5,  3.5,  0.0]),
        'NW corner': np.array([-3.5, 3.5,  0.0]),
        'SE corner': np.array([3.5, -3.5,  0.0]),
        'SW corner': np.array([-3.5,-3.5,  0.0]),
    }

    all_ok = True
    for cam_name, cam_cfg in cameras.items():
        P = projection_matrices[cam_name]
        W, H = cam_cfg['width'], cam_cfg['height']
        print(f"\n  {cam_name}:")
        for pt_name, pt in test_points.items():
            u, v, depth = project_point(P, pt)
            in_frame = (0 <= u < W) and (0 <= v < H) and (depth > 0)
            status = "✓" if in_frame else "✗ OUTSIDE"
            print(f"    {pt_name:12s}  u={u:6.1f}  v={v:6.1f}  depth={depth:5.2f}m  {status}")
            if not in_frame:
                all_ok = False

    print()
    if all_ok:
        print("All known points project inside all camera frames. ✓")
    else:
        print("WARNING: some points fall outside camera frames.")
        print("  This is acceptable if at least 2 cameras see every floor point.")
    print("="*60)
    return all_ok


def save_matrices(projection_matrices: dict, cameras: dict, out_path: str):
    """Save projection matrices and camera metadata to YAML."""
    data = {}
    for cam_name, P in projection_matrices.items():
        cam = cameras[cam_name]
        data[cam_name] = {
            'P':        P.flatten().tolist(),       # 12 floats, row-major
            'width':    cam['width'],
            'height':   cam['height'],
            'position': cam['position'],
            'rpy':      cam['rpy'],
        }
    with open(out_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"\nProjection matrices saved to:\n  {out_path}")


def main():
    pkg_share = get_package_share_directory('camera_system')
    params_file = os.path.join(pkg_share, 'config', 'camera_params.yaml')
    out_file    = os.path.join(pkg_share, 'config', 'projection_matrices.yaml')

    with open(params_file, 'r') as f:
        config = yaml.safe_load(f)

    cameras = config['cameras']
    projection_matrices = {}

    print("\n" + "="*60)
    print("PROJECTION MATRIX BUILDER")
    print("="*60)

    for cam_name, cam in cameras.items():
        P, K, R, t = build_projection_matrix(cam)
        projection_matrices[cam_name] = P

        print(f"\n{cam_name}:")
        print(f"  position (world): {cam['position']}")
        print(f"  RPY (rad):        {cam['rpy']}")
        print(f"  K  (fx,fy,cx,cy): {K[0,0]:.2f}, {K[1,1]:.2f}, {K[0,2]:.2f}, {K[1,2]:.2f}")
        print(f"  P (3x4):")
        for row in P:
            print(f"    {row}")

    validate(cameras, projection_matrices)
    save_matrices(projection_matrices, cameras, out_file)


if __name__ == '__main__':
    main()
