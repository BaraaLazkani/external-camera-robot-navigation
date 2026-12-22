"""
Loads projection matrices from YAML and provides helpers for building camera rays.
"""

import os
import numpy as np
import yaml


def load_config(cfg_path: str = None) -> dict:
    if cfg_path is None:
        cfg_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    with open(os.path.expanduser(cfg_path)) as f:
        return yaml.safe_load(f)


def load_projection_matrices(yaml_path: str) -> dict[str, np.ndarray]:
    """Return {cam_name: P (3×4 float64)} from the saved YAML."""
    with open(os.path.expanduser(yaml_path)) as f:
        raw = yaml.safe_load(f)
    return {
        name: np.array(d['P'], dtype=np.float64).reshape(3, 4)
        for name, d in raw.items()
    }


def camera_center(P: np.ndarray) -> np.ndarray:
    """
    Compute camera centre in world frame from a 3×4 projection matrix.
    C is the right null vector of P, found via SVD.
    Returns shape (3,).
    """
    _, _, Vt = np.linalg.svd(P)
    C_h = Vt[-1]              # last row of V^T = last right singular vector
    return C_h[:3] / C_h[3]


def backproject_ray(P: np.ndarray, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (origin, direction) of the 3D ray through pixel (u, v).

    origin    : camera centre in world frame, shape (3,)
    direction : unit vector from camera centre toward the scene point, shape (3,)
    """
    C = camera_center(P)

    # Moore-Penrose pseudo-inverse back-projects the pixel to a 3D point on the ray
    P_plus = np.linalg.pinv(P)               # (4×3)
    m_h    = np.array([u, v, 1.0])           # homogeneous pixel
    X_h    = P_plus @ m_h                    # (4,)
    X_back = X_h[:3] / X_h[3]               # dehomogenize

    direction = X_back - C
    norm = np.linalg.norm(direction)
    if norm < 1e-12:
        raise ValueError(f'Degenerate ray for pixel ({u}, {v}): camera centre ≈ backprojected point')
    return C, direction / norm


def build_rays(Ps: dict[str, np.ndarray],
               uvs: dict[str, tuple[float, float]]
               ) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Build a list of (origin, direction) rays for all cameras.

    Ps  : {cam_name: P (3×4)}
    uvs : {cam_name: (u, v)}
    Returns list aligned with sorted(Ps.keys()).
    """
    return [
        backproject_ray(Ps[cam], uvs[cam][0], uvs[cam][1])
        for cam in sorted(Ps.keys())
    ]
