"""
Floor-plane constraint utilities.

The robot's base_link is always at Z = base_link_z (default 0.15 m).
Two helpers:
  - constrain_dlt_rhs   : convert the (2n×4) DLT matrix into a (2n×2) system for (X, Y)
  - intersect_rays_floor: intersect a set of rays with the floor plane, return mean XY
"""

import numpy as np


def constrain_dlt(A: np.ndarray, z0: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Given the (2n×4) DLT matrix A such that A @ [X,Y,Z,1]^T = 0,
    fix Z = z0 and return (A_2d, b_2d) for the reduced system:
        A_2d @ [X, Y]^T = b_2d   (2n×2)  @  (2,)  =  (2n,)
    Solve with np.linalg.lstsq.
    """
    A_2d = A[:, :2]
    b_2d = -(A[:, 2] * z0 + A[:, 3])
    return A_2d, b_2d


def intersect_rays_floor(
        origins: list[np.ndarray],
        directions: list[np.ndarray],
        z0: float) -> np.ndarray:
    """
    Intersect each 3D ray with the horizontal plane Z = z0.
    Average the valid intersection points and return [X_mean, Y_mean, z0].

    A ray is considered invalid (skipped) if its Z-component is nearly zero
    (ray nearly parallel to the floor).
    """
    points = []
    for C, d in zip(origins, directions):
        if abs(d[2]) < 1e-6:
            continue
        t = (z0 - C[2]) / d[2]
        if t < 0:
            continue   # intersection is behind the camera
        points.append(C + t * d)

    if not points:
        raise ValueError('No valid ray-floor intersections — all rays parallel to floor?')

    pts  = np.array(points)       # (k, 3)
    mean = pts.mean(axis=0)       # average XY; Z should be ≈ z0
    return np.array([mean[0], mean[1], z0])
