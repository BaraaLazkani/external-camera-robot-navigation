"""
Midpoint Ray Intersection — closest point to N 3D rays.

For each camera i, backproject the pixel (u_i, v_i) to a 3D ray:
    ray_i = { C_i + t * d_i | t ∈ ℝ }

Find the world point X that minimises the sum of squared perpendicular
distances to all rays:

    min_X  Σ_i  ‖(X − C_i) − ((X − C_i)·d_i) d_i‖²

The closed-form solution is:
    A X = b,   where
    A = Σ_i  (I − d_i d_i^T)
    b = Σ_i  (I − d_i d_i^T) C_i

Reference: Hartley & Sturm (1997); also known as the "linear triangulation"
           or "direct least-squares" method in the multi-view literature.
"""

import numpy as np
from localization.core.projection import backproject_ray
from localization.core.floor_prior import intersect_rays_floor


def triangulate(uvs: np.ndarray,
                Ps:  np.ndarray,
                z_prior: float | None = None) -> np.ndarray:
    """
    Midpoint-ray triangulation.

    uvs     : (n, 2) pixel observations
    Ps      : (n, 3, 4) projection matrices
    z_prior : optional fixed Z value (floor plane, e.g. 0.15 m)

    Returns (3,) world point [X, Y, Z].
    """
    uvs = np.asarray(uvs, dtype=np.float64)
    Ps  = np.asarray(Ps,  dtype=np.float64)

    origins    = []
    directions = []
    for (u, v), P in zip(uvs, Ps):
        C, d = backproject_ray(P, u, v)
        origins.append(C)
        directions.append(d)

    if z_prior is not None:
        return intersect_rays_floor(origins, directions, z_prior)

    # Unconstrained: solve  A X = b  (3×3 system)
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3,      dtype=np.float64)
    I = np.eye(3, dtype=np.float64)
    for C, d in zip(origins, directions):
        d = d.reshape(3, 1)
        M  = I - d @ d.T      # (3×3) projection onto plane ⊥ to d
        A += M
        b += M @ C

    return np.linalg.solve(A, b)
