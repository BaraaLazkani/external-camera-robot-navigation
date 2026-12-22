"""
DLT Triangulation — Direct Linear Transform.

For each camera i with projection matrix P_i and observed pixel (u_i, v_i),
the cross-product constraint gives 2 linear equations in X = [X, Y, Z, 1]^T:

    (u_i * P_i[2] - P_i[0]) @ X = 0
    (v_i * P_i[2] - P_i[1]) @ X = 0

Stack all cameras → A X = 0  (overdetermined).
Solution: right singular vector of A corresponding to the smallest singular value.

Reference: Hartley & Zisserman, "Multiple View Geometry", §12.2
"""

import numpy as np
from localization.core.floor_prior import constrain_dlt


def _build_A(uvs: np.ndarray, Ps: np.ndarray) -> np.ndarray:
    """
    Build the (2n × 4) coefficient matrix A.

    uvs : (n, 2) — pixel observations per camera
    Ps  : (n, 3, 4) — projection matrices
    """
    rows = []
    for (u, v), P in zip(uvs, Ps):
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    return np.array(rows, dtype=np.float64)


def triangulate(uvs: np.ndarray,
                Ps:  np.ndarray,
                z_prior: float | None = None) -> np.ndarray:
    """
    DLT triangulation.

    uvs     : (n, 2) pixel observations
    Ps      : (n, 3, 4) projection matrices
    z_prior : optional fixed Z value (floor plane, e.g. 0.15 m)

    Returns (3,) world point [X, Y, Z].
    """
    uvs = np.asarray(uvs, dtype=np.float64)
    Ps  = np.asarray(Ps,  dtype=np.float64)

    A = _build_A(uvs, Ps)

    if z_prior is None:
        _, _, Vt = np.linalg.svd(A)
        X_h = Vt[-1]                          # null-space vector (4,)
        if abs(X_h[3]) < 1e-12:
            X_h[3] = 1e-12
        return X_h[:3] / X_h[3]

    # Z-constrained: reduce to 2-DOF system
    A_2d, b_2d = constrain_dlt(A, z_prior)
    xy, _, _, _ = np.linalg.lstsq(A_2d, b_2d, rcond=None)
    return np.array([xy[0], xy[1], z_prior])
