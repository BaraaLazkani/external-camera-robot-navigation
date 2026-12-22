"""
Optimal Triangulation — Levenberg-Marquardt minimising total reprojection error.

Minimises:
    Σ_i  ‖ proj(P_i, X) − (u_i, v_i) ‖²

where proj(P, X) = [P[0]·X_h / P[2]·X_h,  P[1]·X_h / P[2]·X_h]

Initialised from the DLT solution for fast convergence.

Reference: Hartley & Zisserman "Multiple View Geometry", §12.3;
           Triggs et al., "Bundle Adjustment — A Modern Synthesis" (2000).
"""

import numpy as np
from scipy.optimize import least_squares

from localization.methods.dlt import triangulate as dlt_triangulate


def _project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Project 3D point X through P, return (u, v)."""
    X_h  = np.append(X, 1.0)
    uvw  = P @ X_h
    return uvw[:2] / uvw[2]


def _residuals_3d(params: np.ndarray,
                  uvs: np.ndarray,
                  Ps:  np.ndarray) -> np.ndarray:
    X = params                              # (3,)
    res = []
    for (u_gt, v_gt), P in zip(uvs, Ps):
        u_pred, v_pred = _project(P, X)
        res.extend([u_pred - u_gt, v_pred - v_gt])
    return np.array(res, dtype=np.float64)


def _residuals_2d(params: np.ndarray,
                  uvs: np.ndarray,
                  Ps:  np.ndarray,
                  z0:  float) -> np.ndarray:
    X = np.array([params[0], params[1], z0])
    return _residuals_3d(X, uvs, Ps)


def triangulate(uvs: np.ndarray,
                Ps:  np.ndarray,
                z_prior: float | None = None) -> np.ndarray:
    """
    Optimal (LM) triangulation.

    uvs     : (n, 2) pixel observations
    Ps      : (n, 3, 4) projection matrices
    z_prior : optional fixed Z value (floor plane, e.g. 0.15 m)

    Returns (3,) world point [X, Y, Z].
    """
    uvs = np.asarray(uvs, dtype=np.float64)
    Ps  = np.asarray(Ps,  dtype=np.float64)

    X0 = dlt_triangulate(uvs, Ps, z_prior=z_prior)

    if z_prior is None:
        result = least_squares(
            _residuals_3d, X0,
            args=(uvs, Ps),
            method='lm',
        )
        return result.x

    result = least_squares(
        _residuals_2d, X0[:2],
        args=(uvs, Ps, z_prior),
        method='lm',
    )
    return np.array([result.x[0], result.x[1], z_prior])
