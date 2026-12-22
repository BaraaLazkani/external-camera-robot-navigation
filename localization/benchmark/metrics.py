"""
Seven evaluation metrics for 3D triangulation methods.

All distance metrics are returned in centimetres (cm).
Inference time metrics are in milliseconds (ms).
"""

import time
import numpy as np


# ─── Basic accuracy ───────────────────────────────────────────────────────────

def rmse_cm(pred_xyz: np.ndarray, gt_xyz: np.ndarray) -> float:
    """3D Position RMSE in cm.  pred/gt shape: (N, 3)."""
    errors = np.linalg.norm(pred_xyz - gt_xyz, axis=1)   # (N,)
    return float(np.sqrt(np.mean(errors ** 2)) * 100.0)


def mae_cm(pred_xyz: np.ndarray, gt_xyz: np.ndarray) -> float:
    """Mean absolute 3D position error in cm.  pred/gt shape: (N, 3)."""
    errors = np.linalg.norm(pred_xyz - gt_xyz, axis=1)
    return float(np.mean(errors) * 100.0)


# ─── Inference timing ─────────────────────────────────────────────────────────

def inference_time_ms(tri_fn, uvs_list: list, Ps: np.ndarray,
                      z_prior: float | None,
                      warmup: int = 50, repeats: int = 1000) -> float:
    """
    Mean time per triangulation call in ms.
    tri_fn(uvs, Ps, z_prior) → (3,) xyz
    uvs_list : list of (n_cams, 2) arrays
    """
    sample = uvs_list[0]
    for _ in range(warmup):
        tri_fn(sample, Ps, z_prior)

    start = time.perf_counter()
    for i in range(repeats):
        tri_fn(uvs_list[i % len(uvs_list)], Ps, z_prior)
    elapsed = time.perf_counter() - start
    return elapsed / repeats * 1000.0


def computational_cost_ms(tri_fn, uvs_list: list, Ps: np.ndarray,
                          z_prior: float | None) -> float:
    """Total wall time divided by number of samples (ms/frame)."""
    start = time.perf_counter()
    for uvs in uvs_list:
        tri_fn(uvs, Ps, z_prior)
    elapsed = time.perf_counter() - start
    return elapsed / len(uvs_list) * 1000.0


# ─── Robustness ───────────────────────────────────────────────────────────────

def occlusion_robustness_cm(tri_fn, uvs_list: list, Ps: np.ndarray,
                            gt_xyz: np.ndarray,
                            z_prior: float | None) -> float:
    """
    RMSE when one camera is excluded.  Averages over all leave-one-out scenarios.
    Requires n_cams >= 3 (so at least 2 remain).
    """
    n_cams = Ps.shape[0]
    rmses  = []
    for drop_idx in range(n_cams):
        keep = [i for i in range(n_cams) if i != drop_idx]
        Ps_occ = Ps[keep]
        preds = []
        for uvs in uvs_list:
            uvs_occ = uvs[keep]
            preds.append(tri_fn(uvs_occ, Ps_occ, z_prior))
        rmses.append(rmse_cm(np.array(preds), gt_xyz))
    return float(np.mean(rmses))


def noise_robustness_cm(tri_fn, uvs_list: list, Ps: np.ndarray,
                        gt_xyz: np.ndarray,
                        z_prior: float | None,
                        sigma_px: float,
                        rng: np.random.Generator) -> float:
    """
    RMSE after adding Gaussian noise N(0, sigma_px²) to all (u,v) observations.
    """
    preds = []
    for uvs in uvs_list:
        noisy = uvs + rng.normal(0.0, sigma_px, size=uvs.shape)
        preds.append(tri_fn(noisy, Ps, z_prior))
    return rmse_cm(np.array(preds), gt_xyz)


def noise_robustness_curve(tri_fn, uvs_list: list, Ps: np.ndarray,
                           gt_xyz: np.ndarray,
                           z_prior: float | None,
                           sigma_values: list[float],
                           seed: int = 0) -> dict[float, float]:
    """Return {sigma: RMSE_cm} for each sigma in sigma_values."""
    rng = np.random.default_rng(seed)
    return {
        sigma: noise_robustness_cm(tri_fn, uvs_list, Ps, gt_xyz, z_prior, sigma, rng)
        for sigma in sigma_values
    }


# ─── Temporal stability ───────────────────────────────────────────────────────

def temporal_stability_cm(tri_fn, uvs_list: list, Ps: np.ndarray,
                          z_prior: float | None,
                          sigma_px: float,
                          n_trials: int,
                          seed: int = 1) -> float:
    """
    Per-position std-dev of 3D estimates under repeated noise injections,
    then averaged across all positions.  Models jitter at a stationary pose.

    Returns mean std-dev in cm.
    """
    rng = np.random.default_rng(seed)
    per_pos_std = []
    for uvs in uvs_list:
        trials = []
        for _ in range(n_trials):
            noisy = uvs + rng.normal(0.0, sigma_px, size=uvs.shape)
            trials.append(tri_fn(noisy, Ps, z_prior))
        trials = np.array(trials)         # (n_trials, 3)
        std_m  = np.linalg.norm(np.std(trials, axis=0))  # combined 3D std
        per_pos_std.append(std_m * 100.0)  # cm
    return float(np.mean(per_pos_std))
