"""
ekf.py — Extended Kalman Filter for robot pose estimation.

State: x = [x, y, θ, vx, vy, ω]   (all in world frame / SI units)
  x, y  : position (m)
  θ     : heading (rad)
  vx, vy: world-frame velocity (m/s)
  ω     : yaw rate (rad/s)

Prediction input (from IMU):
  omega_z : gyro z-axis (rad/s)  — used directly for ω and to propagate θ
  ax_body : accelerometer x in body frame (m/s²)
  ay_body : accelerometer y in body frame (m/s²)

Measurement (from vision):
  z_xy : (2,) world-frame [x, y] position from DeepCNN triangulation

Adaptive R (Innovation-based Adaptive Estimation — IAE):
  When adaptive_R=True, the measurement noise covariance R is updated online
  from a sliding window of recent accepted innovations using the Mohamed–Schwarz
  covariance-matching formula:
      R̂ = C_ν − H·P⁻·Hᵀ   (C_ν = empirical innovation covariance)
  The estimate is diagonalised, clamped to [R_floor, R_ceiling], and exponentially
  smoothed to avoid jitter.  Only gate-accepted innovations enter the window.

No ROS dependency — unit-testable with plain numpy.
"""

import collections
import math

import numpy as np

_I6 = np.eye(6)

# Constant measurement Jacobian H (maps state → [x, y])
_H = np.zeros((2, 6))
_H[0, 0] = 1.0
_H[1, 1] = 1.0


class EKF6:
    """6-state EKF with IMU prediction and vision-position update.

    Optional innovation-based adaptive R (IAE / covariance matching):
      adaptive_R          : enable online R adaptation
      adaptive_window     : sliding window length (accepted innovations)
      adaptive_min_samples: start adapting only after this many samples
      adaptive_forgetting : exponential smoothing factor α  (0 < α < 1)
                            higher → smoother / slower adaptation
      adaptive_R_floor    : lower clamp per diagonal entry (prevents R → 0)
      adaptive_R_ceiling  : upper clamp per diagonal entry (prevents R → ∞)
    """

    def __init__(
        self,
        Q_diag: list[float],
        R_diag: list[float],
        gating_chi2: float = 5.991,      # χ²(2, 0.95)
        adaptive_R: bool = False,
        adaptive_window: int = 30,
        adaptive_min_samples: int = 10,
        adaptive_forgetting: float = 0.95,
        adaptive_R_floor: float = 5e-5,
        adaptive_R_ceiling: float = 1e-2,
    ):
        self.x  = np.zeros(6)
        self.P  = np.diag([1.0, 1.0, 0.1, 0.5, 0.5, 0.1])
        self.Q  = np.diag(Q_diag)
        self.R  = np.diag(R_diag)
        self.R0 = self.R.copy()   # configured baseline (for reference / reset)
        self.gate = gating_chi2
        self._initialized = False

        # Adaptive R state
        self._adaptive_R      = adaptive_R
        self._adap_min        = adaptive_min_samples
        self._adap_alpha      = adaptive_forgetting
        self._adap_floor      = adaptive_R_floor
        self._adap_ceiling    = adaptive_R_ceiling
        self._innov_window: collections.deque[np.ndarray] = collections.deque(
            maxlen=adaptive_window
        )
        # NIS window (for diagnostics: mean NIS ≈ 2 means well-tuned)
        self._nis_window: collections.deque[float] = collections.deque(maxlen=adaptive_window)

    # ── Initialisation ────────────────────────────────────────────────────────

    def initialize(self, x: float, y: float, yaw: float = 0.0):
        """Hard reset of the full filter state.

        Sets position (x, y) and heading (yaw), zeroes all velocities,
        restores a large (uncertain) covariance so subsequent vision updates
        are accepted by the Mahalanobis gate, and clears the adaptive-R
        innovation/NIS windows.  Used at startup and on benchmark teleport.
        """
        self.x = np.zeros(6)
        self.x[0] = x
        self.x[1] = y
        self.x[2] = yaw
        # Large diagonal: 1.0 on position/heading, 0.1 on velocities —
        # otherwise a previously-converged (tiny) P gate-rejects the new fix.
        self.P = np.diag([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
        self._innov_window.clear()
        self._nis_window.clear()
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    # ── Prediction step ───────────────────────────────────────────────────────

    def predict(self, omega_z: float, ax_body: float, ay_body: float, dt: float):
        """Propagate state forward by dt using IMU measurements as control input."""
        if not self._initialized:
            return

        x, y, th, vx, vy, om = self.x

        cos_th, sin_th = math.cos(th), math.sin(th)

        # Body → world frame acceleration
        ax_w = ax_body * cos_th - ay_body * sin_th
        ay_w = ax_body * sin_th + ay_body * cos_th

        # State transition
        self.x = np.array([
            x  + vx * dt,
            y  + vy * dt,
            th + om * dt,
            vx + ax_w * dt,
            vy + ay_w * dt,
            omega_z,               # gyro is a direct measurement of ω
        ])

        # Jacobian F = ∂f/∂x
        F = np.array([
            [1, 0, 0,                                    dt, 0,  0],
            [0, 1, 0,                                    0,  dt, 0],
            [0, 0, 1,                                    0,  0,  dt],
            [0, 0, (-ax_body * sin_th - ay_body * cos_th) * dt, 1, 0, 0],
            [0, 0, ( ax_body * cos_th - ay_body * sin_th) * dt, 0, 1, 0],
            [0, 0, 0,                                    0,  0,  0],  # ω set directly
        ], dtype=float)

        self.P = F @ self.P @ F.T + self.Q

    # ── Update step ───────────────────────────────────────────────────────────

    def update(self, z_xy: np.ndarray) -> bool:
        """
        Update with a 2-D vision position measurement [x_meas, y_meas].
        Returns True if the measurement was accepted (passed the gate).

        When adaptive_R is enabled the innovation-based IAE (Mohamed–Schwarz)
        covariance-matching step runs *after* every accepted update.
        """
        if not self._initialized:
            return False

        # Save predicted P before the update (needed for R̂ = C_ν − H·P⁻·Hᵀ)
        P_pred = self.P.copy()

        innov = z_xy - _H @ self.x
        S     = _H @ self.P @ _H.T + self.R

        # Mahalanobis gating — uses current (possibly adapted) R
        S_inv = np.linalg.inv(S)
        d2    = float(innov @ S_inv @ innov)

        # Track NIS regardless of gate outcome (windowed, for diagnostics)
        self._nis_window.append(d2)

        if d2 > self.gate:
            # Rejected: do NOT add to innovation window (would inflate R)
            return False

        K      = self.P @ _H.T @ S_inv
        self.x = self.x + K @ innov
        self.P = (_I6 - K @ _H) @ self.P

        # Adaptive R update (only on accepted innovations)
        if self._adaptive_R:
            self._innov_window.append(innov.copy())
            self._adapt_R(P_pred)

        return True

    # ── Innovation-based adaptive R (IAE / covariance matching) ──────────────

    def _adapt_R(self, P_pred: np.ndarray) -> None:
        """
        Mohamed–Schwarz covariance-matching update of R.

        R̂ = C_ν − H·P⁻·Hᵀ
        where C_ν = (1/M) Σ νⱼ νⱼᵀ  (empirical innovation covariance)

        Stability safeguards:
          - Only diagonal of R̂ is used (x/y noise modeled as independent).
          - Each diagonal entry clamped to [R_floor, R_ceiling].
          - Exponential smoothing: R ← α·R + (1−α)·R̂_clamped.
        """
        M = len(self._innov_window)
        if M < self._adap_min:
            return

        # Empirical innovation covariance C_ν  (vectorized)
        W = np.array(self._innov_window)          # (M, 2)
        C_nu = (W.T @ W) / M                      # (2, 2)

        # Mohamed–Schwarz estimate
        R_hat = C_nu - _H @ P_pred @ _H.T         # (2, 2)

        # Diagonalise and clamp
        diag_est = np.clip(np.diag(R_hat), self._adap_floor, self._adap_ceiling)

        # Exponential smoothing
        self.R = self._adap_alpha * self.R + (1.0 - self._adap_alpha) * np.diag(diag_est)

    # ── Accessors ─────────────────────────────────────────────────────────────

    @property
    def state(self) -> np.ndarray:
        return self.x.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self.P.copy()

    @property
    def R_diag(self) -> np.ndarray:
        """Current measurement noise diagonal (σ² per axis, in m²)."""
        return np.diag(self.R).copy()

    def mean_nis(self) -> float:
        """
        Mean Normalized Innovation Squared over the recent window.
        For a 2-DOF measurement, a well-tuned filter gives mean NIS ≈ 2.
        Values consistently > 2: filter overconfident (increase R or Q).
        Values consistently < 2: filter underconfident (decrease R or Q).
        Returns NaN if no data yet.
        """
        if not self._nis_window:
            return float('nan')
        return float(np.mean(self._nis_window))
