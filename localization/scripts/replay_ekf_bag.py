"""
replay_ekf_bag.py — Offline A/B comparison: fixed-R EKF vs adaptive-R (IAE) EKF.

Replays the recorded step7_test bag through the EKF6 Python class directly
(no ROS nodes needed) and computes RMSE against Gazebo ground truth for:
  • Vision only    (/robot/pose_estimate)
  • Fixed-R EKF    (adaptive_R=False, R from ekf_params.yaml)
  • Adaptive-R EKF (adaptive_R=True,  IAE / Mohamed–Schwarz)

Usage (ROS Python — needs rosbag2_py):
  source ~/ros2_ws/install/setup.bash
  python3 localization/scripts/replay_ekf_bag.py

Usage (venv — needs: pip install rosbag2_py  OR just run with ROS Python):
  source ~/ros2_ws/venv/bin/activate
  python3 localization/scripts/replay_ekf_bag.py

Output:
  Prints comparison table to stdout.
  Saves overlay plot to <BAG_PATH>/replay_comparison.png
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
BAG_PATH = str(ROOT / 'step7_test')

# Fixed-R baseline (from ekf_params.yaml — σ = 2.05 cm)
R_DIAG_FIXED = [0.00042, 0.00042]

# EKF process noise (from ekf_params.yaml)
Q_DIAG = [0.001, 0.001, 0.0001, 0.01, 0.01, 0.001]

# Mahalanobis gate
GATING_CHI2 = 5.991

# Adaptive R settings (mirrors ekf_params.yaml)
ADAPTIVE_WINDOW      = 30
ADAPTIVE_MIN_SAMPLES = 10
ADAPTIVE_FORGETTING  = 0.95
ADAPTIVE_R_FLOOR     = 5e-5
ADAPTIVE_R_CEILING   = 1e-2

# ── Imports ───────────────────────────────────────────────────────────────────
try:
    from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from tf2_msgs.msg import TFMessage
except ImportError as e:
    sys.exit(
        f'Import error: {e}\n'
        'Run with: source ~/ros2_ws/install/setup.bash && python3 ...'
    )

# EKF6 lives in src/ — add to path
sys.path.insert(0, str(ROOT / 'src' / 'ekf_fusion'))
from ekf_fusion.ekf import EKF6


# ── Bag reader ────────────────────────────────────────────────────────────────

def read_bag(bag_path: str) -> dict:
    """Read all relevant topics from the bag, sorted by time.

    Returns dict of {topic: np.ndarray} where each array is (N, cols):
      /ground_truth/tf       : (t, x, y)
      /robot/pose_estimate   : (t, x, y)
      /imu/data              : (t, ax, ay, oz)
    """
    type_map = {
        '/ground_truth/tf':      TFMessage,
        '/robot/pose_estimate':  PoseWithCovarianceStamped,
        '/imu/data':             Imu,
    }
    rows: dict[str, list] = {k: [] for k in type_map}

    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=bag_path, storage_id='mcap'),
        ConverterOptions('', ''),
    )

    while reader.has_next():
        topic, raw, ts_ns = reader.read_next()
        if topic not in type_map:
            continue
        msg = deserialize_message(raw, type_map[topic])
        t = ts_ns * 1e-9

        if topic == '/ground_truth/tf':
            if msg.transforms:
                p = msg.transforms[0].transform.translation
                rows[topic].append((t, p.x, p.y))
        elif topic == '/robot/pose_estimate':
            rows[topic].append((t, msg.pose.pose.position.x, msg.pose.pose.position.y))
        elif topic == '/imu/data':
            rows[topic].append((
                t,
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.angular_velocity.z,
            ))

    def sa(lst):
        a = np.array(lst, dtype=float)
        return a[a[:, 0].argsort()]

    return {k: sa(v) for k, v in rows.items() if v}


# ── EKF replay ────────────────────────────────────────────────────────────────

def replay_ekf(imu: np.ndarray, vision: np.ndarray, adaptive: bool) -> dict:
    """Replay IMU + vision through EKF6, return fused trajectory + diagnostics.

    imu    : (N, 4) columns [t, ax, ay, oz]
    vision : (M, 3) columns [t, x, y]

    Returns:
      {
        'traj': (K, 3) array [t, x, y]  — fused pose at every IMU tick
        'accepted': int, 'rejected': int,
        'mean_nis': float,
        'R_diag_final': (2,) final adapted R diagonal
      }
    """
    ekf = EKF6(
        Q_DIAG, R_DIAG_FIXED, GATING_CHI2,
        adaptive_R=adaptive,
        adaptive_window=ADAPTIVE_WINDOW,
        adaptive_min_samples=ADAPTIVE_MIN_SAMPLES,
        adaptive_forgetting=ADAPTIVE_FORGETTING,
        adaptive_R_floor=ADAPTIVE_R_FLOOR,
        adaptive_R_ceiling=ADAPTIVE_R_CEILING,
    )

    # Merge IMU and vision into a single time-sorted event stream
    # tag: 0 = IMU, 1 = vision
    imu_events    = [(row[0], 0, row) for row in imu]
    vision_events = [(row[0], 1, row) for row in vision]
    events = sorted(imu_events + vision_events, key=lambda e: e[0])

    traj: list[tuple[float, float, float]] = []
    last_imu_t: float | None = None
    accepted = 0
    rejected = 0

    for ev_t, ev_type, row in events:
        if ev_type == 0:
            # IMU event
            if last_imu_t is not None:
                dt = ev_t - last_imu_t
                if 0 < dt <= 0.5:
                    ekf.predict(row[3], row[1], row[2], dt)
            last_imu_t = ev_t

            if ekf.initialized:
                state = ekf.state
                traj.append((ev_t, state[0], state[1]))
        else:
            # Vision event
            x_m, y_m = row[1], row[2]
            if not ekf.initialized:
                ekf.initialize(x_m, y_m)
            else:
                ok = ekf.update(np.array([x_m, y_m]))
                if ok:
                    accepted += 1
                else:
                    rejected += 1

    return {
        'traj':         np.array(traj) if traj else np.zeros((0, 3)),
        'accepted':     accepted,
        'rejected':     rejected,
        'mean_nis':     ekf.mean_nis(),
        'R_diag_final': ekf.R_diag,
    }


# ── RMSE helper ───────────────────────────────────────────────────────────────

def compute_rmse(traj: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Interpolate traj onto GT timestamps and compute RMSE and MAE (cm)."""
    if len(traj) == 0:
        return float('nan'), float('nan')

    t0 = max(gt[0, 0], traj[0, 0])
    t1 = min(gt[-1, 0], traj[-1, 0])
    mask = (gt[:, 0] >= t0) & (gt[:, 0] <= t1)
    ref_t = gt[mask, 0]
    if len(ref_t) == 0:
        return float('nan'), float('nan')

    gt_x = gt[mask, 1]
    gt_y = gt[mask, 2]
    pred_x = np.interp(ref_t, traj[:, 0], traj[:, 1])
    pred_y = np.interp(ref_t, traj[:, 0], traj[:, 2])

    err = np.sqrt((pred_x - gt_x)**2 + (pred_y - gt_y)**2)
    return float(np.sqrt(np.mean(err**2))) * 100, float(np.mean(err)) * 100


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print('Reading bag ...')
    data = read_bag(BAG_PATH)

    if '/ground_truth/tf' not in data:
        sys.exit('ERROR: /ground_truth/tf not in bag. Re-record with the updated sim.')
    if '/robot/pose_estimate' not in data:
        sys.exit('ERROR: /robot/pose_estimate not in bag.')
    if '/imu/data' not in data:
        sys.exit('ERROR: /imu/data not in bag.')

    gt     = data['/ground_truth/tf']
    vision = data['/robot/pose_estimate']
    imu    = data['/imu/data']

    print(f'  GT frames      : {len(gt)}')
    print(f'  Vision frames  : {len(vision)}')
    print(f'  IMU frames     : {len(imu)}')

    # Vision-only RMSE
    vis_rmse, vis_mae = compute_rmse(vision, gt)

    # Fixed-R EKF
    print('\nReplaying fixed-R EKF ...')
    res_fixed = replay_ekf(imu, vision, adaptive=False)
    fixed_rmse, fixed_mae = compute_rmse(res_fixed['traj'], gt)

    # Adaptive-R EKF
    print('Replaying adaptive-R EKF (IAE) ...')
    res_adap = replay_ekf(imu, vision, adaptive=True)
    adap_rmse, adap_mae = compute_rmse(res_adap['traj'], gt)

    # ── Print results ─────────────────────────────────────────────────────────
    print()
    print('─' * 68)
    print(f'{"Method":<22} {"RMSE (cm)":>10} {"MAE (cm)":>10} {"vs fixed":>10}')
    print('─' * 68)
    print(f'{"Vision only":<22} {vis_rmse:>10.2f} {vis_mae:>10.2f} {"—":>10}')
    print(f'{"Fixed-R EKF":<22} {fixed_rmse:>10.2f} {fixed_mae:>10.2f} {"—":>10}')
    delta = fixed_rmse - adap_rmse
    pct   = delta / fixed_rmse * 100 if fixed_rmse > 0 else 0
    print(f'{"Adaptive-R EKF (IAE)":<22} {adap_rmse:>10.2f} {adap_mae:>10.2f} {pct:>+9.1f}%')
    print('─' * 68)
    print(f'\nFixed  EKF  — accepted={res_fixed["accepted"]}  rejected={res_fixed["rejected"]}'
          f'  meanNIS={res_fixed["mean_nis"]:.2f}')
    rf = res_fixed["R_diag_final"]
    print(f'  Final R_diag: [{rf[0]*1e4:.2f}, {rf[1]*1e4:.2f}] × 10⁻⁴ m²')

    print(f'\nAdapt  EKF  — accepted={res_adap["accepted"]}  rejected={res_adap["rejected"]}'
          f'  meanNIS={res_adap["mean_nis"]:.2f}')
    ra = res_adap["R_diag_final"]
    print(f'  Final R_diag: [{ra[0]*1e4:.2f}, {ra[1]*1e4:.2f}] × 10⁻⁴ m²')
    r0 = R_DIAG_FIXED[0] * 1e4
    print(f'  Baseline R  : [{r0:.2f}, {r0:.2f}] × 10⁻⁴ m²  (fixed reference)')
    print(f'\nNote: well-tuned filter → mean NIS ≈ 2 for 2-DOF measurement.')

    # ── Plot ──────────────────────────────────────────────────────────────────
    t0_ref = gt[0, 0]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # — Trajectory —
    ax = axes[0]
    ax.plot(gt[:, 1], gt[:, 2], 'k-', lw=2, label='Ground truth')
    ax.plot(vision[:, 1], vision[:, 2], 'b:', lw=1.2, alpha=0.7,
            label=f'Vision only ({vis_rmse:.2f} cm)')
    if len(res_fixed['traj']) > 0:
        t = res_fixed['traj']
        ax.plot(t[:, 1], t[:, 2], 'g--', lw=1.2, alpha=0.8,
                label=f'Fixed-R EKF ({fixed_rmse:.2f} cm)')
    if len(res_adap['traj']) > 0:
        t = res_adap['traj']
        ax.plot(t[:, 1], t[:, 2], 'r-', lw=1.5,
                label=f'Adaptive-R EKF ({adap_rmse:.2f} cm)')
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.set_title('Trajectory', fontweight='bold')
    ax.legend(fontsize=8); ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.5)

    # — Error vs time —
    ax = axes[1]
    mask = (gt[:, 0] >= max(gt[0, 0], vision[0, 0])) & \
           (gt[:, 0] <= min(gt[-1, 0], vision[-1, 0]))
    ref_t = gt[mask, 0]
    gt_x, gt_y = gt[mask, 1], gt[mask, 2]

    vis_x = np.interp(ref_t, vision[:, 0], vision[:, 1])
    vis_y = np.interp(ref_t, vision[:, 0], vision[:, 2])
    ax.plot(ref_t - t0_ref,
            np.sqrt((vis_x - gt_x)**2 + (vis_y - gt_y)**2) * 100,
            'b:', lw=1, alpha=0.7, label=f'Vision ({vis_rmse:.2f} cm)')

    for res, label, color, ls in [
        (res_fixed, f'Fixed-R ({fixed_rmse:.2f} cm)', 'g', '--'),
        (res_adap,  f'Adaptive-R ({adap_rmse:.2f} cm)', 'r', '-'),
    ]:
        if len(res['traj']) > 0:
            traj = res['traj']
            ref_mask = (gt[:, 0] >= max(gt[0, 0], traj[0, 0])) & \
                       (gt[:, 0] <= min(gt[-1, 0], traj[-1, 0]))
            rt = gt[ref_mask, 0]
            gx, gy = gt[ref_mask, 1], gt[ref_mask, 2]
            px = np.interp(rt, traj[:, 0], traj[:, 1])
            py = np.interp(rt, traj[:, 0], traj[:, 2])
            ax.plot(rt - t0_ref, np.sqrt((px - gx)**2 + (py - gy)**2) * 100,
                    color=color, linestyle=ls, lw=1.2, label=label)

    ax.set_xlabel('Time (s)'); ax.set_ylabel('Error (cm)')
    ax.set_title('Position error vs time', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=':', alpha=0.5)

    # — Adapted R over time —
    ax = axes[2]
    if len(res_adap['traj']) > 0:
        # Re-replay to collect R evolution (store R at each update step)
        ekf_trace = EKF6(
            Q_DIAG, R_DIAG_FIXED, GATING_CHI2,
            adaptive_R=True,
            adaptive_window=ADAPTIVE_WINDOW,
            adaptive_min_samples=ADAPTIVE_MIN_SAMPLES,
            adaptive_forgetting=ADAPTIVE_FORGETTING,
            adaptive_R_floor=ADAPTIVE_R_FLOOR,
            adaptive_R_ceiling=ADAPTIVE_R_CEILING,
        )
        imu_ev    = [(r[0], 0, r) for r in imu]
        vis_ev    = [(r[0], 1, r) for r in vision]
        evs       = sorted(imu_ev + vis_ev, key=lambda e: e[0])
        last_t    = None
        r_times:  list[float] = []
        r_vals_x: list[float] = []
        r_vals_y: list[float] = []
        for ev_t, ev_type, row in evs:
            if ev_type == 0:
                if last_t is not None:
                    dt = ev_t - last_t
                    if 0 < dt <= 0.5:
                        ekf_trace.predict(row[3], row[1], row[2], dt)
                last_t = ev_t
            else:
                x_m, y_m = row[1], row[2]
                if not ekf_trace.initialized:
                    ekf_trace.initialize(x_m, y_m)
                else:
                    ekf_trace.update(np.array([x_m, y_m]))
                    rd = ekf_trace.R_diag
                    r_times.append(ev_t - t0_ref)
                    r_vals_x.append(rd[0] * 1e4)
                    r_vals_y.append(rd[1] * 1e4)

        if r_times:
            ax.plot(r_times, r_vals_x, 'r-',  lw=1.2, label='R_x')
            ax.plot(r_times, r_vals_y, 'b--', lw=1.2, label='R_y')
            ax.axhline(R_DIAG_FIXED[0] * 1e4, color='gray', ls=':', lw=1,
                       label=f'Fixed R = {R_DIAG_FIXED[0]*1e4:.2f}×10⁻⁴')
            ax.axhline(ADAPTIVE_R_FLOOR * 1e4, color='green', ls=':', lw=0.8,
                       label=f'Floor = {ADAPTIVE_R_FLOOR*1e4:.2f}×10⁻⁴')
            ax.axhline(ADAPTIVE_R_CEILING * 1e4, color='orange', ls=':', lw=0.8,
                       label=f'Ceiling = {ADAPTIVE_R_CEILING*1e4:.1f}×10⁻⁴')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('R diagonal (×10⁻⁴ m²)')
    ax.set_title('Adaptive R evolution', fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(True, linestyle=':', alpha=0.5)

    fig.suptitle('EKF Tuning: Fixed-R vs Adaptive-R (IAE)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = f'{BAG_PATH}/replay_comparison.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nPlot saved: {out}')


if __name__ == '__main__':
    main()
