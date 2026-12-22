"""
analyze_step7_bag.py — compute RMSE of /robot/pose_estimate and
/robot/pose_fused against Gazebo world-frame ground truth.

Ground truth source (in priority order):
  1. /ground_truth/tf  (tf2_msgs/TFMessage from /world/empty_room/dynamic_pose/info)
     — world-frame poses of all dynamic entities; robot is child_frame_id "ackermann_robot"
  2. /odom  (nav_msgs/Odometry — fallback, drifts significantly with Ackermann kinematics)

Usage (system Python with ROS sourced):
  source ~/ros2_ws/install/setup.bash
  python3 localization/scripts/analyze_step7_bag.py
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
BAG_PATH = str(ROOT / 'step7_test')

try:
    from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from tf2_msgs.msg import TFMessage
except ImportError as e:
    sys.exit(f'Import error: {e}\nRun with: source ~/ros2_ws/install/setup.bash && python3 ...')


_ROBOT_FRAME = 'ackermann_robot'   # child_frame_id in /ground_truth/tf


def read_bag():
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=BAG_PATH, storage_id='mcap'),
        ConverterOptions('', ''),
    )

    type_map = {
        '/ground_truth/tf':    TFMessage,
        '/odom':               Odometry,
        '/robot/pose_estimate': PoseWithCovarianceStamped,
        '/robot/pose_fused':   PoseWithCovarianceStamped,
    }
    rows = {k: [] for k in type_map}
    tf_frames_seen = set()

    while reader.has_next():
        topic, raw, ts_ns = reader.read_next()
        if topic not in type_map:
            continue
        msg = deserialize_message(raw, type_map[topic])
        t = ts_ns * 1e-9

        if topic == '/ground_truth/tf':
            # The first transform in each Pose_V is the model's world-frame pose;
            # remaining entries are local-frame link poses (constant offsets).
            if msg.transforms:
                p = msg.transforms[0].transform.translation
                rows[topic].append((t, p.x, p.y))
        elif topic == '/odom':
            rows[topic].append((t, msg.pose.pose.position.x, msg.pose.pose.position.y))
        else:
            rows[topic].append((t, msg.pose.pose.position.x, msg.pose.pose.position.y))

    if tf_frames_seen and not rows['/ground_truth/tf']:
        print(f'  NOTE: /ground_truth/tf frames seen: {sorted(tf_frames_seen)}')
        print(f'  Robot frame "{_ROBOT_FRAME}" not found — check frame name above.')

    def sa(lst):
        a = np.array(lst)
        return a[a[:, 0].argsort()]

    return {k: sa(v) for k, v in rows.items() if v}


def _pick_gt(data):
    """Return (array, label) for best available ground truth."""
    if '/ground_truth/tf' in data:
        return data['/ground_truth/tf'], 'Gazebo world frame (/ground_truth/tf)'
    if '/odom' in data:
        return data['/odom'], 'Odometry /odom (may drift)'
    return None, None


def main():
    print('Reading bag...')
    data = read_bag()

    gt, gt_label = _pick_gt(data)
    if gt is None:
        sys.exit('ERROR: no ground truth found in bag.\n'
                 'Re-record with the updated sim (gz_bridge.yaml rebuilt) and:\n'
                 '  ros2 bag record /ground_truth/tf /robot/pose_estimate '
                 '/robot/pose_fused /imu/data /odom -o step7_test')
    print(f'  Ground truth source : {gt_label}')

    if '/robot/pose_estimate' not in data or '/robot/pose_fused' not in data:
        sys.exit('ERROR: missing /robot/pose_estimate or /robot/pose_fused in bag.')

    vis   = data['/robot/pose_estimate']
    fused = data['/robot/pose_fused']

    print(f'  Ground truth        : {len(gt)} frames')
    print(f'  /pose_estimate      : {len(vis)} frames')
    print(f'  /pose_fused         : {len(fused)} frames')

    # Sanity check: did the robot actually move?
    gt_range = max(gt[:, 1].max() - gt[:, 1].min(),
                   gt[:, 2].max() - gt[:, 2].min())
    if gt_range < 0.05:
        print(f'\n  WARNING: ground truth range is only {gt_range*100:.1f} cm — '
              'robot may not have moved during recording.')

    # Common time window
    t0 = max(gt[0, 0], vis[0, 0], fused[0, 0])
    t1 = min(gt[-1, 0], vis[-1, 0], fused[-1, 0])
    print(f'  Overlap             : {t1 - t0:.1f} s')

    mask  = (gt[:, 0] >= t0) & (gt[:, 0] <= t1)
    ref_t = gt[mask, 0]
    gt_x  = gt[mask, 1];  gt_y = gt[mask, 2]

    vis_x   = np.interp(ref_t, vis[:, 0],   vis[:, 1])
    vis_y   = np.interp(ref_t, vis[:, 0],   vis[:, 2])
    fused_x = np.interp(ref_t, fused[:, 0], fused[:, 1])
    fused_y = np.interp(ref_t, fused[:, 0], fused[:, 2])

    def rmse(px, py): return np.sqrt(np.mean((px - gt_x)**2 + (py - gt_y)**2)) * 100
    def mae(px, py):  return np.mean(np.sqrt((px - gt_x)**2 + (py - gt_y)**2)) * 100

    vr = rmse(vis_x, vis_y);   vm = mae(vis_x, vis_y)
    fr = rmse(fused_x, fused_y); fm = mae(fused_x, fused_y)

    print()
    print('─' * 50)
    print(f'{"Method":<20} {"RMSE (cm)":>10} {"MAE (cm)":>10}')
    print('─' * 50)
    print(f'{"Vision only":<20} {vr:>10.2f} {vm:>10.2f}')
    print(f'{"EKF fused":<20} {fr:>10.2f} {fm:>10.2f}')
    print('─' * 50)
    print(f'EKF improvement: {(vr - fr) / vr * 100:+.1f}%')

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.plot(gt_x, gt_y, 'k-', lw=2, label=f'Ground truth ({gt_label})')
    ax1.plot(vis_x, vis_y, 'b--', lw=1, alpha=0.7, label=f'Vision only ({vr:.1f} cm)')
    ax1.plot(fused_x, fused_y, 'r-', lw=1.2, label=f'EKF fused ({fr:.1f} cm)')
    ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)')
    ax1.set_title('Trajectory', fontweight='bold')
    ax1.legend(fontsize=8); ax1.set_aspect('equal')
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)

    t_rel = ref_t - ref_t[0]
    ax2.plot(t_rel, np.sqrt((vis_x - gt_x)**2 + (vis_y - gt_y)**2) * 100,
             'b--', lw=1, alpha=0.8, label=f'Vision only  RMSE={vr:.1f} cm')
    ax2.plot(t_rel, np.sqrt((fused_x - gt_x)**2 + (fused_y - gt_y)**2) * 100,
             'r-',  lw=1, label=f'EKF fused    RMSE={fr:.1f} cm')
    ax2.set_xlabel('Time (s)'); ax2.set_ylabel('Error (cm)')
    ax2.set_title('Position error vs time', fontweight='bold')
    ax2.legend(fontsize=8)
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

    fig.suptitle('Step 7 — EKF Sensor Fusion: Live Drive Test', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = f'{BAG_PATH}/step7_analysis.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nPlot saved: {out}')


if __name__ == '__main__':
    main()
