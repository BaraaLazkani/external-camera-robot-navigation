#!/usr/bin/env python3
"""
pipeline/benchmark/run_nav_benchmark.py

Live Gazebo navigation benchmark — 6 planners × 2 controllers × 3 hard scenarios.

Each scenario's straight-line path is blocked by one of the 3 known obstacles,
forcing every planner to find a real detour.

Prerequisites (run in separate terminals before starting this script):
    T1: ros2 launch ackermann_gazebo sim.launch.py world:=empty_room
    T2: ros2 launch ekf_fusion fusion.launch.py

Usage:
    source ~/ros2_ws/install/setup.bash
    cd ~/ros2_ws
    python3 -m pipeline.benchmark.run_nav_benchmark

Robot is teleported back to the spawn position between trials via gz service.

Metrics collected per trial (all standard in mobile-robot path-following literature):
    success        — did the robot reach goal within tolerance?
    time_s         — wall-clock seconds from plan receipt to goal reached
    mean_cte_cm    — mean cross-track error vs planned path [cm]  (Coulter 1992)
    max_cte_cm     — worst-case cross-track error [cm]
    rms_cte_cm     — RMS cross-track error [cm]
    path_ratio     — actual distance travelled / planned path length (1.0 = perfect)
    steer_rate     — mean |Δsteering| per second [rad/s]  (lower = smoother)
    min_clr_cm     — minimum distance to any obstacle during execution [cm]

Output: pipeline/runs/<timestamp>_nav_benchmark/
    results.csv       — one row per trial
    summary.txt       — ranked table + "excels at" breakdown
    trajectories.png  — actual robot tracks overlaid on obstacle map
"""

import sys, os, math, time, csv, threading, subprocess, datetime, signal
import numpy as np

from pipeline import gz_markers

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Path
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool
from builtin_interfaces.msg import Time as RosTime

# ── Test matrix ───────────────────────────────────────────────────────────────

PLANNERS    = ['astar', 'dijkstra', 'rrt', 'rrt_star', 'potential_field', 'dstar_lite']
CONTROLLERS = ['pure_pursuit', 'stanley']

# Hard scenarios — direct path from spawn (0,0) is blocked by the named obstacle.
# Obstacles moved close to origin so goals stay inside the visible area.
# spawn_yaw points the robot directly toward the goal, obstacle squarely in the way.
SCENARIOS = [
    # obs1 at (1.0, 0.8): blocks path from origin to (2.0, 1.5); robot faces ~37°
    {'name': 'obs1_ne', 'goal_x':  2.0, 'goal_y':  1.5, 'spawn_yaw': math.radians(37)},
    # obs2 at (-1.0, 0.8): blocks path from origin to (-2.0, 1.5); robot faces ~143°
    {'name': 'obs2_nw', 'goal_x': -2.0, 'goal_y':  1.5, 'spawn_yaw': math.radians(143)},
    # obs3 at (0.3, -1.2): blocks path from origin to (0.5, -2.0); robot faces ~-76°
    {'name': 'obs3_s',  'goal_x':  0.5, 'goal_y': -2.0, 'spawn_yaw': math.radians(-76)},
]

# For clearance METRIC: distance to inflated boundary (planning margin)
_OBS_SAFE = [(1.0,  0.8, 0.4/2 + 0.20),
             (-1.0, 0.8, 0.4/2 + 0.20),
             (0.3, -1.2, 0.4/2 + 0.20)]

# For collision ABORT: distance to physical obstacle surface only
# Robot may legally pass through the inflation zone — abort only on actual contact
_OBS_PHYS = [(1.0,  0.8, 0.4/2),
             (-1.0, 0.8, 0.4/2),
             (0.3, -1.2, 0.4/2)]

# Robot spawn position (teleported here before each trial)
SPAWN_X, SPAWN_Y = 0.0, 0.0

TIMEOUT_S       = 100.0   # seconds per trial before declaring failure
GOAL_TOL        = 0.30    # metres — should match controller's goal_tol param
COLLISION_CM    = 5.0     # abort when signed clearance of the robot CENTRE to the
                          # PHYSICAL obstacle surface drops below +5 cm
                          # (positive = outside, negative = inside the box).
                          # The robot is 25 cm wide, so its centre cannot legally be
                          # closer than ~12 cm to a surface — centre within 5 cm means
                          # the body is in contact. Observed stuck pose was at 3.9 cm.
OOB_X           = 3.2     # abort if |x| exceeds this [m]
OOB_Y_NEG       = -3.0    # abort if y goes below this [m]   (visible area is shallower up top)
OOB_Y_POS       =  2.8    # abort if y goes above this [m]



# ── Geometry helpers ──────────────────────────────────────────────────────────

def _cte(px, py, path_xy):
    """Perpendicular distance from (px,py) to the nearest segment in path_xy."""
    best = float('inf')
    for i in range(len(path_xy) - 1):
        x0, y0 = path_xy[i]
        x1, y1 = path_xy[i + 1]
        dx, dy = x1 - x0, y1 - y0
        ll = dx * dx + dy * dy
        if ll < 1e-9:
            continue
        t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / ll))
        cx, cy = x0 + t * dx, y0 + t * dy
        best = min(best, math.hypot(px - cx, py - cy))
    return best if best < float('inf') else 0.0


def _clearance(px, py, obs=None):
    """Signed clearance from (px,py) to the nearest obstacle boundary (cm).
    Positive = outside, negative = inside the obstacle box.
    Uses _OBS_SAFE (inflated) for the metric, _OBS_PHYS for abort checks."""
    if obs is None:
        obs = _OBS_SAFE
    best = float('inf')
    for ox, oy, r in obs:
        adx = abs(px - ox)
        ady = abs(py - oy)
        if adx < r and ady < r:
            # Inside the box: return negative penetration depth
            pen = min(r - adx, r - ady)
            best = min(best, -pen)
        else:
            outside = math.hypot(max(0.0, adx - r), max(0.0, ady - r))
            best = min(best, outside)
    return best * 100.0    # metres → cm


def _path_len(pts):
    return sum(math.hypot(pts[i+1][0]-pts[i][0], pts[i+1][1]-pts[i][1])
               for i in range(len(pts) - 1))


# ── Metrics computation ───────────────────────────────────────────────────────

def compute_metrics(trial):
    """Compute all 8 metrics from one trial's collected data."""
    poses   = trial['poses']       # [(t, x, y), ...]
    plan    = trial['plan']        # [(x, y), ...]
    steers  = trial['steers']      # [(t, angle), ...]
    success = trial['success']
    reason  = trial.get('fail_reason', 'success' if success else 'timeout')

    nan = float('nan')
    base = {'success': success, 'fail_reason': reason}

    if not success or not poses or not plan:
        return {**base, 'time_s': nan, 'mean_cte_cm': nan, 'max_cte_cm': nan,
                'rms_cte_cm': nan, 'path_ratio': nan, 'steer_rate': nan,
                'min_clr_cm': nan}

    time_s = trial['end_t'] - trial['start_t']

    pose_xy = [(p[1], p[2]) for p in poses]
    ctes = np.array([_cte(x, y, plan) for x, y in pose_xy]) * 100.0  # cm
    clrs = np.array([_clearance(x, y) for x, y in pose_xy])           # cm

    actual_len  = _path_len(pose_xy)
    planned_len = _path_len(plan)
    path_ratio  = actual_len / planned_len if planned_len > 1e-3 else nan

    # Steering smoothness: mean absolute rate of change [rad/s]
    steer_rate = nan
    if len(steers) > 2:
        rates = []
        for i in range(1, len(steers)):
            dt = steers[i][0] - steers[i-1][0]
            if dt > 5e-3:
                rates.append(abs(steers[i][1] - steers[i-1][1]) / dt)
        steer_rate = float(np.mean(rates)) if rates else nan

    return {
        'success':     success,
        'fail_reason': reason,
        'time_s':      round(time_s, 1),
        'mean_cte_cm': round(float(np.mean(ctes)), 2),
        'max_cte_cm':  round(float(np.max(ctes)),  2),
        'rms_cte_cm':  round(float(np.sqrt(np.mean(ctes**2))), 2),
        'path_ratio':  round(path_ratio, 3),
        'steer_rate':  round(steer_rate, 4),
        'min_clr_cm':  round(float(np.min(clrs)), 1),
    }


# ── ROS subscriber node ───────────────────────────────────────────────────────

class BenchmarkNode(Node):

    def __init__(self):
        super().__init__('nav_benchmark_node')

        # Match planner_node's publisher QoS: RELIABLE + VOLATILE (not latched)
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(PoseWithCovarianceStamped,
                                 '/robot/pose_fused', self._pose_cb, reliable_qos)
        self.create_subscription(Path, '/plan', self._plan_cb, reliable_qos)
        self.create_subscription(AckermannDriveStamped,
                                 '/cmd_ackermann', self._cmd_cb, reliable_qos)
        self.create_subscription(Bool, '/goal_reached', self._goal_cb, 10)

        self._reset_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/robot/reset_pose', reliable_qos)

        self._lock = threading.Lock()
        self._latest_pose = None
        self._reset()

    def _reset(self):
        with self._lock:
            self._poses       = []
            self._plan        = []
            self._steers      = []
            self._done        = False
            self._start_t     = None
            self._end_t       = None
            self._plan_locked = False
            self._fail_reason = 'timeout'   # overwritten on success or early abort

    def _abort(self, reason: str) -> None:
        """Mark trial as done-with-failure; must be called with lock held."""
        if not self._done:
            self._done        = True
            self._end_t       = time.time()
            self._fail_reason = reason

    def _pose_cb(self, msg):
        with self._lock:
            p = msg.pose.pose.position
            self._latest_pose = (p.x, p.y)
            if self._start_t is None:
                return
            # ── Immediate abort checks ────────────────────────────────
            if _clearance(p.x, p.y, _OBS_PHYS) < COLLISION_CM:
                self._abort('collision')
                return
            if (abs(p.x) > OOB_X or p.y < OOB_Y_NEG or p.y > OOB_Y_POS):
                self._abort('out_of_bounds')
                return
            # ──────────────────────────────────────────────────────────
            if not self._done:
                self._poses.append((time.time(), p.x, p.y))

    def _plan_cb(self, msg):
        with self._lock:
            if not self._plan_locked:
                pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
                self._plan        = pts
                self._plan_locked = True
            if self._start_t is None:
                self._start_t = time.time()
        # NOTE: path-dot markers are intentionally NOT spawned here.
        # The 25 emissive cylinders appear inside the camera FOV and corrupt
        # the localization CNN (trained only on clean empty-room images),
        # causing garbage /robot/pose_estimate and EKF divergence. They also
        # took 30-90 s to spawn (50 sequential gz service calls), arriving
        # ~2 trials late. Start/goal markers (2 cylinders, present before
        # trial 1) are kept — they were verified harmless.
        # To re-enable for a visualization-only run:
        #     gz_markers.spawn_path_async(pts)

    def _cmd_cb(self, msg):
        with self._lock:
            if self._start_t is None or self._done:
                return
            # Use the message header stamp, not wall-clock receive time —
            # DDS delivery jitter would otherwise alias into the
            # steering-smoothness metric.
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self._steers.append((t, msg.drive.steering_angle))

    def _goal_cb(self, msg):
        with self._lock:
            if msg.data and not self._done:
                self._done        = True
                self._end_t       = time.time()
                self._fail_reason = 'success'

    def reset_ekf(self, x, y, yaw=0.0):
        """Publish a hard EKF reset to (x, y, yaw)."""
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'world'
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = 0.15
        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self._reset_pub.publish(msg)

    def wait_for_spawn(self, x, y, tol=0.4, timeout=15.0):
        """Block until EKF-fused pose is within tol metres of (x, y).
        Returns True on convergence, False on timeout."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if self._latest_pose is not None:
                    px, py = self._latest_pose
                    if math.hypot(px - x, py - y) < tol:
                        return True
            time.sleep(0.1)
        return False

    def wait_for_trial(self, timeout=TIMEOUT_S):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if self._done:
                    return self._fail_reason == 'success'
            time.sleep(0.05)
        # Timeout: mark the trial done so the callbacks stop appending poses
        # and steering samples (would pollute the metrics otherwise).
        with self._lock:
            self._done = True
            if self._end_t is None:
                self._end_t = time.time()
        return False

    def get_trial_data(self, success):
        with self._lock:
            return {
                'poses':       list(self._poses),
                'plan':        list(self._plan),
                'steers':      list(self._steers),
                'start_t':     self._start_t or time.time(),
                'end_t':       self._end_t   or time.time(),
                'success':     success,
                'fail_reason': self._fail_reason,
            }


# ── Gazebo teleport ───────────────────────────────────────────────────────────

def teleport_robot(x, y, yaw=0.0):
    """Move robot to (x, y, yaw) in Gazebo via gz service. Returns True on success."""
    sz = math.sin(yaw / 2.0)
    cz = math.cos(yaw / 2.0)
    req = (f'name: "ackermann_robot" '
           f'position {{ x: {x} y: {y} z: 0.05 }} '
           f'orientation {{ x: 0.0 y: 0.0 z: {sz:.6f} w: {cz:.6f} }}')
    try:
        result = subprocess.run(
            ['gz', 'service', '-s', '/world/empty_room/set_pose',
             '--reqtype', 'gz.msgs.Pose',
             '--reptype', 'gz.msgs.Boolean',
             '--timeout', '3000',
             '--req', req],
            timeout=6, capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f'\n  [teleport FAIL rc={result.returncode}] {result.stderr.strip()}',
                  flush=True)
            return False
        if 'data: false' in result.stdout:
            print(f'\n  [teleport FAIL: Gazebo returned false]', flush=True)
            return False
        return True
    except Exception as exc:
        print(f'\n  [teleport ERROR] {exc}', flush=True)
        return False


# ── Trial runner ──────────────────────────────────────────────────────────────

def run_trial(node, planner, controller, goal_x, goal_y, log_path=None):
    """Launch nav stack, collect data, return metrics dict and trajectory."""
    node._reset()

    log_fh = open(log_path, 'w') if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(
        ['ros2', 'launch', 'pipeline', 'navigation.launch.py',
         f'planner:={planner}',
         f'controller:={controller}',
         f'goal_x:={goal_x}',
         f'goal_y:={goal_y}'],
        stdout=log_fh,
        stderr=log_fh,
        preexec_fn=os.setsid,   # process group so we can kill all children
    )

    try:
        success = node.wait_for_trial(TIMEOUT_S)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=8)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        if log_path and log_fh not in (subprocess.DEVNULL, None):
            log_fh.close()

    data    = node.get_trial_data(success)
    metrics = compute_metrics(data)
    traj    = [(p[1], p[2]) for p in data['poses']]
    return metrics, traj


# ── Output ────────────────────────────────────────────────────────────────────

def make_output_dir():
    tag = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    path = os.path.join('pipeline', 'runs', f'{tag}_nav_benchmark')
    os.makedirs(path, exist_ok=True)
    return path


def save_csv(results, out_dir):
    if not results:
        return
    path = os.path.join(out_dir, 'results.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f'CSV  → {path}')


def save_summary(results, out_dir):
    nan = float('nan')

    # Average metrics across scenarios for each (planner, controller) combo
    combos = [(p, c) for p in PLANNERS for c in CONTROLLERS]

    def avg(rows, key):
        vals = [r[key] for r in rows
                if r['success'] and not (isinstance(r[key], float) and math.isnan(r[key]))]
        return float(np.mean(vals)) if vals else nan

    summary = {}
    for p, c in combos:
        rows = [r for r in results if r['planner'] == p and r['controller'] == c]
        n_ok = sum(r['success'] for r in rows)
        summary[(p, c)] = {
            'success':     f'{n_ok}/{len(rows)}',
            'time_s':      avg(rows, 'time_s'),
            'mean_cte_cm': avg(rows, 'mean_cte_cm'),
            'max_cte_cm':  avg(rows, 'max_cte_cm'),
            'rms_cte_cm':  avg(rows, 'rms_cte_cm'),
            'path_ratio':  avg(rows, 'path_ratio'),
            'steer_rate':  avg(rows, 'steer_rate'),
            'min_clr_cm':  avg(rows, 'min_clr_cm'),
        }

    def f(v, dec=2):
        return f'{v:.{dec}f}' if not math.isnan(v) else 'n/a'

    lines = [
        'Navigation Benchmark — Live Gazebo Results',
        '=' * 95,
        '',
        'Metrics (averaged across all scenarios for each combination):',
        '',
        f"{'Planner':17} {'Controller':13} {'OK':5} {'Time(s)':8} "
        f"{'CTE mean':9} {'CTE max':8} {'CTE rms':8} "
        f"{'PathRatio':10} {'Steer(r/s)':11} {'Clr(cm)':8}",
        '-' * 95,
    ]

    for p, c in combos:
        s = summary[(p, c)]
        lines.append(
            f"{p:17} {c:13} {s['success']:5} {f(s['time_s'],1):8} "
            f"{f(s['mean_cte_cm']):9} {f(s['max_cte_cm']):8} {f(s['rms_cte_cm']):8} "
            f"{f(s['path_ratio'],3):10} {f(s['steer_rate'],4):11} {f(s['min_clr_cm'],1):8}"
        )

    # "Excels at" section
    RACES = [
        ('time_s',      'min', 'Fastest to goal'),
        ('mean_cte_cm', 'min', 'Most accurate (mean CTE)'),
        ('max_cte_cm',  'min', 'Most accurate (worst-case CTE)'),
        ('rms_cte_cm',  'min', 'Most accurate (RMS CTE)'),
        ('steer_rate',  'min', 'Smoothest steering'),
        ('min_clr_cm',  'max', 'Safest (max obstacle clearance)'),
        ('path_ratio',  'one', 'Most efficient (path ratio closest to 1.0)'),
    ]

    lines += ['', '', 'EXCELS AT (averaged across all scenarios):', '-' * 60]
    for metric, direction, label in RACES:
        vals = {k: summary[k][metric] for k in summary
                if not math.isnan(summary[k][metric])}
        if not vals:
            lines.append(f'  {label:35}: n/a')
            continue
        if direction == 'min':
            best = min(vals, key=vals.get)
        elif direction == 'max':
            best = max(vals, key=vals.get)
        else:   # closest to 1.0
            best = min(vals, key=lambda k: abs(vals[k] - 1.0))
        p, c = best
        lines.append(f'  {label:35}: {p} + {c}  ({f(vals[best])})')

    text = '\n'.join(lines)
    print()
    print(text)
    path = os.path.join(out_dir, 'summary.txt')
    with open(path, 'w') as fh:
        fh.write(text)
    print(f'\nSummary → {path}')


def save_trajectories(all_trajs, out_dir):
    """One subplot per scenario: obstacle map + all trajectories colour-coded by planner."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError:
        print('matplotlib not available — skipping trajectory plot')
        return

    n_sc = len(SCENARIOS)
    fig, axes = plt.subplots(1, n_sc, figsize=(7 * n_sc, 7))
    if n_sc == 1:
        axes = [axes]

    planner_colors = plt.cm.tab10(np.linspace(0, 1, len(PLANNERS)))
    ctrl_styles    = {'pure_pursuit': '-', 'stanley': '--'}

    for si, scenario in enumerate(SCENARIOS):
        ax = axes[si]
        ax.set_title(f"Scenario: {scenario['name']}\ngoal=({scenario['goal_x']},{scenario['goal_y']})",
                     fontsize=10)
        ax.set_xlim(-4.2, 4.2); ax.set_ylim(-4.2, 4.2)
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')

        # Draw inflated obstacles
        for ox, oy, r in _OBS_SAFE:
            rect = patches.Rectangle((ox-r, oy-r), 2*r, 2*r,
                                      linewidth=1, edgecolor='gray',
                                      facecolor='lightgray', alpha=0.5)
            ax.add_patch(rect)

        # Spawn and goal
        ax.plot(SPAWN_X, SPAWN_Y, 'go', ms=10, label='spawn')
        ax.plot(scenario['goal_x'], scenario['goal_y'], 'r*', ms=14, label='goal')

        for pi, planner in enumerate(PLANNERS):
            for ctrl in CONTROLLERS:
                key = (si, planner, ctrl)
                if key not in all_trajs or len(all_trajs[key]) < 2:
                    continue
                traj = np.array(all_trajs[key])
                ax.plot(traj[:, 0], traj[:, 1],
                        color=planner_colors[pi],
                        linestyle=ctrl_styles[ctrl],
                        linewidth=1.4, alpha=0.8,
                        label=f'{planner}/{ctrl}' if si == 0 else None)

        if si == 0:
            ax.legend(loc='upper left', fontsize=6, ncol=2)

    fig.suptitle('Live Navigation Benchmark — Robot Trajectories', fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, 'trajectories.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'Plot → {path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    rclpy.init()
    node = BenchmarkNode()

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    out_dir  = make_output_dir()
    results  = []
    all_trajs = {}

    total = len(PLANNERS) * len(CONTROLLERS) * len(SCENARIOS)
    done  = 0

    print(f'\nNavigation benchmark: {len(PLANNERS)} planners × '
          f'{len(CONTROLLERS)} controllers × {len(SCENARIOS)} scenarios = {total} trials')
    print(f'Timeout per trial: {TIMEOUT_S:.0f} s  |  Output: {out_dir}')
    print('─' * 70)

    # Remove any leftover markers (esp. path dots) from a previous run BEFORE
    # the first trial — stale emissive cylinders in the camera FOV corrupt the
    # localization CNN from trial 1. Synchronous on purpose: must finish
    # before the cameras are trusted.
    print('Clearing leftover Gazebo markers from previous runs ... ',
          end='', flush=True)
    gz_markers.clear_all()
    print('done')

    try:
        for si, scenario in enumerate(SCENARIOS):
            gx, gy = scenario['goal_x'], scenario['goal_y']
            syaw   = scenario.get('spawn_yaw', 0.0)
            print(f'\n── Scenario {si+1}/{len(SCENARIOS)}: {scenario["name"]}  '
                  f'goal=({gx},{gy}) ──')

            # Spawn start (red) and goal (green) cylinders once per scenario
            gz_markers.spawn_start_goal_async((SPAWN_X, SPAWN_Y), (gx, gy))

            for planner in PLANNERS:
                for controller in CONTROLLERS:
                    done += 1
                    print(f'  [{done:2d}/{total}] {planner:18} + {controller:12} ... ',
                          end='', flush=True)

                    # Teleport + EKF reset, retry up to 3× until EKF converges
                    converged = False
                    for attempt in range(3):
                        teleport_robot(SPAWN_X, SPAWN_Y, syaw)
                        time.sleep(0.5)
                        node.reset_ekf(SPAWN_X, SPAWN_Y, syaw)
                        time.sleep(0.3)
                        if node.wait_for_spawn(SPAWN_X, SPAWN_Y, tol=0.3, timeout=10.0):
                            converged = True
                            break
                        print(f'[retry {attempt+1}] ', end='', flush=True)

                    if not converged:
                        print('✗ SPAWN_FAIL — skipping')
                        results.append({
                            'scenario': scenario['name'], 'goal_x': gx, 'goal_y': gy,
                            'planner': planner, 'controller': controller,
                            'success': False, 'fail_reason': 'spawn_failed',
                            **{k: float('nan') for k in
                               ['time_s','mean_cte_cm','max_cte_cm','rms_cte_cm',
                                'path_ratio','steer_rate','min_clr_cm']},
                        })
                        continue

                    log_path = os.path.join(out_dir, f'log_{si}_{planner}_{controller}.txt')
                    metrics, traj = run_trial(node, planner, controller, gx, gy,
                                             log_path=log_path)

                    all_trajs[(si, planner, controller)] = traj

                    row = {
                        'scenario':    scenario['name'],
                        'goal_x':      gx,
                        'goal_y':      gy,
                        'planner':     planner,
                        'controller':  controller,
                        **metrics,
                    }
                    results.append(row)

                    reason = metrics.get('fail_reason', '?')
                    if metrics['success']:
                        ok_str = '✓'
                    elif reason == 'collision':
                        ok_str = '✗ COLLISION'
                    elif reason == 'out_of_bounds':
                        ok_str = '✗ OOB'
                    else:
                        ok_str = f'✗ {reason.upper()}'

                    cte = metrics.get('mean_cte_cm', float('nan'))
                    t   = metrics.get('time_s',      float('nan'))
                    clr = metrics.get('min_clr_cm',  float('nan'))
                    cte_s = f'{cte:.1f}cm' if not math.isnan(cte) else 'n/a'
                    t_s   = f'{t:.0f}s'    if not math.isnan(t)   else 'n/a'
                    clr_s = f'{clr:.0f}cm' if not math.isnan(clr) else 'n/a'
                    print(f'{ok_str}  t={t_s}  CTE={cte_s}  clr={clr_s}')

                    time.sleep(2.0)   # brief pause for ROS cleanup

    except KeyboardInterrupt:
        print('\n\nInterrupted — saving partial results...')

    gz_markers.clear_all()
    save_csv(results, out_dir)
    save_summary(results, out_dir)
    save_trajectories(all_trajs, out_dir)

    executor.shutdown()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
