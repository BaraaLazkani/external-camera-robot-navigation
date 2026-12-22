# RUN.md — How to start the full pipeline

Open five terminals. Run each block in order. Wait for each step to be ready before starting the next.

---

## Terminal 1 — Simulation

Start first. Wait for the Gazebo window to fully open before proceeding.

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch ackermann_gazebo sim.launch.py world:=empty_room
```

---

## Terminal 2 — Triangulation node

Start after Gazebo is open.

```bash
source ~/ros2_ws/install/setup.bash
ros2 run camera_system triangulation_node
```

Wait for: `Triangulation node ready.`

---

## Terminal 3 — EKF node

Start after Terminal 2 is ready.

```bash
source ~/ros2_ws/install/setup.bash
ros2 run ekf_fusion ekf_node --ros-args --params-file ~/ros2_ws/src/ekf_fusion/config/ekf_params.yaml
```

Wait for: `EKF initialised at (X, Y) m`

---

## Terminal 4 — Sanity check (before recording)

After starting teleop (Terminal 5 below), verify the robot actually moves in Gazebo,
then run this in a spare terminal to confirm ground truth is changing:

```bash
source ~/ros2_ws/install/setup.bash
ros2 topic echo /ground_truth/pose --once
```

You should see `position.x` and `position.y` change as you drive. If they stay at 0.0 the robot is not moving — do not record yet.

---

## Terminal 4 — Bag recording

Start **after** confirming the robot moves. Keep running until done.

```bash
source ~/ros2_ws/install/setup.bash
cd ~/ros2_ws
ros2 bag record /ground_truth/tf /robot/pose_estimate /robot/pose_fused /imu/data /odom -o step7_test
```

---

## Terminal 5 — Teleop

Drive ~60 s. Stay inside the green border in Gazebo.

```bash
source ~/ros2_ws/install/setup.bash
ros2 run ackermann_teleop keyboard_teleop
```

**Controls:** `W` forward · `S` backward · `A` steer left · `D` steer right · `Space` stop

> **Confirm the robot is moving** in the Gazebo window before starting the bag recording.

---

## Stopping (localization only)

Ctrl-C in this order: **Terminal 5 → Terminal 4 → Terminal 3 → Terminal 2 → Terminal 1**

Always Ctrl-C — do not close terminals directly, or the robot will keep moving on the next launch.

---

## After recording — analyse the bag

```bash
source ~/ros2_ws/install/setup.bash
python3 localization/scripts/analyze_step7_bag.py
```

Output: `step7_test/step7_analysis.png`

---

# Navigation Mission (Steps 9–12)

Run Terminals 1–3 above (Gazebo + triangulation + EKF) first, then add:

## Terminal 4 — Navigation stack

Start after EKF prints `EKF initialised at (X, Y) m`.

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch pipeline navigation.launch.py
```

This brings up four nodes at once:
- `occupancy_grid_node` — publishes the inflated map on `/map`
- `planner_node` — runs A* (Theta*) and publishes the smooth path on `/plan`
- `controller_node` — Pure Pursuit at 20 Hz → `/cmd_ackermann`
- `mission_node` — triggers the initial plan and monitors `/goal_reached`

Wait for:
```
[occupancy_grid_node] Published /map (160×160 ...)
[planner_node] Plan: planner=astar ...
[controller_node] New plan received: N waypoints
```

The robot will start moving toward the goal automatically once the plan is published.

---

## Choosing planner / controller / goal

All three are launch arguments — override any of them:

```bash
# Different planner
ros2 launch pipeline navigation.launch.py planner:=rrt_star

# Different controller
ros2 launch pipeline navigation.launch.py controller:=stanley

# Different goal (world-frame metres)
ros2 launch pipeline navigation.launch.py goal_x:=3.0 goal_y:=-2.0

# All at once
ros2 launch pipeline navigation.launch.py \
    planner:=dstar_lite controller:=stanley goal_x:=2.0 goal_y:=2.0
```

Available planners: `astar` (default) · `dijkstra` · `rrt` · `rrt_star` · `potential_field` · `dstar_lite`

Available controllers: `pure_pursuit` (default) · `stanley`

---

## Trigger a replan at any time

```bash
source ~/ros2_ws/install/setup.bash
ros2 topic pub /replan std_msgs/msg/Empty "{}" --once
```

---

## Stopping the full mission

Ctrl-C in order: **Terminal 4 (nav) → Terminal 3 (EKF) → Terminal 2 (triangulation) → Terminal 1 (Gazebo)**

---

## Annotated video recording

Records three annotated MP4 videos (one per camera) while the robot navigates.
Each frame shows the CNN centroid prediction (green circle), EKF projected position
(red dot), and real-time mean CTE in a header bar.

### Recommended demo: RRT* + Stanley, obs1_ne scenario

The benchmark scenario where obs1 at (1.0, 0.8) blocks the direct path to (2.0, 1.5)
is the most visually interesting — RRT* has to build a tree around the obstacle and
Stanley executes smooth curves. Use 5 terminals:

**Terminals 1–3** — same as always (Gazebo, triangulation, EKF)

**Terminal 4 — Navigation with RRT* + Stanley:**
```bash
source ~/ros2_ws/install/setup.bash
ros2 launch pipeline navigation.launch.py \
    planner:=rrt_star controller:=stanley goal_x:=2.0 goal_y:=1.5
```

**Terminal 5 — Video recorder:**
```bash
source ~/ros2_ws/install/setup.bash
ros2 run pipeline video_recorder_node \
    --ros-args -p label:="RRT* + Stanley"
```

Wait for: `Recording → .../docs/videos/<timestamp>_cam*.mp4`

The recorder stops automatically when `/goal_reached` is published. Videos are saved to:
```
~/ros2_ws/docs/videos/<YYYYMMDD_HHMMSS>_cam1.mp4
~/ros2_ws/docs/videos/<YYYYMMDD_HHMMSS>_cam2.mp4
~/ros2_ws/docs/videos/<YYYYMMDD_HHMMSS>_cam3.mp4
```

Ctrl-C also stops the recorder safely and flushes the files.

### Annotations explained
| Marker | Colour | Meaning |
|--------|--------|---------|
| Circle + crosshair | Green | CNN centroid (u,v) predicted by Learnable Triangulation backbone |
| Filled circle + white crosshair | Red | EKF fused world position projected through camera P matrix |
| Header line 1 | Yellow | Camera name and planner/controller label |
| Header line 2 | White | Mean CTE, instantaneous CTE, EKF world (x, y) |

---

## Offline planner benchmark (no sim needed)

```bash
source ~/ros2_ws/install/setup.bash
python3 -m path_planning.benchmark.run_planner_benchmark
```

Output: `path_planning/runs/<timestamp>_benchmark/` with `results.csv`, `summary.txt`, and two PNG plots.

---

## Cleanup — kill any leftover nodes

```bash
pkill -f "ros2 run"; pkill -f "ros2 launch"
pkill -f "triangulation_node"; pkill -f "ekf_node"
pkill -f "planner_node"; pkill -f "controller_node"; pkill -f "occupancy_grid_node"
```

---

# Video Recording — RRT* + Stanley Demo

Run Terminals 1–3 first (Gazebo → triangulation → EKF), then:

## Terminal 4 — Navigation stack (RRT* + Stanley, obs1_ne scenario)

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch pipeline navigation.launch.py \
    planner:=rrt_star controller:=stanley goal_x:=2.0 goal_y:=1.5
```

Wait for the robot to start moving (you will see `New plan received` in the terminal).

## Terminal 5 — Video recorder

```bash
source ~/ros2_ws/install/setup.bash
ros2 run pipeline video_recorder_node \
    --ros-args -p label:="RRT* + Stanley"
```

Wait for: `Recording → .../docs/videos/<timestamp>_cam*.mp4`

Recording stops automatically when the robot reaches the goal. Three files are written:

```
~/ros2_ws/docs/videos/<YYYYMMDD_HHMMSS>_cam1.mp4
~/ros2_ws/docs/videos/<YYYYMMDD_HHMMSS>_cam2.mp4
~/ros2_ws/docs/videos/<YYYYMMDD_HHMMSS>_cam3.mp4
```

Ctrl-C in Terminal 5 also stops the recorder safely and flushes the files.
