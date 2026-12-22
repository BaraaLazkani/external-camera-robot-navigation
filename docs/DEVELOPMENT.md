# Vision-Based External Localization for a Sensorless Ground Robot

**Team:** Baraa Lazkani · Humam Yehi · Modar Ibrahim

---

## What We Are Building

A fully autonomous ground robot that carries **no position sensors** — no GPS, no LiDAR, no onboard camera. Instead, three fixed external cameras mounted around an arena observe the robot at all times. A pipeline running on an external PC computes the robot's 3D position, fuses it with IMU data through an EKF, plans a path, and sends control commands back to the robot over the network.

The robot is an Ackermann-steering vehicle simulated in **Gazebo Harmonic** under **ROS 2 Jazzy Jalisco**. Everything — detection, localization, mapping, planning, control — is implemented from scratch in Python. No YOLO, no Nav2, no pre-built localization packages.

```
[External cameras] ──────────────────────────────────────────────┐
  cam1 /cam1/image_raw  640×480 30 Hz                            │
  cam2 /cam2/image_raw  640×480 30 Hz         ┌─────────────────┐│
  cam3 /cam3/image_raw  640×480 30 Hz         │  Detection CNN  ││
                                               │ (Learnable Tri.)││
[Projection matrices P1 P2 P3] ────────────── │  ONNX runtime   ││
                                               └────────┬────────┘│
                                                        │         │
                                                ┌───────▼──────┐  │
                                                │ Triangulation│  │
                                                │  NumPy DLT   │  │
                                                └───────┬──────┘  │
                                          ┌─────────────▼──────┐  │
[IMU /imu/data 100 Hz] ──────────────────►│   EKF Fusion       │  │
                                          │  adaptive R (IAE)  │  │
                                          │  pose 100 Hz fused │  │
                                          └─────────┬──────────┘  │
                                          ┌─────────▼──────────┐  │
                                          │   Path Planning    │  │
                                          │  A*/RRT/PF/D*Lite  │  │
                                          └─────────┬──────────┘  │
                                          ┌─────────▼──────────┐  │
                                          │    Controller      │  │
                                          │  Pure Pursuit /    │  │
                                          │  Stanley           │  │
                                          └─────────┬──────────┘  │
                                                    │ UDP / ZMQ   │
                                           [Robot: AckermannDrive]│
```

---

## Project Status

| Step | Description | Status |
|------|-------------|--------|
| 0 | Workspace & package skeleton | ✅ Done |
| 1 | Robot + world verification | ✅ Done |
| 2 | External camera setup (3 cameras) | ✅ Done |
| 3 | Projection matrix computation | ✅ Done |
| 4 | Dataset collection pipeline | ✅ Done |
| 5 | Robot detection CNN (RobotLocNet v2) | ✅ Done |
| 6 | 3D triangulation + deep learning methods | ✅ Done |
| 7 | EKF sensor fusion + adaptive R | ✅ Done |
| 8 | Obstacle detection CNN | ⏭ Skipped for now (obstacles known via config) |
| 9 | Occupancy grid | ✅ Done |
| 10 | Path planning (6 algorithms) | ✅ Done |
| 11 | Controllers | ✅ Done |
| 12 | Full pipeline integration | ✅ Done |
| 13 | Communication layer (Raspberry Pi sim) | ⬜ TODO |

---

## Directory Structure

```
ros2_ws/
│
├── src/                                        # ROS 2 packages
│   ├── ackermann_robot_description/            # Robot URDF (IMU only, no sensors)
│   ├── ackermann_gazebo/                       # World SDF + sim launch files
│   │   └── config/gz_bridge.yaml              # Topic bridges incl. /ground_truth/tf
│   ├── ackermann_teleop/                       # Keyboard teleop
│   ├── camera_system/camera_system/            # Camera bridge, projection matrices
│   │   ├── projection_matrix_builder.py
│   │   ├── dataset_collector.py                # Step 4 — CNN training data
│   │   ├── robot_detector.py                   # Step 5 — live CNN inference node
│   │   ├── triangulation_dataset_collector.py  # Step 6 — triangulation data
│   │   └── triangulation_node.py               # Step 7 — 3 cams → /robot/pose_estimate
│   ├── ekf_fusion/                             # Step 7 — EKF sensor fusion
│   │   ├── ekf_fusion/
│   │   │   ├── ekf.py                          # Pure-Python EKF6, adaptive R (IAE)
│   │   │   └── ekf_node.py                     # ROS 2 node: IMU + vision → fused pose
│   │   ├── config/ekf_params.yaml              # Q, R, gating, adaptive R params
│   │   └── launch/fusion.launch.py             # Launches triangulation_node + ekf_node
│   ├── detection/                              # (skeleton) Step 8 obstacle detection
│   ├── mapping/                                # Step 9 — occupancy grid
│   │   ├── mapping/
│   │   │   ├── occupancy_grid.py               # Pure-NumPy 160×160 grid, inflation
│   │   │   └── occupancy_grid_node.py          # Publishes /map (TRANSIENT_LOCAL)
│   │   └── config/map_params.yaml              # Arena bounds, resolution, obstacles
│   ├── path_planning/                          # Step 10 — 6 path planners
│   │   ├── path_planning/
│   │   │   ├── planners/
│   │   │   │   ├── astar.py                    # Theta* any-angle A*
│   │   │   │   ├── dijkstra.py                 # Uniform-cost Dijkstra
│   │   │   │   ├── rrt.py                      # RRT with goal bias
│   │   │   │   ├── rrt_star.py                 # RRT* with rewiring
│   │   │   │   ├── potential_field.py          # APF with local-minima escape
│   │   │   │   ├── dstar_lite.py               # D* Lite incremental replanner
│   │   │   │   ├── utils.py                    # LOS check, 8-connected neighbours
│   │   │   │   └── smoothing.py                # 4-stage pipeline: LOS→GD→B-spline→κ
│   │   │   ├── planner_node.py                 # /map + goal → /plan
│   │   │   └── benchmark/run_planner_benchmark.py
│   │   └── config/planner_params.yaml
│   ├── control/                                # Step 11 — 2 controllers
│   │   ├── control/
│   │   │   ├── controllers/
│   │   │   │   ├── pure_pursuit.py             # Rear-axle Pure Pursuit (Ackermann)
│   │   │   │   └── stanley.py                  # Front-axle Stanley controller
│   │   │   └── controller_node.py              # /plan + pose → /cmd_ackermann @ 20 Hz
│   │   └── config/controller_params.yaml
│   └── pipeline/                              # Step 12 — integration
│       ├── pipeline/mission_node.py            # Lifecycle + /replan trigger
│       └── launch/navigation.launch.py         # Full nav stack launch
│
├── data/
│   ├── robot_detection/                        # Step 4/5 — CNN training dataset
│   │   ├── images/{cam1,cam2,cam3}/            # 640×480 JPEG images per camera
│   │   └── annotations/{cam1,cam2,cam3}.json   # COCO-format bboxes
│   └── triangulation/                          # Step 6 — triangulation eval dataset
│       └── samples.json                        # 3930-sample eval (GT XYZ + CNN (u,v))
│
├── training/
│   ├── robot_detection/                        # Step 5 — robot detection CNN
│   │   ├── model.py                            # RobotLocNet v2 (8,831 params)
│   │   ├── train.py                            # Training loop
│   │   ├── config.yaml
│   │   └── checkpoints/best.pt
│   ├── regression/                             # Step 6 — MLP regression
│   │   ├── model.py                            # 3-layer MLP (25,859 params)
│   │   ├── train.py
│   │   ├── config.yaml
│   │   └── checkpoints/best.pt                 # 3.55 cm RMSE
│   └── deep_learning/                          # Step 6 — Learnable Triangulation
│       ├── model.py                            # Weight-shared CNN + soft-argmax + DLT
│       ├── train.py
│       ├── config.yaml
│       └── checkpoints/best.pt                 # 2.05 cm RMSE (with Z prior)
│
├── models/
│   ├── robot_detector.onnx                     # RobotLocNet v2 ONNX export
│   └── learnable_triangulation.onnx            # Backbone-only export (41 KB)
│
├── localization/                               # Triangulation methods + benchmark
│   ├── methods/
│   │   ├── dlt.py                              # Direct Linear Transform
│   │   ├── midpoint.py                         # Closest-point to N rays
│   │   ├── optimal.py                          # LM reprojection minimisation
│   │   ├── mlp.py                              # MLP regression wrapper
│   │   └── deep.py                             # Learnable Triangulation wrapper
│   ├── benchmark/
│   │   ├── metrics.py                          # 7 benchmark metrics
│   │   ├── run_benchmark.py                    # Classical + MLP benchmark
│   │   ├── run_deep_benchmark.py               # DeepCNN benchmark
│   │   └── plot_results.py                     # PNG chart generator
│   ├── scripts/
│   │   ├── run_detection.py                    # CNN → samples.json
│   │   ├── analyze_step7_bag.py                # Bag RMSE analysis + plot
│   │   └── replay_ekf_bag.py                   # Offline A/B: fixed-R vs adaptive-R EKF
│   └── runs/                                   # Versioned benchmark outputs
│
├── docs/
│   ├── 1/  2/  3/  4/  5/  6/                 # LaTeX reports (one per step)
│   └── 6/report.pdf                            # EKF + adaptive R report (latest)
│
└── RUN.md                                      # Full startup sequence for the pipeline
```

---

## Step-by-Step: What Was Done and Results

### Steps 0–3 — Environment, Robot, Cameras, Projection Matrices

The simulation runs in Gazebo Harmonic with ROS 2 Jazzy. The robot is an Ackermann-steering vehicle (0.40 × 0.25 × 0.10 m chassis, solid blue, IMU only). Three fixed external RGB cameras observe the arena from elevated positions.

| Camera | World position (m) | Distance to centre |
|--------|--------------------|--------------------|
| cam1   | (−3.5, 0.0, 2.5)  | 4.27 m |
| cam2   | (1.75, −3.0, 2.5) | 4.25 m |
| cam3   | (1.75, 3.0, 2.5)  | 4.25 m |

Each camera streams 640×480 images at 30 Hz. The 3×4 projection matrices P = K[R|t] are computed analytically from SDF geometry and saved to `src/camera_system/config/projection_matrices.yaml`.

---

### Step 4 — Dataset Collection

A ROS 2 node teleports the robot to random positions and captures synchronized frames from all 3 cameras with COCO-format bounding box annotations (1,392 images total).

---

### Step 5 — Robot Detection CNN (RobotLocNet v2)

Custom lightweight CNN: stem → 3× depthwise-separable blocks → Squeeze-and-Excitation → heatmap head → soft-argmax centroid.

| | v1 (direct regression) | v2 (heatmap) |
|---|---|---|
| Parameters | 56,624 | **8,831** |
| CX-MAE | 21.00 px | **2.92 px** |
| IoU | 0.136 | **0.619** |
| GPU inference | — | **0.48 ms / camera** |

---

### Step 6 — 3D Triangulation and Deep Learning (Complete)

Three classical methods + two learned methods, all sharing the interface `triangulate(uvs, Ps, z_prior=None) → (3,) XYZ`, benchmarked on 3,930 real positions with CNN-predicted (u,v).

**Benchmark results (3,930-sample real dataset):**

| Method | RMSE (cm) | MAE (cm) | Inference (ms) |
|--------|-----------|----------|----------------|
| DLT | 6.40 | 4.62 | 0.019 |
| Midpoint | 6.21 | 4.55 | 0.103 |
| Optimal/LM | 7.06 | 4.83 | 0.572 |
| MLP (25,859 params) | 3.55 | 2.26 | 0.052 |
| **Learnable Triangulation** (7,197 params) | **2.05** | **1.33** | 1.81 |

The Learnable Triangulation model (Iskakov et al. ICCV 2019, adapted) accepts raw 160×120 images from all 3 cameras, runs a weight-shared CNN backbone, produces heatmaps, and decodes them via soft-argmax + differentiable DLT. Trained end-to-end with a 3D MSE + heatmap + 2D coordinate loss.

**Key files:** `localization/methods/`, `training/regression/`, `training/deep_learning/`, reports `docs/3–5/`.

---

### Step 7 — EKF Sensor Fusion + Adaptive R (Complete)

The Learnable Triangulation backbone is exported to ONNX (41 KB). A ROS 2 `triangulation_node` runs it at ~25 Hz and publishes `/robot/pose_estimate`. An `ekf_node` fuses this with the 100 Hz IMU using a 6-state EKF.

**EKF state:** `[x, y, θ, vx, vy, ω]` — world-frame position, heading, velocities, yaw rate.

**Prediction:** IMU accelerometer (body→world via heading) + gyro → 100 Hz dead-reckoning.

**Update:** Vision position [x, y] with Mahalanobis gate (χ²(2, 0.95) = 5.991) to reject outliers.

**Adaptive R (IAE):** Mohamed–Schwarz covariance-matching estimates the vision noise covariance online from a sliding window of accepted innovations: `R̂ = C_ν − H·P⁻·Hᵀ`. Diagonal-only, floor/ceiling clamped, exponentially smoothed (α = 0.95). Adapts R automatically to actual sensor quality — no manual retuning needed when moving between clean and degraded areas.

**Live test results (70-second drive):**

| Method | RMSE (cm) | MAE (cm) |
|--------|-----------|----------|
| Vision only (`/robot/pose_estimate`) | 1.55 | 1.35 |
| EKF fused (`/robot/pose_fused`) | 1.47 | 1.29 |

EKF improvement: **+5.4% RMSE reduction** at 100 Hz continuous output.

**Key files:** `src/ekf_fusion/`, `models/learnable_triangulation.onnx`, `localization/scripts/replay_ekf_bag.py` (offline A/B harness), report `docs/6/`.

**Launch:** see `RUN.md`.

---

## Steps 9–12 — Occupancy Grid, Path Planning, Control, Integration (Complete)

The 3 static obstacles are treated as **known** (hardcoded in `map_params.yaml`), allowing us to skip Step 8 for now and build the full navigation stack directly.

**Step 9 — Occupancy Grid (`src/mapping/`):**
- 160×160 grid, 0.05 m/cell, covering the 8×8 m arena
- Obstacles inflated by 0.20 m (robot half-width + margin) for point-robot planning
- Published as a latched `nav_msgs/OccupancyGrid` on `/map`

**Step 10 — Path Planning (`src/path_planning/`) — 6 planners:**

| Planner | Type | avg plan (ms) | avg length (cm) |
|---------|------|--------------|-----------------|
| Theta* A* | grid, any-angle | 35 | 721 |
| Dijkstra | grid | 94 | 721 |
| RRT | sampling | 2 | 727 |
| RRT* | sampling, optimal | 3833 | 727 |
| Potential Field | reactive | 1 | 727 |
| D* Lite | incremental | 96 | 721 |

All planners share the interface `plan(grid, start, goal) → list[(x,y)]` and feed through a mandatory 4-stage smoothing pipeline: LOS shortcutting → gradient-descent smoother → cubic B-spline resample → curvature feasibility check.  Benchmark: `python3 -m path_planning.benchmark.run_planner_benchmark`.

**Step 11 — Controllers (`src/control/`) — 2 controllers:**
- **Pure Pursuit** (Theta* any-angle, rear-axle): `δ = atan(2·L·sin α / L_d)`, lookahead L_d=0.6 m
- **Stanley** (front-axle): `δ = ψ + atan(k·e / (v+ε))`, gain k=1.5
Both publish `AckermannDriveStamped` at 20 Hz (safe above the 0.5 s watchdog).

**Step 12 — Integration (`src/pipeline/`):** mission node + `navigation.launch.py`.

### Step 8 — Obstacle Detection CNN (Deferred)

Will add a separate FPN-based CNN for obstacle detection later. The occupancy grid already accepts updates from an external source — no interface change needed when Step 8 is implemented.

### Step 13 — Communication layer

UDP/ZeroMQ communication to simulate the Raspberry Pi link.

---

## Quick-Run Reference

### Full pipeline (Steps 0–7)

See **`RUN.md`** for the complete startup sequence.

```bash
# Terminal 1 — Simulation
ros2 launch ackermann_gazebo sim.launch.py world:=empty_room

# Terminal 2 — Triangulation node (vision → /robot/pose_estimate)
ros2 run camera_system triangulation_node

# Terminal 3 — EKF node (fusion → /robot/pose_fused at 100 Hz)
ros2 run ekf_fusion ekf_node --ros-args --params-file ~/ros2_ws/src/ekf_fusion/config/ekf_params.yaml

# Terminal 4 — Bag recording
ros2 bag record /ground_truth/tf /robot/pose_estimate /robot/pose_fused /imu/data /odom -o step7_test

# Terminal 5 — Teleop
ros2 run ackermann_teleop keyboard_teleop
```

### Analyse a recorded bag

```bash
source ~/ros2_ws/install/setup.bash
python3 localization/scripts/analyze_step7_bag.py
# Output: step7_test/step7_analysis.png
```

### Offline EKF A/B comparison (fixed-R vs adaptive-R, no sim needed)

```bash
source ~/ros2_ws/install/setup.bash
python3 localization/scripts/replay_ekf_bag.py
# Output: step7_test/replay_comparison.png + comparison table
```

### Navigation (Steps 9–12)

```bash
# Terminal 1–3: start sim + triangulation + EKF (see RUN.md)

# Terminal 4 — Navigation stack (A* + Pure Pursuit by default)
ros2 launch pipeline navigation.launch.py

# Override planner or controller
ros2 launch pipeline navigation.launch.py planner:=rrt_star controller:=stanley goal_x:=3.0 goal_y:=-2.0

# Benchmark all 6 planners offline (no sim needed)
source ~/ros2_ws/install/setup.bash
python3 -m path_planning.benchmark.run_planner_benchmark
# Output: path_planning/runs/<timestamp>_benchmark/
```

### Step 6 — Re-run benchmarks

```bash
source ~/ros2_ws/venv/bin/activate
python -m localization.benchmark.run_benchmark          # classical + MLP
python -m localization.benchmark.plot_results
python -m localization.benchmark.run_deep_benchmark     # DeepCNN
```

### Compile reports

```bash
cd ~/ros2_ws/docs/6 && pdflatex report.tex && rm -f *.aux *.log *.out
```

---

## Setup notes for new contributors

- **Build artifacts are not in the repo.** `build/`, `install/`, `log/` and `venv/` are generated locally: run `colcon build` from the workspace root, and create the PyTorch venv separately (see `RUN.md`).
- **Projection matrices.** The nodes read `projection_matrices.yaml` from the installed `camera_system` package. After building, regenerate it with `ros2 run camera_system build_projection_matrices`. A reference copy is in `results/projection_matrices.yaml`.
