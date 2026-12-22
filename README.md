# External-Camera Localization and Navigation for a Ground Robot

Three fixed cameras localize a simulated Ackermann-steering robot that has an IMU but no GPS, LiDAR or onboard camera. The system then plans a path around known obstacles and drives the robot to its goal.

**Team:** Baraa Lazkani, Humam Yehi, Modar Ibrahim
**Supervisors:** Dr. Iyad Hatem, Dr. Essa Alghannam
**Junior Project, Manara University, June 2026.** Built with ROS 2 Jazzy, Gazebo Harmonic and PyTorch.

[Final report (PDF)](docs/full_report/Final_Report.pdf) · [How to run it](RUN.md) · [Development notes](docs/DEVELOPMENT.md)

![Camera view of the robot navigating](docs/assets/demo.gif)

## How it works

1. **Detect:** a small CNN (8,831 parameters) finds the robot in each camera image.
2. **Localize:** a learned triangulation network combines the three views into a 3D position.
3. **Fuse:** an extended Kalman filter combines vision with the 100 Hz IMU.
4. **Plan:** one of six planners (Theta*, Dijkstra, RRT, RRT*, potential field, D* Lite) finds a path.
5. **Drive:** a Pure Pursuit or Stanley controller follows it.

These parts were written for this project, without Nav2 or a pre-built detector.

## Results (simulation)

| Test | Result |
|---|---|
| Learned triangulation, offline test set | 2.05 cm RMSE (best classical method: 5.69 cm) |
| Vision + IMU, 70-second live drive | 1.47 cm RMSE |
| Navigation, every planner and controller pair over 3 scenarios | 33 of 36 trials reached the goal |
| Best path tracking (D* Lite + Stanley) | 4.55 cm mean cross-track error |

All three failures used the basic RRT planner.

![Success by planner, controller and scenario](pipeline/runs/2026-06-10_16-40-08_nav_benchmark/plots/p01_success_heatmap.png)

## Limitations

- Everything was tested in simulation, not on a physical robot.
- Obstacle positions are given to the planner, not detected.
- The learned triangulation network is sensitive to image noise and to losing a camera view. See the report.

## Data

The camera images used for training are not included because of their size. The repository includes the trained models, the annotations and triangulation samples, the recorded test drive and all benchmark results. Retraining the image models or rerunning the image-based benchmark needs new images.

## License

[MIT](LICENSE)

## Status

The team is continuing this work as its graduation project. This repository is a snapshot of the completed Junior Project.
