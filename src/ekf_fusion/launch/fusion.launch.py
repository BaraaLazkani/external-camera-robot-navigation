"""
fusion.launch.py

Starts the full vision-EKF fusion pipeline:
  1. triangulation_node  — 3 cameras → ONNX backbone → DLT → /robot/pose_estimate
  2. ekf_node            — /imu/data + /robot/pose_estimate → /robot/pose_fused

Run after the simulation and camera_system.launch.py are already running.

Usage:
  ros2 launch ekf_fusion fusion.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params_file = os.path.join(
        get_package_share_directory('ekf_fusion'),
        'config', 'ekf_params.yaml',
    )

    triangulation = Node(
        package='camera_system',
        executable='triangulation_node',
        name='triangulation_node',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    ekf = Node(
        package='ekf_fusion',
        executable='ekf_node',
        name='ekf_node',
        output='screen',
        parameters=[params_file, {'use_sim_time': True}],
    )

    return LaunchDescription([triangulation, ekf])
