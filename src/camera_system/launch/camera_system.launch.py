"""
camera_system.launch.py

Launches:
  1. camera_info_publisher — publishes CameraInfo for all 3 cameras from SDF params
  2. camera_viewer         — live OpenCV window showing all 3 camera feeds

Run after sim.launch.py is already running.
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    camera_info = Node(
        package='camera_system',
        executable='camera_info_publisher',
        name='camera_info_publisher',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    viewer = Node(
        package='camera_system',
        executable='camera_viewer',
        name='camera_viewer',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    return LaunchDescription([camera_info, viewer])
