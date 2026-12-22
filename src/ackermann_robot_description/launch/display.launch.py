"""
display.launch.py

Launches robot_state_publisher + joint_state_publisher_gui + rviz2
for visualizing the Ackermann robot URDF.

Usage:
  ros2 launch ackermann_robot_description display.launch.py
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, Command
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('ackermann_robot_description')

    xacro_file = os.path.join(pkg, 'urdf', 'ackermann_robot.urdf.xacro')
    rviz_config = os.path.join(pkg, 'config', 'rviz_display.rviz')

    use_gui = LaunchConfiguration('use_gui', default='true')

    robot_description = Command(['xacro ', xacro_file])

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description,
                     'use_sim_time': False}],
    )

    joint_state_publisher_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        output='screen',
        condition=LaunchConfiguration('use_gui'),
    )

    joint_state_publisher = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        output='screen',
    )

    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config] if os.path.exists(rviz_config) else [],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_gui',
            default_value='true',
            description='Use joint_state_publisher_gui (true) or headless (false)',
        ),
        robot_state_publisher,
        joint_state_publisher_gui,
        rviz2,
    ])
