"""
spawn_robot.launch.py

Spawns the Ackermann robot into an already-running Gazebo simulation.

Usage:
  ros2 launch ackermann_gazebo spawn_robot.launch.py x:=1.0 y:=0.5
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_description = get_package_share_directory('ackermann_robot_description')
    xacro_file = os.path.join(pkg_description, 'urdf', 'ackermann_robot.urdf.xacro')

    x = LaunchConfiguration('x', default='0.0')
    y = LaunchConfiguration('y', default='0.0')
    z = LaunchConfiguration('z', default='0.1')
    yaw = LaunchConfiguration('yaw', default='0.0')
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': use_sim_time,
        }],
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_ackermann_robot',
        arguments=[
            '-topic', '/robot_description',
            '-name', 'ackermann_robot',
            '-x', x, '-y', y, '-z', z,
            '-Y', yaw,
        ],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('x', default_value='0.0', description='Spawn X position'),
        DeclareLaunchArgument('y', default_value='0.0', description='Spawn Y position'),
        DeclareLaunchArgument('z', default_value='0.1', description='Spawn Z position'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Spawn yaw angle'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        robot_state_publisher,
        spawn_robot,
    ])
