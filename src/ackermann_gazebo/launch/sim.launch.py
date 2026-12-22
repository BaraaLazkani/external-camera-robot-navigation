"""
sim.launch.py

Main simulation launcher. Starts Gazebo Harmonic with the specified world,
spawns the robot, starts ros_gz_bridge and robot_state_publisher.

Usage:
  ros2 launch ackermann_gazebo sim.launch.py world:=empty_room
  ros2 launch ackermann_gazebo sim.launch.py world:=multi_room
  ros2 launch ackermann_gazebo sim.launch.py world:=outdoor_field
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription,
    AppendEnvironmentVariable, SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_gazebo = get_package_share_directory('ackermann_gazebo')
    pkg_description = get_package_share_directory('ackermann_robot_description')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    gz_plugin_path = '/opt/ros/jazzy/opt/gz_sim_vendor/lib/gz-sim-8/plugins'
    current_plugin_path = os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH', '')
    new_plugin_path = gz_plugin_path + (':' + current_plugin_path if current_plugin_path else '')

    world = LaunchConfiguration('world', default='empty_room')
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    world_file = PathJoinSubstitution([
        FindPackageShare('ackermann_gazebo'), 'worlds',
        [world, '.sdf']
    ])

    xacro_file = os.path.join(pkg_description, 'urdf', 'ackermann_robot.urdf.xacro')
    bridge_config = os.path.join(pkg_gazebo, 'config', 'gz_bridge.yaml')

    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    # Gazebo Harmonic
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': ['-r ', world_file]}.items(),
    )

    # Robot state publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': use_sim_time,
        }],
    )

    # Spawn robot in Gazebo
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_ackermann_robot',
        arguments=[
            '-topic', '/robot_description',
            '-name', 'ackermann_robot',
            '-x', '0', '-y', '0', '-z', '0.1',
            '-R', '0', '-P', '0', '-Y', '0',
        ],
        output='screen',
    )

    # ROS-Gazebo bridge
    ros_gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ros_gz_bridge',
        output='screen',
        parameters=[{'config_file': bridge_config,
                     'use_sim_time': use_sim_time}],
    )

    # Relay: AckermannDriveStamped /cmd_ackermann → Twist /cmd_vel_gz → Gazebo
    ackermann_cmd_relay = Node(
        package='ackermann_teleop',
        executable='ackermann_cmd_relay',
        name='ackermann_cmd_relay',
        output='screen',
    )

    return LaunchDescription([
        SetEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH', new_plugin_path),
        SetEnvironmentVariable('GZ_IP', '127.0.0.1'),
        SetEnvironmentVariable('GZ_RELAY', '127.0.0.1'),
        DeclareLaunchArgument(
            'world',
            default_value='empty_room',
            description='World name: empty_room | multi_room | outdoor_field',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation time',
        ),
        gz_sim,
        robot_state_publisher,
        spawn_robot,
        ros_gz_bridge,
        ackermann_cmd_relay,
    ])
