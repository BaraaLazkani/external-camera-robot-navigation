"""
navigation.launch.py

Launches the full navigation stack (Steps 9–12):
    1. occupancy_grid_node  (mapping)
    2. planner_node         (path_planning)
    3. controller_node      (control)
    4. mission_node         (pipeline)

Launch args
-----------
    planner      : str   (default 'astar')     — planner to use
    controller   : str   (default 'pure_pursuit') — controller to use
    goal_x       : float (default 2.5)
    goal_y       : float (default 2.5)

Usage
-----
    ros2 launch pipeline navigation.launch.py
    ros2 launch pipeline navigation.launch.py planner:=rrt_star controller:=stanley
    ros2 launch pipeline navigation.launch.py goal_x:=3.0 goal_y:=-2.0
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    map_cfg  = os.path.join(get_package_share_directory('mapping'),     'config', 'map_params.yaml')
    plan_cfg = os.path.join(get_package_share_directory('path_planning'), 'config', 'planner_params.yaml')
    ctrl_cfg = os.path.join(get_package_share_directory('control'),      'config', 'controller_params.yaml')

    planner_arg    = DeclareLaunchArgument('planner',    default_value='astar')
    controller_arg = DeclareLaunchArgument('controller', default_value='pure_pursuit')
    goal_x_arg     = DeclareLaunchArgument('goal_x',    default_value='2.5')
    goal_y_arg     = DeclareLaunchArgument('goal_y',    default_value='2.5')

    planner    = LaunchConfiguration('planner')
    controller = LaunchConfiguration('controller')
    goal_x     = LaunchConfiguration('goal_x')
    goal_y     = LaunchConfiguration('goal_y')

    # ── Nodes ─────────────────────────────────────────────────────────

    map_node = Node(
        package='mapping',
        executable='occupancy_grid_node',
        name='occupancy_grid_node',
        parameters=[map_cfg],
        output='screen',
    )

    planner_node = Node(
        package='path_planning',
        executable='planner_node',
        name='planner_node',
        parameters=[
            plan_cfg,
            {'planner': planner, 'goal_x': goal_x, 'goal_y': goal_y},
        ],
        output='screen',
    )

    controller_node = Node(
        package='control',
        executable='controller_node',
        name='controller_node',
        parameters=[
            ctrl_cfg,
            {'controller': controller},
        ],
        output='screen',
    )

    mission_node = Node(
        package='pipeline',
        executable='mission_node',
        name='mission_node',
        parameters=[{'goal_x': goal_x, 'goal_y': goal_y}],
        output='screen',
    )

    return LaunchDescription([
        planner_arg,
        controller_arg,
        goal_x_arg,
        goal_y_arg,
        map_node,
        planner_node,
        controller_node,
        mission_node,
    ])
