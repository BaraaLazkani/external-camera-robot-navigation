"""
mission_node.py

Minimal mission orchestrator.  Loads a fixed goal, monitors /goal_reached,
and can trigger replanning via /replan.

Subscriptions
-------------
  /goal_reached   std_msgs/Bool     — published by controller_node
  /robot/pose_fused geometry_msgs/PoseWithCovarianceStamped  (for logging)

Publications
------------
  /replan         std_msgs/Empty    — triggers planner_node to replan

Parameters
----------
  goal_x, goal_y  : float  — fixed navigation goal (world frame [m])
  replan_on_start : bool   — publish /replan once at startup

Usage
-----
  ros2 run pipeline mission_node
  ros2 run pipeline mission_node --ros-args -p goal_x:=2.5 -p goal_y:=2.5
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_msgs.msg import Bool, Empty


class MissionNode(Node):

    def __init__(self):
        super().__init__('mission_node')

        self.declare_parameter('goal_x',           2.5)
        self.declare_parameter('goal_y',           2.5)
        self.declare_parameter('replan_on_start',  True)

        self._goal_x          = float(self.get_parameter('goal_x').value)
        self._goal_y          = float(self.get_parameter('goal_y').value)
        self._replan_on_start = bool(self.get_parameter('replan_on_start').value)

        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(Bool, '/goal_reached', self._goal_cb, reliable_qos)
        self.create_subscription(PoseWithCovarianceStamped, '/robot/pose_fused',
                                 self._pose_cb, reliable_qos)

        self._replan_pub = self.create_publisher(Empty, '/replan', reliable_qos)

        self.get_logger().info(
            f'Mission node ready  goal=({self._goal_x:.2f}, {self._goal_y:.2f})'
        )

        if self._replan_on_start:
            # Give the planner node time to start, then trigger once
            self._init_timer = self.create_timer(1.0, self._startup_timer)

    def _startup_timer(self):
        self.get_logger().info('Triggering initial plan...')
        self._replan_pub.publish(Empty())
        self._init_timer.cancel()   # one-shot — cancel so it never fires again

    def _goal_cb(self, msg: Bool) -> None:
        # NOTE: do NOT publish /replan here. The goal is fixed, so replanning
        # from the goal yields a trivial path that the controller immediately
        # reports as reached, which would trigger another replan — an
        # infinite loop. Mission ends here.
        if msg.data:
            self.get_logger().info('Goal reached! Mission complete.')

    def _pose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        pass   # available for future mission logic (e.g., timeout detection)


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
