"""
ackermann_cmd_relay.py

Relay node: converts AckermannDriveStamped -> geometry_msgs/Twist.

The gz-sim-ackermann-steering-system plugin subscribes to gz::msgs::Twist where:
  linear.x  = target speed (m/s)
  angular.z = target steering angle (rad)

ros_gz_bridge bridges geometry_msgs/Twist <-> gz.msgs.Twist natively.

Subscribes:  /cmd_ackermann     (ackermann_msgs/AckermannDriveStamped)
Publishes:   /cmd_vel_gz        (geometry_msgs/Twist)  -> bridged to Gazebo
"""

import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Twist


_TIMEOUT = 0.5   # seconds without a command → send zero


class AckermannCmdRelay(Node):
    def __init__(self) -> None:
        super().__init__('ackermann_cmd_relay')
        self._sub = self.create_subscription(
            AckermannDriveStamped, '/cmd_ackermann', self._cb, 10)
        self._pub = self.create_publisher(Twist, '/cmd_vel_gz', 10)
        self._last_msg_time = self.get_clock().now()
        self.create_timer(0.1, self._watchdog)

    def _cb(self, msg: AckermannDriveStamped) -> None:
        self._last_msg_time = self.get_clock().now()
        twist = Twist()
        twist.linear.x = msg.drive.speed
        twist.angular.z = msg.drive.steering_angle
        self._pub.publish(twist)

    def _watchdog(self) -> None:
        elapsed = (self.get_clock().now() - self._last_msg_time).nanoseconds * 1e-9
        if elapsed > _TIMEOUT:
            self._pub.publish(Twist())   # zero velocity


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AckermannCmdRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
