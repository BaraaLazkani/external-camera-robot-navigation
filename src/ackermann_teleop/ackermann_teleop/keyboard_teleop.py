"""
keyboard_teleop.py

ROS2 node for keyboard teleoperation of an Ackermann robot.

Key bindings:
  w/s  → increase/decrease linear velocity (±0.05 m/s per press)
  a/d  → decrease/increase steering angle  (±0.05 rad per press)
  SPACE → emergency stop (v=0, δ=0)
  q    → quit

Publishes:
  /cmd_ackermann (ackermann_msgs/AckermannDriveStamped) at 10 Hz
  /teleop_active (std_msgs/Bool)
"""

import sys
import threading
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool

# Physical limits (must match URDF / plugin config)
MAX_VEL = 0.5    # m/s
MIN_VEL = -0.5   # m/s
MAX_STEER = 0.52  # rad
MIN_STEER = -0.52  # rad
VEL_STEP = 0.05   # m/s
STEER_STEP = 0.05  # rad

HELP_MSG = """
Ackermann Keyboard Teleop
─────────────────────────
  w / s   : increase / decrease speed (±0.05 m/s)
  a / d   : steer left / right        (±0.05 rad)
  SPACE   : emergency stop
  q       : quit
"""


class KeyboardTeleop(Node):
    """ROS2 node that maps keyboard input to AckermannDriveStamped commands."""

    def __init__(self) -> None:
        super().__init__('keyboard_teleop')

        self._pub_cmd = self.create_publisher(
            AckermannDriveStamped, '/cmd_ackermann', 10)
        self._pub_active = self.create_publisher(Bool, '/teleop_active', 10)

        self._velocity: float = 0.0
        self._steering: float = 0.0
        self._running: bool = True

        # Publish at 10 Hz regardless of key presses
        self._timer = self.create_timer(0.1, self._publish_cmd)

        self.get_logger().info(HELP_MSG)

    def _publish_cmd(self) -> None:
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.drive.speed = self._velocity
        msg.drive.steering_angle = self._steering
        self._pub_cmd.publish(msg)

        active_msg = Bool()
        active_msg.data = self._running
        self._pub_active.publish(active_msg)

        # Live status line
        sys.stdout.write(
            f'\r[TELEOP] Speed: {self._velocity:+.2f} m/s | '
            f'Steer: {self._steering:+.3f} rad    '
        )
        sys.stdout.flush()

    def process_key(self, key: str) -> bool:
        """
        Process a single key press. Returns False if the node should stop.

        Args:
            key: single character string from readchar

        Returns:
            False when 'q' is pressed to signal shutdown
        """
        if key == 'w':
            self._velocity = min(self._velocity + VEL_STEP, MAX_VEL)
        elif key == 's':
            self._velocity = max(self._velocity - VEL_STEP, MIN_VEL)
        elif key == 'a':
            self._steering = min(self._steering + STEER_STEP, MAX_STEER)
        elif key == 'd':
            self._steering = max(self._steering - STEER_STEP, MIN_STEER)
        elif key == ' ':
            self._velocity = 0.0
            self._steering = 0.0
            self.get_logger().info('Emergency stop!')
        elif key == 'q':
            self._velocity = 0.0
            self._steering = 0.0
            self._running = False
            return False
        return True

    def stop(self) -> None:
        """Publish a stop command and mark as inactive."""
        self._velocity = 0.0
        self._steering = 0.0
        self._publish_cmd()
        active_msg = Bool()
        active_msg.data = False
        self._pub_active.publish(active_msg)


def main(args=None) -> None:
    try:
        import readchar
    except ImportError:
        print("ERROR: 'readchar' package not found. Install with: pip install readchar")
        sys.exit(1)

    rclpy.init(args=args)
    node = KeyboardTeleop()

    # Spin ROS2 callbacks in a background thread
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    print(HELP_MSG)
    try:
        while rclpy.ok():
            key = readchar.readkey()
            if not node.process_key(key):
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)
        print('\nTeleop stopped.')


if __name__ == '__main__':
    main()
