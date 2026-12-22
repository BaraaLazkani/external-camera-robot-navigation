"""
joystick_teleop.py

ROS2 node for gamepad/joystick teleoperation of an Ackermann robot using pygame.

Axis mapping:
  Left  stick Y-axis  → linear velocity (scaled to [-0.5, 0.5] m/s)
  Right stick X-axis  → steering angle  (scaled to [-0.52, 0.52] rad)

Button mapping:
  A / Cross  (button 0)  → toggle recording
  B / Circle (button 1)  → mark current demo as success/failure
  Start      (button 7)  → emergency stop

Publishes:
  /cmd_ackermann (ackermann_msgs/AckermannDriveStamped) at 10 Hz
  /teleop_active (std_msgs/Bool)
  /joystick/record_toggle (std_msgs/Bool)
  /joystick/demo_mark     (std_msgs/Bool)   True=success, False=failure
"""

import sys
import threading
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool

MAX_VEL = 0.5
MAX_STEER = 0.52

# Deadzone for analog sticks to prevent drift
DEADZONE = 0.08


def apply_deadzone(value: float, deadzone: float) -> float:
    """Return 0.0 if abs(value) < deadzone, else scale to full range."""
    if abs(value) < deadzone:
        return 0.0
    sign = 1.0 if value > 0 else -1.0
    return sign * (abs(value) - deadzone) / (1.0 - deadzone)


class JoystickTeleop(Node):
    """ROS2 node for pygame joystick teleoperation."""

    def __init__(self) -> None:
        super().__init__('joystick_teleop')

        self._pub_cmd = self.create_publisher(
            AckermannDriveStamped, '/cmd_ackermann', 10)
        self._pub_active = self.create_publisher(Bool, '/teleop_active', 10)
        self._pub_record = self.create_publisher(Bool, '/joystick/record_toggle', 10)
        self._pub_mark = self.create_publisher(Bool, '/joystick/demo_mark', 10)

        self._velocity: float = 0.0
        self._steering: float = 0.0
        self._running: bool = True
        self._recording: bool = False

        self._timer = self.create_timer(0.1, self._publish_cmd)
        self.get_logger().info('Joystick teleop started. Waiting for gamepad...')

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

        rec_str = '[REC]' if self._recording else '     '
        sys.stdout.write(
            f'\r{rec_str} Speed: {self._velocity:+.2f} m/s | '
            f'Steer: {self._steering:+.3f} rad    '
        )
        sys.stdout.flush()

    def update_axes(self, left_y: float, right_x: float) -> None:
        """Update velocity and steering from raw joystick axis values."""
        self._velocity = -apply_deadzone(left_y, DEADZONE) * MAX_VEL
        self._steering = -apply_deadzone(right_x, DEADZONE) * MAX_STEER

    def handle_button(self, button: int) -> bool:
        """
        Handle button press.

        Returns:
            False to signal shutdown.
        """
        if button == 0:  # A / Cross: toggle recording
            self._recording = not self._recording
            msg = Bool()
            msg.data = self._recording
            self._pub_record.publish(msg)
            state = 'STARTED' if self._recording else 'STOPPED'
            self.get_logger().info(f'Recording {state}')
        elif button == 1:  # B / Circle: mark success
            msg = Bool()
            msg.data = True
            self._pub_mark.publish(msg)
            self.get_logger().info('Demo marked as SUCCESS')
        elif button == 2:  # X / Square: mark failure
            msg = Bool()
            msg.data = False
            self._pub_mark.publish(msg)
            self.get_logger().info('Demo marked as FAILURE')
        elif button == 7:  # Start: emergency stop
            self._velocity = 0.0
            self._steering = 0.0
            self.get_logger().info('Emergency stop!')
        return True

    def stop(self) -> None:
        self._velocity = 0.0
        self._steering = 0.0
        self._publish_cmd()


def main(args=None) -> None:
    try:
        import pygame
    except ImportError:
        print("ERROR: 'pygame' not found. Install with: pip install pygame")
        sys.exit(1)

    rclpy.init(args=args)
    node = JoystickTeleop()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    pygame.init()
    pygame.joystick.init()

    if pygame.joystick.get_count() == 0:
        node.get_logger().error('No joystick detected! Connect a gamepad and retry.')
        node.destroy_node()
        rclpy.shutdown()
        return

    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    node.get_logger().info(f'Using joystick: {joystick.get_name()}')

    # Create a minimal window (required by pygame event loop)
    pygame.display.set_mode((200, 100))
    pygame.display.set_caption('Ackermann Joystick Teleop')

    try:
        while rclpy.ok():
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    break
                elif event.type == pygame.JOYBUTTONDOWN:
                    if not node.handle_button(event.button):
                        break

            # Read axes every loop iteration
            left_y = joystick.get_axis(1)   # left stick Y
            right_x = joystick.get_axis(3)  # right stick X (axis 2 or 3 depending on gamepad)
            node.update_axes(left_y, right_x)

            pygame.time.Clock().tick(50)  # 50 Hz event poll

    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        pygame.quit()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)
        print('\nJoystick teleop stopped.')


if __name__ == '__main__':
    main()
