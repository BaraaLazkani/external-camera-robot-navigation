"""
occupancy_grid_node.py

ROS 2 node that publishes a static, latched OccupancyGrid for the known arena.

Publications
------------
  /map    nav_msgs/OccupancyGrid    (TRANSIENT_LOCAL — latched)

Usage
-----
  ros2 run mapping occupancy_grid_node
  ros2 run mapping occupancy_grid_node --ros-args \
      --params-file src/mapping/config/map_params.yaml
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Pose, Point, Quaternion

from mapping.occupancy_grid import OccupancyGrid as Grid


class OccupancyGridNode(Node):

    def __init__(self):
        super().__init__('occupancy_grid_node')

        # ── Declare parameters ────────────────────────────────────────
        self.declare_parameter('arena.x_min', -4.0)
        self.declare_parameter('arena.x_max',  4.0)
        self.declare_parameter('arena.y_min', -4.0)
        self.declare_parameter('arena.y_max',  4.0)
        self.declare_parameter('resolution', 0.05)
        self.declare_parameter('inflation_radius', 0.20)

        # Obstacles are a list of dicts — ROS 2 doesn't support list-of-dict
        # params natively, so we declare them as individual named params.
        # Format: obstacle_0.x, obstacle_0.y, obstacle_0.size, etc.
        # We default to the three known Gazebo obstacles.
        DEFAULT_OBSTACLES = [
            {'x':  1.0, 'y':  0.8, 'size': 0.4},
            {'x': -1.0, 'y':  0.8, 'size': 0.4},
            {'x':  0.3, 'y': -1.2, 'size': 0.4},
        ]
        for i, obs in enumerate(DEFAULT_OBSTACLES):
            self.declare_parameter(f'obstacle_{i}.x',    obs['x'])
            self.declare_parameter(f'obstacle_{i}.y',    obs['y'])
            self.declare_parameter(f'obstacle_{i}.size', obs['size'])

        self.declare_parameter('num_obstacles', len(DEFAULT_OBSTACLES))

        # ── Read parameters ───────────────────────────────────────────
        cfg = {
            'arena': {
                'x_min': self.get_parameter('arena.x_min').value,
                'x_max': self.get_parameter('arena.x_max').value,
                'y_min': self.get_parameter('arena.y_min').value,
                'y_max': self.get_parameter('arena.y_max').value,
            },
            'resolution':      self.get_parameter('resolution').value,
            'inflation_radius': self.get_parameter('inflation_radius').value,
            'obstacles': [],
        }
        n_obs = int(self.get_parameter('num_obstacles').value)
        for i in range(n_obs):
            cfg['obstacles'].append({
                'x':    self.get_parameter(f'obstacle_{i}.x').value,
                'y':    self.get_parameter(f'obstacle_{i}.y').value,
                'size': self.get_parameter(f'obstacle_{i}.size').value,
            })

        # ── Build the grid ────────────────────────────────────────────
        self._grid = Grid.from_config(cfg)
        self.get_logger().info(
            f'Grid built: {self._grid.cols}×{self._grid.rows} cells, '
            f'res={self._grid.resolution} m, '
            f'{len(self._grid.obstacles)} obstacle(s), '
            f'inflation={cfg["inflation_radius"]} m'
        )

        # ── Publisher — latched (TRANSIENT_LOCAL) ─────────────────────
        latched_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._pub = self.create_publisher(OccupancyGrid, '/map', latched_qos)
        self._map_published = False
        # First publish at 0.5 s so DDS discovery is complete before the message lands.
        self._init_timer = self.create_timer(0.5, self._first_publish)

    def _first_publish(self):
        self._init_timer.cancel()
        self._publish_map()
        # Republish every 5 s so any late subscriber (benchmark restarts) gets it.
        self.create_timer(5.0, self._publish_map)

    def _publish_map(self) -> None:
        g = self._grid
        msg = OccupancyGrid()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'

        msg.info.resolution = g.resolution
        msg.info.width      = g.cols
        msg.info.height     = g.rows

        # Origin = world position of cell (0, 0) corner (bottom-left)
        msg.info.origin = Pose(
            position=Point(
                x=g.origin_x - g.resolution / 2.0,
                y=g.origin_y - g.resolution / 2.0,
                z=0.0,
            ),
            orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
        )

        msg.data = [int(v) for v in g.data.flatten().tolist()]
        self._pub.publish(msg)
        if not self._map_published:
            self.get_logger().info(
                f'Published /map ({msg.info.width}×{msg.info.height}, '
                f'origin=({msg.info.origin.position.x:.2f}, '
                f'{msg.info.origin.position.y:.2f}))'
            )
            self._map_published = True


def main(args=None):
    rclpy.init(args=args)
    node = OccupancyGridNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
