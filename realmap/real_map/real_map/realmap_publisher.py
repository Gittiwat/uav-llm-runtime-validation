"""Publish a scene point cloud (map.pcd from osm2scene.py) in place of the EGO-Swarm random_forest map.

The cloud goes to /map_generator/global_cloud in frame 'world', the topic that every
pcl_render_node subscribes to (remapped from 'global_map' in simulator.launch.py).
Parameters
  pcd_path  path to map.pcd (ASCII, fields x y z)
  topic     default /map_generator/global_cloud
  frame_id  default world
  rate      publish rate in Hz, default 1.0
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


def read_ascii_pcd(path):
    with open(path) as f:
        n_header = 0
        for line in f:
            n_header += 1
            if line.startswith('DATA'):
                if 'ascii' not in line:
                    raise ValueError('only ASCII PCD is supported')
                break
    return np.loadtxt(path, skiprows=n_header, dtype=np.float32).reshape(-1, 3)


class RealMapPublisher(Node):
    def __init__(self):
        super().__init__('realmap_publisher')
        self.declare_parameter('pcd_path', '')
        self.declare_parameter('topic', '/map_generator/global_cloud')
        self.declare_parameter('frame_id', 'world')
        self.declare_parameter('rate', 1.0)
        path = self.get_parameter('pcd_path').value
        if not path:
            raise RuntimeError('parameter pcd_path is empty')
        pts = read_ascii_pcd(path)
        frame = self.get_parameter('frame_id').value
        fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
        self.msg = PointCloud2(header=Header(frame_id=frame), height=1, width=len(pts), fields=fields,
                               is_bigendian=False, point_step=12, row_step=12 * len(pts),
                               data=np.ascontiguousarray(pts, dtype='<f4').tobytes(), is_dense=True)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(PointCloud2, self.get_parameter('topic').value, qos)
        self.timer = self.create_timer(1.0 / float(self.get_parameter('rate').value), self.tick)
        self.get_logger().info(f'loaded {len(pts)} points from {path}, x [{pts[:, 0].min():.1f}, '
                               f'{pts[:, 0].max():.1f}] y [{pts[:, 1].min():.1f}, {pts[:, 1].max():.1f}] '
                               f'z [{pts[:, 2].min():.1f}, {pts[:, 2].max():.1f}]')

    def tick(self):
        self.msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(self.msg)


def main():
    rclpy.init()
    node = RealMapPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
