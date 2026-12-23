"""Show a realmap scene in RViz as solid meshes, plus its targets and drone starts.

Publishes visualization_msgs/MarkerArray on /realmap/scene_markers (frame world) at 1 Hz:
  ns 'mesh'     one MESH_RESOURCE marker per STL in <scene_dir>/meshes (buildings, trees, structures, plots)
  ns 'targets'  SPHERE_LIST of the target pool in scene.yaml (orange)
  ns 'starts'   one cylinder per drone start in scene.yaml (cyan)
The meshes are referenced as file:// URIs, so RViz must run on the same machine as this node.
Parameters
  scene_dir       folder with scene.yaml and meshes/ (from osm2scene.py and mesh_export.py)
  include_ground  also draw ground.stl (default False, it would hide the RViz grid)
  rate            Hz, default 1.0
"""
import os
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

COLORS = {'buildings': (0.62, 0.65, 0.67, 1.0), 'trees': (0.31, 0.56, 0.23, 1.0),
          'structures': (0.72, 0.75, 0.77, 1.0), 'ground': (0.36, 0.40, 0.36, 1.0), 'plots': (0.42, 0.52, 0.27, 0.9)}


def rgba(c):
    return ColorRGBA(r=float(c[0]), g=float(c[1]), b=float(c[2]), a=float(c[3]))


class SceneMarkers(Node):
    def __init__(self):
        super().__init__('scene_markers')
        self.declare_parameter('scene_dir', '')
        self.declare_parameter('include_ground', False)
        self.declare_parameter('rate', 1.0)
        sd = os.path.expanduser(self.get_parameter('scene_dir').value)
        if not sd:
            raise RuntimeError('parameter scene_dir is empty')
        scene = yaml.safe_load(open(os.path.join(sd, 'scene.yaml')))
        md = os.path.join(sd, 'meshes')
        arr, mid = MarkerArray(), 0
        for k in ('plots', 'buildings', 'trees', 'structures', 'ground'):
            f = os.path.join(md, f'{k}.stl')
            if not os.path.exists(f) or (k == 'ground' and not self.get_parameter('include_ground').value):
                continue
            m = Marker(type=Marker.MESH_RESOURCE, action=Marker.ADD, ns='mesh', id=mid)
            m.header.frame_id = 'world'
            m.mesh_resource = 'file://' + os.path.abspath(f)
            m.mesh_use_embedded_materials = False
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 1.0
            m.color = rgba(COLORS[k])
            arr.markers.append(m); mid += 1
        t = Marker(type=Marker.SPHERE_LIST, action=Marker.ADD, ns='targets', id=0)
        t.header.frame_id = 'world'; t.pose.orientation.w = 1.0
        t.scale.x = t.scale.y = t.scale.z = 2.0
        t.color = rgba((1.0, 0.54, 0.24, 1.0))
        t.points = [Point(x=float(p['x']), y=float(p['y']), z=float(p['z'])) for p in scene['targets']]
        arr.markers.append(t)
        for i, s in enumerate(scene['starts']):
            c = Marker(type=Marker.CYLINDER, action=Marker.ADD, ns='starts', id=i)
            c.header.frame_id = 'world'; c.pose.orientation.w = 1.0
            c.pose.position.x, c.pose.position.y, c.pose.position.z = float(s['x']), float(s['y']), 1.0
            c.scale.x = c.scale.y = 1.5; c.scale.z = 2.0
            c.color = rgba((0.22, 0.78, 0.84, 1.0))
            arr.markers.append(c)
        self.arr = arr
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(MarkerArray, '/realmap/scene_markers', qos)
        self.timer = self.create_timer(1.0 / float(self.get_parameter('rate').value), self.tick)
        self.get_logger().info(f'{mid} mesh markers, {len(t.points)} targets, {len(scene["starts"])} starts from {sd}')

    def tick(self):
        now = self.get_clock().now().to_msg()
        for m in self.arr.markers:
            m.header.stamp = now
        self.pub.publish(self.arr)


def main():
    rclpy.init()
    node = SceneMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
