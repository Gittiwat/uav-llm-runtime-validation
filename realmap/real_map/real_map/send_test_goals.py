"""Smoke test: send each drone one goal taken from the scene target pool.

ros2 run real_map send_test_goals --ros-args -p scene_yaml:=/path/scene.yaml -p num_drones:=3 -p seed:=1
Goals go to /drone_<id>/goal (geometry_msgs/PoseStamped, frame world), the per-drone goal topic read by
real_map/waypoint_relay (use_relay:=true) or by the planner itself (use_relay:=false).
The node waits until every goal topic has a subscriber (at most `wait` seconds), then publishes each goal
`repeat` times, 0.5 s apart, so a subscriber that connects late still gets it. Repeats of the same goal
do not restart the relay or the planner.
"""
import random
import time

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy


def main():
    rclpy.init()
    node = Node('send_test_goals')
    node.declare_parameter('scene_yaml', '')
    node.declare_parameter('num_drones', 3)
    node.declare_parameter('seed', 1)
    node.declare_parameter('wait', 10.0)
    node.declare_parameter('repeat', 5)
    scene = yaml.safe_load(open(node.get_parameter('scene_yaml').value))
    n = int(node.get_parameter('num_drones').value)
    wait = float(node.get_parameter('wait').value)
    repeat = int(node.get_parameter('repeat').value)
    rnd = random.Random(int(node.get_parameter('seed').value))
    goals = rnd.sample(scene['targets'], n)
    qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1,
                     reliability=QoSReliabilityPolicy.RELIABLE,
                     durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    pubs = [node.create_publisher(PoseStamped, f'/drone_{i}/goal', qos) for i in range(n)]

    t_end = time.time() + wait
    while time.time() < t_end and any(p.get_subscription_count() == 0 for p in pubs):
        rclpy.spin_once(node, timeout_sec=0.2)
    counts = [p.get_subscription_count() for p in pubs]
    node.get_logger().info(f'subscribers per goal topic: {counts}')
    for i, c in enumerate(counts):
        if c == 0:
            node.get_logger().warn(f'/drone_{i}/goal has no subscriber after {wait:.0f} s, publishing anyway')

    msgs = []
    for i, g in enumerate(goals):
        m = PoseStamped()
        m.header.frame_id = 'world'
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(g['x']), float(g['y']), float(g['z'])
        m.pose.orientation.w = 1.0
        msgs.append(m)
        node.get_logger().info(f'drone_{i} -> ({g["x"]:.1f}, {g["y"]:.1f}, {g["z"]:.1f}) {g["plot"]}')
    for _ in range(repeat):
        for p, m in zip(pubs, msgs):
            m.header.stamp = node.get_clock().now().to_msg()
            p.publish(m)
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
