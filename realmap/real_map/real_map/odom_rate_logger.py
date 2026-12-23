"""Logs how many odometry messages per second each simulated drone publishes (simulator load).

  ros2 run real_map odom_rate_logger --ros-args -p num_drones:=3 -p period:=5.0 -p log_csv:=/tmp/odom_rate.csv

Writes one row per drone every period: t_wall (wall clock, s), drone, hz, then x, y, z of the latest
odom message (diagnosis only; empty before the drone's first message).
"""
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

from .odom_rate_logic import OdomRateCounter, csv_row, open_rate_log


class OdomRateLogger(Node):
    def __init__(self):
        super().__init__('odom_rate_logger')
        p = {k: self.declare_parameter(k, v).value for k, v in [
            ('num_drones', 3), ('odom_topic', 'visual_slam/odom'), ('period', 5.0), ('log_csv', '')]}
        self.counter = OdomRateCounter(int(p['num_drones']), float(p['period']))
        odom_qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=10,
                              reliability=QoSReliabilityPolicy.RELIABLE)
        for i in range(self.counter.num_drones):
            self.create_subscription(Odometry, f'/drone_{i}_{p["odom_topic"]}',
                                     lambda m, i=i: self.counter.on_msg(i, (m.pose.pose.position.x,
                                                                            m.pose.pose.position.y,
                                                                            m.pose.pose.position.z)),
                                     odom_qos)
        self.csv = None
        if p['log_csv']:
            self.csv, self.writer = open_rate_log(str(p['log_csv']))
        self.create_timer(self.counter.period, self._tick)
        self.get_logger().info(f"odom_rate_logger: {self.counter.num_drones} drones, period "
                               f"{self.counter.period} s, csv '{p['log_csv']}'")

    def _tick(self):
        rows = self.counter.rows(time.time())
        if self.csv:
            pos = self.counter.positions()
            for t, i, hz in rows:
                self.writer.writerow(csv_row(t, i, hz, pos[i]))
            self.csv.flush()
        else:
            self.get_logger().info('odom hz: ' + ', '.join(f'drone_{i} {hz:.1f}' for _, i, hz in rows))


def main():
    rclpy.init()
    node = OdomRateLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.csv:
            node.csv.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
