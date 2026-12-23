"""Waypoint relay between the orchestrator and EGO-Swarm on the real-map scenes.

Subscribes /drone_<i>/goal (orchestrator or send_test_goals, unchanged) and /drone_<i>_<odom_topic>,
plans an A* path around the obstacles in <scene_dir>/objects.json and publishes the waypoints one at a
time on /drone_<i>/goal_wp, which swarm_realmap.launch.py sets as the planner goal topic.

  ros2 run real_map waypoint_relay --ros-args -p scene_dir:=$HOME/drone_ws/scenes/factory_hitech -p num_drones:=3

With log_csv it writes relay.csv (one row per plan) and, for diagnosis only, relay_wp.csv in the same
folder (relay_logic.WP_COLS): one row per waypoint event and a status row every status_period s per
drone with an active goal. The logging never changes what is published.
"""
import json
import os

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

from .global_path import build_grid
from .relay_logic import DroneRelay, WpLogger, open_log, open_wp_log, plan_row, wp_log_path



class WaypointRelay(Node):
    def __init__(self):
        super().__init__('waypoint_relay')
        p = {k: self.declare_parameter(k, v).value for k, v in [
            ('scene_dir', ''), ('num_drones', 3), ('resolution', 1.0), ('margin', 3.0),
            ('switch_radius', 3.0), ('goal_tol', 0.1), ('republish', 5),
            ('odom_topic', 'visual_slam/odom'), ('log_csv', ''), ('status_period', 5.0)]}
        scene_dir = os.path.expanduser(str(p['scene_dir']))
        scene = yaml.safe_load(open(os.path.join(scene_dir, 'scene.yaml')))
        objs = json.load(open(os.path.join(scene_dir, 'objects.json')))['objects']
        grid = build_grid(objs, float(scene['map_size_x']), float(scene['map_size_y']),
                          float(p['resolution']), float(p['margin']))
        self.republish = int(p['republish'])
        goal_qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1,
                              reliability=QoSReliabilityPolicy.RELIABLE,
                              durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        # VOLATILE subscription: compatible with the orchestrator (TRANSIENT_LOCAL) and with
        # send_test_goals (default QoS, VOLATILE); a TRANSIENT_LOCAL one would not match the latter
        goal_in_qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=10,
                                 reliability=QoSReliabilityPolicy.RELIABLE,
                                 durability=QoSDurabilityPolicy.VOLATILE)
        odom_qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=10,
                              reliability=QoSReliabilityPolicy.RELIABLE)
        self.relays, self.pubs, self.out = {}, {}, {}
        for i in range(int(p['num_drones'])):
            self.relays[i] = DroneRelay(grid, float(p['switch_radius']), float(p['goal_tol']))
            self.pubs[i] = self.create_publisher(PoseStamped, f'/drone_{i}/goal_wp', goal_qos)
            self.out[i] = None   # [PoseStamped, publishes left]
            self.create_subscription(PoseStamped, f'/drone_{i}/goal',
                                     lambda m, i=i: self._goal_cb(i, m), goal_in_qos)
            self.create_subscription(Odometry, f'/drone_{i}_{p["odom_topic"]}',
                                     lambda m, i=i: self._odom_cb(i, m), odom_qos)
        self.frame = {i: 'world' for i in self.relays}
        self.logged = {i: None for i in self.relays}
        self.csv = self.wp_csv = None
        self.wplog = {i: WpLogger(i) for i in self.relays}
        if p['log_csv']:
            self.csv, self.writer = open_log(str(p['log_csv']))
            self.wp_csv, self.wp_writer = open_wp_log(wp_log_path(str(p['log_csv'])))
        self.create_timer(0.1, self._tick)
        self.create_timer(float(p['status_period']), self._status)
        self.get_logger().info(f"waypoint_relay: scene {scene.get('name', scene_dir)}, grid {grid.occ.shape[1]}x{grid.occ.shape[0]} "
                               f"at {p['resolution']} m, margin {p['margin']} m, switch {p['switch_radius']} m, "
                               f"drones {len(self.relays)}")

    def _goal_cb(self, i, m: PoseStamped):
        self.frame[i] = m.header.frame_id or 'world'
        wp = self.relays[i].on_goal((m.pose.position.x, m.pose.position.y, m.pose.position.z))
        self._send(i, wp)
        self._log_wp(i)

    def _odom_cb(self, i, m: Odometry):
        wp = self.relays[i].on_odom((m.pose.pose.position.x, m.pose.pose.position.y))
        self._send(i, wp)
        self._log_wp(i)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _log_wp(self, i):
        """relay_wp.csv rows of the relay's events (diagnosis only)."""
        r = self.relays[i]
        if not self.wp_csv:
            r.events.clear()
            return
        self._write_wp(self.wplog[i].drain(self._now(), r))

    def _status(self):
        if not self.wp_csv:
            return
        t = self._now()
        self._write_wp([x for x in (self.wplog[i].status(t, self.relays[i]) for i in self.relays)
                        if x is not None])

    def _write_wp(self, rows):
        """relay_wp.csv is diagnosis only: a write error turns it off (one warning) and never reaches
        rclpy.spin, so the relay keeps running exactly as without the log."""
        if not rows or not self.wp_csv:
            return
        try:
            self.wp_writer.writerows(rows)
            self.wp_csv.flush()
        except (OSError, ValueError) as e:
            f, self.wp_csv = self.wp_csv, None
            for r in self.relays.values():
                r.events.clear()
            try:
                f.close()
            except (OSError, ValueError):
                pass
            self.get_logger().warn(f"relay_wp.csv write failed ({type(e).__name__}: {e}); waypoint log off "
                                   f"for the rest of this run, relay.csv and the relay itself unaffected")

    def _send(self, i, wp):
        if wp is None:
            return
        r = self.relays[i]
        if r.last_plan is not None and r.last_plan is not self.logged[i]:
            self.logged[i] = r.last_plan
            self._log_plan(i, r.last_plan)
        msg = PoseStamped()
        msg.header.frame_id = self.frame[i]
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, wp)
        msg.pose.orientation.w = 1.0
        self.out[i] = [msg, self.republish]
        self._tick_one(i)

    def _log_plan(self, i, lp):
        if not lp['found']:
            self.get_logger().warn(f"drone_{i}: no A* path to ({lp['goal'][0]:.1f}, {lp['goal'][1]:.1f}), "
                                   f"goal sent straight to the planner")
        else:
            self.get_logger().info(f"drone_{i}: goal ({lp['goal'][0]:.1f}, {lp['goal'][1]:.1f}) "
                                   f"{lp['n_wp']} waypoints, path {lp['path_m']:.1f} m, straight {lp['straight_m']:.1f} m")
        if self.csv:
            self.writer.writerow(plan_row(self._now(), i, lp))
            self.csv.flush()

    def _tick_one(self, i):
        o = self.out[i]
        if o and o[1] > 0:
            o[0].header.stamp = self.get_clock().now().to_msg()
            self.pubs[i].publish(o[0])
            o[1] -= 1

    def _tick(self):
        for i in self.relays:
            self._tick_one(i)


def main():
    rclpy.init()
    node = WaypointRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for f in (node.csv, node.wp_csv):
            if f:
                f.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
