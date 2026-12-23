"""waypoint_relay and odom_rate_logger node wiring with a minimal stand-in for rclpy and the message
types (no ROS here): relay.csv keeps one row per plan, relay_wp.csv and the odom position columns are
written by the nodes themselves."""
import csv
import importlib
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

WALL = {'type': 'prism', 'h': 10.0, 'poly': [[-2, -15], [2, -15], [2, 20], [-2, 20]]}


class _NS(types.SimpleNamespace):
    pass


def _pose():
    return _NS(header=_NS(frame_id='', stamp=None),
               pose=_NS(position=_NS(x=0.0, y=0.0, z=0.0), orientation=_NS(w=0.0)))


class _Pub:
    def __init__(self):
        self.sent = []

    def publish(self, m):
        self.sent.append((m.pose.position.x, m.pose.position.y, m.pose.position.z))


@pytest.fixture
def ros(monkeypatch):
    """Stub rclpy, geometry_msgs and nav_msgs; returns (params, clock, nodes)."""
    params, clock, nodes = {}, [100.0], []

    class Node:
        def __init__(self, name):
            self.subs, self.pubs, self.timers = {}, {}, []
            nodes.append(self)

        def declare_parameter(self, k, v):
            return _NS(value=params.get(k, v))

        def create_subscription(self, typ, topic, cb, qos):
            self.subs[topic] = cb

        def create_publisher(self, typ, topic, qos):
            self.pubs[topic] = _Pub()
            return self.pubs[topic]

        def create_timer(self, period, cb):
            self.timers.append((period, cb))

        def get_clock(self):
            return _NS(now=lambda: _NS(nanoseconds=int(clock[0] * 1e9), to_msg=lambda: None))

        def get_logger(self):
            if not hasattr(self, 'warns'):
                self.warns = []
            return _NS(info=lambda *a: None, warn=self.warns.append)

        def destroy_node(self):
            pass
    mods = {
        'rclpy': _NS(init=lambda: None, ok=lambda: False, shutdown=lambda: None, spin=lambda n: None),
        'rclpy.node': _NS(Node=Node),
        'rclpy.qos': _NS(QoSProfile=lambda **k: None, QoSHistoryPolicy=_NS(KEEP_LAST=1),
                         QoSReliabilityPolicy=_NS(RELIABLE=1), QoSDurabilityPolicy=_NS(TRANSIENT_LOCAL=1,
                                                                                         VOLATILE=2)),
        'geometry_msgs': _NS(), 'geometry_msgs.msg': _NS(PoseStamped=_pose),
        'nav_msgs': _NS(), 'nav_msgs.msg': _NS(Odometry=lambda: None),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    for k in ('real_map.waypoint_relay', 'real_map.odom_rate_logger'):
        sys.modules.pop(k, None)
    yield params, clock, nodes
    for k in ('real_map.waypoint_relay', 'real_map.odom_rate_logger'):
        sys.modules.pop(k, None)


def _odom(x, y, z=5.0):
    return _NS(pose=_NS(pose=_NS(position=_NS(x=x, y=y, z=z))))


def _goal(x, y, z=5.0):
    g = _pose()
    g.header.frame_id = 'world'
    g.pose.position.x, g.pose.position.y, g.pose.position.z = x, y, z
    return g


def _read(path):
    with open(path, newline='') as f:
        return list(csv.reader(f))


def test_waypoint_relay_writes_relay_wp_next_to_relay_csv(ros, tmp_path):
    params, clock, nodes = ros
    scene = tmp_path / 'scene'
    scene.mkdir()
    (scene / 'scene.yaml').write_text('name: t\nmap_size_x: 60\nmap_size_y: 40\n')
    (scene / 'objects.json').write_text(json.dumps({'objects': [WALL]}))
    rundir = tmp_path / 'attempt_1'
    params.update(scene_dir=str(scene), num_drones=1, log_csv=str(rundir / 'relay.csv'))
    W = importlib.import_module('real_map.waypoint_relay')
    from real_map.relay_logic import CSV_COLS, WP_COLS
    node = W.WaypointRelay()
    odom, goal = node.subs['/drone_0_visual_slam/odom'], node.subs['/drone_0/goal']
    pub = node.pubs['/drone_0/goal_wp']
    status = [cb for period, cb in node.timers if period == 5.0]
    assert len(status) == 1 and any(period == 0.1 for period, _ in node.timers)
    odom(_odom(-20.0, 0.0))
    goal(_goal(20.0, 0.0))
    clock[0] = 105.0
    status[0]()
    for _ in range(50):                             # fly onto each published waypoint
        clock[0] += 1.0
        x, y, _z = pub.sent[-1]
        odom(_odom(x, y))
    status[0]()                                     # goal reached: no status row
    goal(_goal(-20.0, -18.5))                       # a second goal: a second relay.csv row
    node.csv.flush()
    node.wp_csv.flush()
    rel = _read(rundir / 'relay.csv')
    assert rel[0] == CSV_COLS and len(rel) == 3     # one row per plan, nothing else
    assert all(len(r) == len(CSV_COLS) for r in rel)
    wp = _read(rundir / 'relay_wp.csv')
    assert wp[0] == WP_COLS
    ev = [r[2] for r in wp[1:]]
    assert ev[:2] == ['goal_received', 'wp_sent'] and ev[2] == 'status'
    assert 'wp_switch_reached' in ev and 'final_wp_sent' in ev and 'goal_reached' in ev
    assert ev.count('status') == 1 and ev[-2:] == ['goal_received', 'wp_sent']
    st = dict(zip(WP_COLS, wp[1 + ev.index('status')]))
    assert st['t_ros'] == '105.000' and st['wp_index'] == '0' and st['since_switch_s'] == '5.0'


def test_waypoint_relay_without_log_csv_writes_nothing(ros, tmp_path):
    params, clock, nodes = ros
    scene = tmp_path / 'scene'
    scene.mkdir()
    (scene / 'scene.yaml').write_text('map_size_x: 60\nmap_size_y: 40\n')
    (scene / 'objects.json').write_text(json.dumps({'objects': [WALL]}))
    params.update(scene_dir=str(scene), num_drones=1)
    W = importlib.import_module('real_map.waypoint_relay')
    node = W.WaypointRelay()
    node.subs['/drone_0_visual_slam/odom'](_odom(-20.0, 0.0))
    node.subs['/drone_0/goal'](_goal(20.0, 0.0))
    assert node.csv is None and node.wp_csv is None
    assert node.relays[0].events == []              # drained, so the list does not grow
    assert os.listdir(tmp_path) == ['scene']


def test_odom_rate_logger_writes_the_latest_position(ros, tmp_path):
    params, clock, nodes = ros
    params.update(num_drones=2, log_csv=str(tmp_path / 'odom_rate.csv'))
    O = importlib.import_module('real_map.odom_rate_logger')
    node = O.OdomRateLogger()
    node.subs['/drone_0_visual_slam/odom'](_odom(1.0, 2.0, 3.0))
    node.subs['/drone_0_visual_slam/odom'](_odom(1.5, 2.5, 5.0))
    tick = node.timers[0][1]
    tick()
    node.csv.flush()
    rows = _read(tmp_path / 'odom_rate.csv')
    assert rows[0] == ['t_wall', 'drone', 'hz', 'x', 'y', 'z']
    assert rows[1][1:] == ['0', '0.4', '1.5', '2.5', '5.0']
    assert rows[2][1:] == ['1', '0.0', '', '', '']


class _BrokenWriter:
    def __init__(self, exc):
        self.exc, self.calls = exc, 0

    def writerows(self, rows):
        self.calls += 1
        raise self.exc


def _fly(node, clock):
    odom, goal = node.subs['/drone_0_visual_slam/odom'], node.subs['/drone_0/goal']
    status = [cb for period, cb in node.timers if period == 5.0][0]
    pub = node.pubs['/drone_0/goal_wp']
    odom(_odom(-20.0, 0.0))
    goal(_goal(20.0, 0.0))
    for _ in range(40):
        clock[0] += 1.0
        status()
        x, y, _z = pub.sent[-1]
        odom(_odom(x, y))
    goal(_goal(-20.0, -18.5))
    for _ in range(40):
        clock[0] += 1.0
        x, y, _z = pub.sent[-1]
        odom(_odom(x, y))
    return list(pub.sent)


@pytest.mark.parametrize('exc', [OSError(28, 'No space left on device'), ValueError('I/O operation on closed file')])
def test_relay_wp_write_error_disables_that_log_and_the_relay_goes_on(ros, tmp_path, exc):
    # review I-2: an error writing relay_wp.csv must not end rclpy.spin or change what is published
    params, clock, nodes = ros
    scene = tmp_path / 'scene'
    scene.mkdir()
    (scene / 'scene.yaml').write_text('map_size_x: 60\nmap_size_y: 40\n')
    (scene / 'objects.json').write_text(json.dumps({'objects': [WALL]}))
    W = importlib.import_module('real_map.waypoint_relay')
    params.update(scene_dir=str(scene), num_drones=1, log_csv=str(tmp_path / 'ok' / 'relay.csv'))
    good = _fly(W.WaypointRelay(), clock)
    params.update(log_csv=str(tmp_path / 'bad' / 'relay.csv'))
    node = W.WaypointRelay()
    broken = _BrokenWriter(exc)
    node.wp_writer = broken
    assert _fly(node, clock) == good                          # same waypoints published, no exception
    assert broken.calls == 1                                  # disabled after the first error
    assert node.wp_csv is None and node.relays[0].events == []
    assert len([w for w in node.warns if 'relay_wp.csv' in w]) == 1
    node.csv.flush()
    rel = _read(tmp_path / 'bad' / 'relay.csv')
    ok = _read(tmp_path / 'ok' / 'relay.csv')
    same = lambda r: r[1:10] + r[11:]  # noqa: E731   (t_ros and the measured plan_ms differ between runs)
    assert len(rel) == len(ok) == 3 and [same(r) for r in rel] == [same(r) for r in ok]   # relay.csv unchanged
