import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from real_map.global_path import build_grid  # noqa: E402
from real_map.relay_logic import DroneRelay  # noqa: E402

SX, SY = 60.0, 40.0
WALL = {'type': 'prism', 'h': 10.0, 'poly': [[-2, -15], [2, -15], [2, 20], [-2, 20]]}
BOX = [
    {'type': 'prism', 'h': 10, 'poly': [[14, -6], [26, -6], [26, -5], [14, -5]]},
    {'type': 'prism', 'h': 10, 'poly': [[14, 5], [26, 5], [26, 6], [14, 6]]},
    {'type': 'prism', 'h': 10, 'poly': [[14, -6], [15, -6], [15, 6], [14, 6]]},
    {'type': 'prism', 'h': 10, 'poly': [[25, -6], [26, -6], [26, 6], [25, 6]]},
]


def relay(objs=(WALL,)):
    return DroneRelay(build_grid(list(objs), SX, SY, 1.0, 3.0), switch_radius=3.0, goal_tol=0.1)


def follow(r, first):
    """Feed each published waypoint back as odom; return the list of published waypoints."""
    out, wp = [first], first
    while True:
        nxt = r.on_odom((wp[0], wp[1]))
        if nxt is None:
            return out
        out.append(nxt)
        wp = nxt


def test_duplicate_goal_ignored():
    r = relay()
    r.on_odom((-20.0, 0.0))
    assert r.on_goal((20.0, 0.0, 5.0)) is not None
    assert r.on_goal((20.0, 0.0, 5.0)) is None
    assert r.on_goal((20.05, 0.0, 5.0)) is None


def test_hover_goal_passthrough():
    r = relay()
    r.on_odom((-20.0, 0.0))
    assert r.on_goal((-20.5, 0.0, 5.0)) == (-20.5, 0.0, 5.0)
    assert r.last_plan['n_wp'] == 1


def test_switches_to_next_waypoint():
    r = relay()
    r.on_odom((-20.0, 0.0))
    first = r.on_goal((20.0, 0.0, 5.0))
    pub = follow(r, first)
    assert len(pub) >= 2
    assert pub[1] != pub[0]
    assert pub[-1] == (20.0, 0.0, 5.0)
    assert r.on_odom((20.0, 0.0)) is None


def test_new_goal_replans():
    r = relay()
    r.on_odom((-20.0, 0.0))
    first = r.on_goal((20.0, 0.0, 5.0))
    r.on_odom((first[0], first[1]))
    pos = (first[0], first[1])
    wp = r.on_goal((-20.0, -18.5, 5.0))
    assert wp is not None
    assert r.last_plan['start'] == pos
    assert r.last_plan['goal'] == (-20.0, -18.5, 5.0)
    assert follow(r, wp)[-1] == (-20.0, -18.5, 5.0)


def test_goal_before_odom_held():
    r = relay()
    assert r.on_goal((20.0, 0.0, 5.0)) is None
    assert r.on_odom((-20.0, 0.0)) is not None


def test_no_path_passes_goal():
    r = relay(BOX)
    r.on_odom((-20.0, 0.0))
    assert r.on_goal((20.0, 0.0, 5.0)) == (20.0, 0.0, 5.0)
    assert r.last_plan['found'] is False


def test_waypoints_use_goal_z():
    r = relay()
    r.on_odom((-20.0, 0.0))
    pub = follow(r, r.on_goal((20.0, 0.0, 5.0)))
    assert all(w[2] == 5.0 for w in pub)


def test_no_switch_while_next_leg_cuts_margin():
    from real_map.global_path import segment_free
    r = relay()
    r.on_odom((-20.0, 0.0))
    w0 = r.on_goal((20.0, 0.0, 5.0))
    w1 = r.path[1]
    # a point 2.5 m before w0, on the way from the start, from which flying to w1 would cut the corner
    dx, dy = -20.0 - w0[0], 0.0 - w0[1]
    n = (dx * dx + dy * dy) ** 0.5
    pos = (w0[0] + 2.5 * dx / n, w0[1] + 2.5 * dy / n)
    assert not segment_free(r.grid, pos, (w1[0], w1[1]))   # precondition of the scenario
    assert r.on_odom(pos) is None
    assert r.on_odom((w0[0], w0[1])) == w1


def test_open_log_creates_folder_and_header_once(tmp_path):
    from real_map.relay_logic import open_log, CSV_COLS
    p = tmp_path / 'new_dir' / 'relay.csv'
    f, w = open_log(str(p))
    w.writerow(['x'] * len(CSV_COLS))
    f.close()
    f, w = open_log(str(p))
    f.close()
    lines = p.read_text().splitlines()
    assert lines[0] == ','.join(CSV_COLS)
    assert len(lines) == 2


# ---------------------------------------------------------------- waypoint log (relay_wp.csv), diagnosis only
import csv  # noqa: E402
import math  # noqa: E402

from real_map.relay_logic import (CSV_COLS, WP_COLS, WpLogger, open_wp_log, plan_row,  # noqa: E402
                                  wp_log_path)


def rows_of(log, t, r):
    return [dict(zip(WP_COLS, x)) for x in log.drain(t, r)]


def test_relay_csv_columns_and_row_format_unchanged():
    assert CSV_COLS == ['t_ros', 'drone', 'goal_x', 'goal_y', 'goal_z', 'start_x', 'start_y',
                        'straight_m', 'path_m', 'n_wp', 'plan_ms', 'found']
    lp = {'goal': (20.0, 0.0, 5.0), 'start': (-20.12345, 0.98765), 'straight_m': 40.123456,
          'path_m': 52.987654, 'n_wp': 4, 'plan_ms': 12.345, 'found': True}
    # the expression waypoint_relay._log_plan wrote before this change
    old = [f'{12.5:.3f}', 2, 20.0, 0.0, 5.0, round(-20.12345, 3), round(0.98765, 3), round(40.123456, 3),
           round(52.987654, 3), 4, round(12.345, 1), int(True)]
    assert plan_row(12.5, 2, lp) == old


def test_wp_log_sits_next_to_relay_csv():
    assert wp_log_path('/r/attempt_1/relay.csv') == '/r/attempt_1/relay_wp.csv'
    assert wp_log_path('relay.csv') == 'relay_wp.csv'
    assert wp_log_path('') == ''


def test_wp_events_for_one_goal_followed_to_the_end():
    r = relay()
    log = WpLogger(1)
    r.on_odom((-20.0, 0.0))
    assert log.drain(0.0, r) == []
    first = r.on_goal((20.0, 0.0, 5.0))
    got = rows_of(log, 1.0, r)
    assert [x['event'] for x in got] == ['goal_received', 'wp_sent']
    n = r.last_plan['n_wp']
    assert n >= 2 and all(x['n_wp'] == n and x['wp_index'] == 0 and x['drone'] == 1 for x in got)
    assert (got[1]['wp_x'], got[1]['wp_y']) == (first[0], first[1])
    assert got[1]['dist_to_wp'] == round(math.hypot(first[0] + 20.0, first[1]), 3)
    assert got[1]['since_switch_s'] == 0.0
    events, wp, t = [], first, 1.0
    while True:                                   # the drone flies onto each waypoint
        t += 10.0
        nxt = r.on_odom((wp[0], wp[1]))
        events += rows_of(log, t, r)
        if nxt is None:
            break
        wp = nxt
    kinds = [x['event'] for x in events]
    assert kinds.count('wp_switch_reached') == n - 1
    assert kinds[-2:] == ['final_wp_sent', 'goal_reached']
    assert [x['wp_index'] for x in events if x['event'] == 'wp_switch_reached'] == list(range(1, n))
    assert events[-1]['dist_to_wp'] == 0.0 and events[-1]['wp_index'] == n - 1
    assert log.status(t + 5.0, r) is None                     # reached: no more status rows
    assert r.on_odom((20.0, 0.0)) is None and log.drain(t + 6.0, r) == []    # reported once


def test_wp_switch_early_and_status_rows():
    r = relay([])                                 # open field: every leg is free
    log = WpLogger(0)
    r.on_odom((-20.0, 0.0))
    r.on_goal((20.0, 0.0, 5.0))
    log.drain(0.0, r)
    if r.last_plan['n_wp'] == 1:                  # a free straight line plans one waypoint: force two
        r.path = [(0.0, 0.0, 5.0), (20.0, 0.0, 5.0)]
    st = dict(zip(WP_COLS, log.status(4.0, r)))
    assert st['event'] == 'status' and st['wp_index'] == 0 and st['since_switch_s'] == 4.0
    assert st['dist_to_wp'] == round(math.hypot(r.path[0][0] + 20.0, r.path[0][1]), 3)
    assert (st['drone_x'], st['drone_y']) == (-20.0, 0.0) and st['goal_x'] == 20.0
    w = r.path[0]
    assert r.on_odom((w[0] - 2.0, w[1])) is not None          # 2 m short of it, next leg free: early
    got = rows_of(log, 9.0, r)
    assert got[0]['event'] == 'wp_switch_early' and got[0]['wp_index'] == 1
    st = dict(zip(WP_COLS, log.status(14.0, r)))
    assert st['wp_index'] == 1 and st['since_switch_s'] == 5.0


def test_goal_before_odom_and_duplicate_goal_are_logged():
    r = relay()
    log = WpLogger(0)
    r.on_goal((20.0, 0.0, 5.0))
    got = rows_of(log, 0.0, r)
    assert [x['event'] for x in got] == ['goal_received', 'goal_held']
    assert got[1]['wp_x'] == '' and got[1]['drone_x'] == '' and got[1]['dist_to_wp'] == ''
    st = dict(zip(WP_COLS, log.status(1.0, r)))
    assert st['event'] == 'status' and st['wp_index'] == '' and st['since_switch_s'] == ''
    r.on_odom((-20.0, 0.0))
    assert [x['event'] for x in rows_of(log, 2.0, r)] == ['wp_sent']
    r.on_goal((20.0, 0.0, 5.0))
    assert [x['event'] for x in rows_of(log, 3.0, r)] == ['goal_duplicate']


def test_new_goal_resets_goal_reached():
    r = relay()
    log = WpLogger(0)
    r.on_odom((-20.3, 0.0))
    r.on_goal((-20.0, 0.0, 5.0))                  # hover goal: one waypoint, already within 0.5 m
    assert [x['event'] for x in rows_of(log, 0.0, r)] == ['goal_received', 'wp_sent', 'final_wp_sent',
                                                          'goal_reached']
    r.on_goal((20.0, 0.0, 5.0))
    assert rows_of(log, 1.0, r)[0]['event'] == 'goal_received'
    assert log.status(2.0, r) is not None


def test_logging_does_not_change_what_the_relay_publishes():
    a, b = relay(), relay()
    log = WpLogger(0)
    outs = []
    for rr, drain in ((a, False), (b, True)):
        seq = [rr.on_odom((-20.0, 0.0)), rr.on_goal((20.0, 0.0, 5.0))]
        wp = seq[-1]
        for k in range(30):
            wp = rr.on_odom((wp[0], wp[1])) or wp
            seq.append(wp)
            if drain:
                log.drain(float(k), rr)
                log.status(float(k), rr)
        outs.append(seq)
    assert outs[0] == outs[1]


def test_open_wp_log_header_once(tmp_path):
    p = str(tmp_path / 'a' / 'relay_wp.csv')
    f, w = open_wp_log(p)
    w.writerow([0] * len(WP_COLS))
    f.close()
    f, w = open_wp_log(p)
    f.close()
    rows = list(csv.reader(open(p)))
    assert rows[0] == WP_COLS and len(rows) == 2
    assert WP_COLS == ['t_ros', 'drone', 'event', 'wp_index', 'n_wp', 'wp_x', 'wp_y', 'drone_x', 'drone_y',
                       'dist_to_wp', 'since_switch_s', 'goal_x', 'goal_y']
