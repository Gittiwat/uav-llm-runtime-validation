"""diagnose_run.py on a synthetic attempt folder (print-only VM diagnosis of a stuck drone)."""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'real_map'))
import diagnose_run as G  # noqa: E402
from real_map.odom_rate_logic import CSV_COLS as ODOM_COLS  # noqa: E402
from real_map.relay_logic import CSV_COLS as RELAY_COLS, WP_COLS  # noqa: E402

T0 = 1795850000.0


def _write(path, cols, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def wp(t, drone, event, idx, n, wx, wy, dx, dy, dist, since, gx, gy):
    return [f'{T0 + t:.3f}', drone, event, idx, n, wx, wy, dx, dy, dist, since, gx, gy]


def synth(folder):
    """drone 0 flies its 2 waypoints and reaches its goal; drone 2 stops 40 m short of waypoint 3 of 5
    for 300 s (status rows keep coming, the distance does not fall); drone 1 has no goal."""
    os.makedirs(folder)
    _write(os.path.join(folder, 'relay.csv'), RELAY_COLS, [
        [f'{T0 + 3:.3f}', 0, 50.0, 0.0, 5.0, -195.0, -39.0, 250.0, 260.0, 2, 4.0, 1],
        [f'{T0 + 3:.3f}', 2, 108.78, -13.04, 5.0, -195.0, -33.0, 190.0, 198.0, 5, 6.5, 1]])
    rows = [wp(3, 0, 'goal_received', 0, 2, 0.0, -10.0, -195.0, -39.0, 196.0, '', 50.0, 0.0),
            wp(3, 0, 'wp_sent', 0, 2, 0.0, -10.0, -195.0, -39.0, 196.0, 0.0, 50.0, 0.0),
            wp(3, 2, 'goal_received', 0, 5, -150.0, -30.0, -195.0, -33.0, 45.1, '', 108.78, -13.04),
            wp(3, 2, 'wp_sent', 0, 5, -150.0, -30.0, -195.0, -33.0, 45.1, 0.0, 108.78, -13.04)]
    for k, (d2, sw) in enumerate([(40.0, None), (20.0, 1), (5.0, 2), (40.0, 3)]):
        t = 30 + 30 * k
        if sw:
            rows.append(wp(t, 2, 'wp_switch_early', sw, 5, 10.0 * sw, -20.0, 0.0, 0.0, d2, 0.0, 108.78, -13.04))
    rows += [wp(100, 0, 'wp_switch_reached', 1, 2, 50.0, 0.0, 0.0, -10.0, 51.0, 0.0, 50.0, 0.0),
             wp(100, 0, 'final_wp_sent', 1, 2, 50.0, 0.0, 0.0, -10.0, 51.0, 0.0, 50.0, 0.0),
             wp(160, 0, 'goal_reached', 1, 2, 50.0, 0.0, 49.8, 0.0, 0.2, 60.0, 50.0, 0.0)]
    # drone 2 on waypoint 3 from t=120: distance 40 m, then hovering between 39.8 and 40.3 m until t=420
    for k, t in enumerate(range(125, 425, 5)):
        rows.append(wp(t, 2, 'status', 3, 5, 30.0, -20.0, 10.0, 15.0, 40.0 + (0.3 if k % 2 else -0.2),
                       t - 120, 108.78, -13.04))
    rows.sort(key=lambda r: float(r[0]))
    _write(os.path.join(folder, 'relay_wp.csv'), WP_COLS, rows)
    _write(os.path.join(folder, 'odom_rate.csv'), ODOM_COLS, [
        [f'{T0 + 420:.3f}', 0, 30.0, 49.8, 0.0, 5.0], [f'{T0 + 420:.3f}', 1, 30.0, -195.0, -36.0, 0.1],
        [f'{T0 + 420:.3f}', 2, 30.0, 10.0, 15.0, 5.0]])
    hdr = ['time', 'wall_clock', 'event_type', 'drone_id', 'target_id', 'extra']
    _write(os.path.join(folder, 'events.csv'), hdr, [
        ['0.000', f'{T0:.3f}', 'START', '', '', '{}'],
        ['3.000', f'{T0 + 3:.3f}', 'ASSIGN', 0, 4, json.dumps({})],
        ['3.000', f'{T0 + 3:.3f}', 'ASSIGN', 2, 10, json.dumps({})],
        ['160.0', f'{T0 + 160:.3f}', 'REACHED', 0, 4, json.dumps({})],
        ['1800.0', f'{T0 + 1800:.3f}', 'ABORT', '', '', json.dumps({'reason': 'max_run'})]])
    return folder


def test_flags_only_the_drone_whose_distance_stopped_falling(tmp_path, capsys):
    folder = synth(str(tmp_path / 'attempt_1'))
    before = sorted(os.listdir(folder))
    assert G.main([folder]) == 0
    out = capsys.readouterr().out
    assert sorted(os.listdir(folder)) == before                  # print-only
    assert 'STUCK drone 2' in out and 'STUCK drone 0' not in out and 'STUCK drone 1' not in out
    stuck = [l for l in out.splitlines() if 'STUCK drone 2' in l][0]
    assert 'waypoint 3/5' in stuck and 'not decreased for 300 s' in stuck
    assert '== drone 0' in out and '== drone 2' in out
    assert 'goal_reached' in out and 'wp_switch_early' in out
    assert 'ASSIGN target 10' in out and 'ABORT' in out
    d2 = out.split('== drone 2')[1]
    assert 'last position (10.0, 15.0, 5.0)' in d2 and 'distance to waypoint 40.3 m' in d2


def test_stall_measures_time_since_the_last_real_decrease():
    rows = [{'t': 0.0, 'event': 'wp_sent', 'seg': 1, 'dist': 100.0},
            {'t': 50.0, 'event': 'status', 'seg': 1, 'dist': 60.0},
            {'t': 100.0, 'event': 'status', 'seg': 1, 'dist': 59.8},    # < 0.5 m: not progress
            {'t': 171.0, 'event': 'status', 'seg': 1, 'dist': 61.0}]
    assert G.stall(rows) == (121.0, 60.0, 50.0)
    assert G.stall(rows[:3]) == (50.0, 60.0, 50.0)


def test_missing_relay_wp_is_reported_not_fatal(tmp_path, capsys):
    folder = str(tmp_path / 'a')
    os.makedirs(folder)
    _write(os.path.join(folder, 'relay.csv'), RELAY_COLS, [])
    assert G.main([folder]) == 0
    assert 'relay_wp.csv missing' in capsys.readouterr().out
    assert G.main([str(tmp_path / 'nope')]) == 2


# ----------------------------------------------------------------- review I-1: a parked drone after REACHED
def parked(folder, reached=True):
    """drone 0 flies to its one-waypoint goal (50, 0), the orchestrator logs REACHED at t=150 while the
    relay sees it 0.7 m off (no relay goal_reached), and it hovers there for 300 s more."""
    os.makedirs(folder)
    _write(os.path.join(folder, 'relay.csv'), RELAY_COLS,
           [[f'{T0 + 3:.3f}', 0, 50.0, 0.0, 5.0, -195.0, -39.0, 245.0, 245.0, 1, 1.0, 1]])
    rows = [wp(3, 0, 'goal_received', 0, 1, 50.0, 0.0, -195.0, -39.0, 248.0, '', 50.0, 0.0),
            wp(3, 0, 'wp_sent', 0, 1, 50.0, 0.0, -195.0, -39.0, 248.0, 0.0, 50.0, 0.0),
            wp(3, 0, 'final_wp_sent', 0, 1, 50.0, 0.0, -195.0, -39.0, 248.0, 0.0, 50.0, 0.0)]
    for t in range(5, 455, 5):
        d = max(0.7, 248.0 - 2.0 * t)
        rows.append(wp(t, 0, 'status', 0, 1, 50.0, 0.0, 50.0 - d, 0.0, d, t - 3, 50.0, 0.0))
    _write(os.path.join(folder, 'relay_wp.csv'), WP_COLS, rows)
    hdr = ['time', 'wall_clock', 'event_type', 'drone_id', 'target_id', 'target_x', 'target_y', 'extra']
    ev = [['0.000', f'{T0:.3f}', 'START', '', '', '', '', '{}'],
          ['3.000', f'{T0 + 3:.3f}', 'ASSIGN', 0, 4, 50.0, 0.0, '{}']]
    if reached:
        ev.append(['150.0', f'{T0 + 150:.3f}', 'REACHED', 0, 4, 50.0, 0.0, '{}'])
    _write(os.path.join(folder, 'events.csv'), hdr, ev)
    return folder


def test_parked_drone_after_reached_is_not_flagged(tmp_path, capsys):
    assert G.main([parked(str(tmp_path / 'a'))]) == 0
    out = capsys.readouterr().out
    assert 'STUCK' not in out and 'STALLED' not in out
    assert 'no drone without progress' in out


def test_same_hover_without_reached_is_still_flagged(tmp_path, capsys):
    assert G.main([parked(str(tmp_path / 'b'), reached=False)]) == 0
    assert 'STUCK drone 0' in capsys.readouterr().out


def test_reached_of_another_goal_does_not_hide_a_stuck_drone(tmp_path, capsys):
    folder = parked(str(tmp_path / 'c'))             # REACHED is for target 4 at (50, 0); move the goal away
    p = os.path.join(folder, 'relay_wp.csv')
    rows = list(csv.reader(open(p)))
    for r in rows[1:]:
        r[11], r[5] = '80.0', '80.0'                  # goal and waypoint now (80, 0): not the reached target
    _write(p, rows[0], rows[1:])
    assert G.main([folder]) == 0
    assert 'STUCK drone 0' in capsys.readouterr().out
