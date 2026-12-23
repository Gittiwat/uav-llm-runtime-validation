#!/usr/bin/env python3
"""Offline diagnosis of one attempt folder: where did a drone get stuck? Print-only, writes nothing.

  python3 diagnose_run.py ~/drone_ws/stage6_runs/vmcheck/runs/<run_id>/attempt_1

Reads relay.csv (goals the relay planned), relay_wp.csv (waypoint events and the 5 s status rows),
odom_rate.csv (latest position per drone every 5 s) and events.csv (orchestrator ASSIGN/REACHED and
the terminal row), whichever exist. Per drone it prints the goals, the waypoint timeline (status rows
are counted, not listed), the last relay_wp row and the last known position, and flags every
waypoint whose distance (relay_wp dist_to_wp) has not decreased by more than 0.5 m for more than
120 s: 'STUCK' when that is the drone's last waypoint and the goal was not reached, 'STALLED' when
the drone later moved on. Rows after the orchestrator's REACHED of the same drone and goal (target
within 1 m of the relay goal; target position from the REACHED row, else from that target's ASSIGN)
are not counted, so a drone parked a little off its final waypoint is not flagged. Times are seconds after the events.csv START row (else the first time
seen). Exit code 0, or 2 when the folder does not exist.
"""
import argparse
import csv
import os
import sys

STALL_S = 120.0
PROGRESS_M = 0.5
GOAL_MATCH_M = 1.0      # an orchestrator REACHED target and a relay goal are the same within this
NEW_SEGMENT = ('goal_received', 'wp_sent', 'wp_switch_reached', 'wp_switch_early')


def _read(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    with open(path, newline='', errors='ignore') as f:
        return list(csv.DictReader(f))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def stall(rows):
    """(seconds without progress at the last row, best distance, time of best) for the rows of one
    waypoint, in time order; progress = a distance more than PROGRESS_M below the best so far."""
    best = t_best = None
    last_t = None
    for r in rows:
        d = r.get('dist')
        if d is None:
            continue
        if best is None or d < best - PROGRESS_M:
            best, t_best = d, r['t']
        last_t = r['t']
    if best is None:
        return 0.0, None, None
    return last_t - t_best, best, t_best


def until_reached(seg, reached):
    """The rows of one segment up to the earliest orchestrator REACHED of the same goal (if any)."""
    if not seg:
        return seg
    gx, gy = _f(seg[0]['goal_x']), _f(seg[0]['goal_y'])
    ts = [t for t, xy in reached or [] if xy and gx is not None and gy is not None and t >= seg[0]['t']
          and ((xy[0] - gx) ** 2 + (xy[1] - gy) ** 2) ** 0.5 <= GOAL_MATCH_M]
    return [r for r in seg if r['t'] <= min(ts)] if ts else seg


def segments(rows):
    """Split one drone's relay_wp rows into waypoint segments (a new one at every goal or waypoint sent)."""
    segs, cur, key = [], None, None
    for r in rows:
        k = (r['goal_x'], r['goal_y'], r['wp_index'])
        if cur is None or r['event'] in NEW_SEGMENT or k != key:
            cur = []
            segs.append(cur)
            key = k
        cur.append(r)
    return segs


def analyse(folder):
    relay = _read(os.path.join(folder, 'relay.csv'))
    wp = _read(os.path.join(folder, 'relay_wp.csv'))
    odom = _read(os.path.join(folder, 'odom_rate.csv'))
    ev = _read(os.path.join(folder, 'events.csv'))
    t0 = None
    for r in ev or []:
        if r.get('event_type') == 'START':
            t0 = _f(r.get('wall_clock'))
            break
    times = [_f(r.get('t_ros')) for r in (relay or []) + (wp or [])] + [_f(r.get('t_wall')) for r in odom or []]
    times = [t for t in times if t is not None]
    if t0 is None:
        t0 = min(times) if times else 0.0
    d = {}

    def drone(i):
        return d.setdefault(i, {'goals': [], 'wp': [], 'odom': [], 'orch': []})
    for r in relay or []:
        i = _i(r.get('drone'))
        if i is not None:
            drone(i)['goals'].append(r)
    for r in wp or []:
        i = _i(r.get('drone'))
        if i is None:
            continue
        drone(i)['wp'].append({'t': (_f(r.get('t_ros')) or 0.0) - t0, 'event': r.get('event', ''),
                               'wp_index': r.get('wp_index', ''), 'n_wp': r.get('n_wp', ''),
                               'wp_x': r.get('wp_x', ''), 'wp_y': r.get('wp_y', ''),
                               'drone_x': r.get('drone_x', ''), 'drone_y': r.get('drone_y', ''),
                               'dist': _f(r.get('dist_to_wp')), 'since': _f(r.get('since_switch_s')),
                               'goal_x': r.get('goal_x', ''), 'goal_y': r.get('goal_y', '')})
    for r in odom or []:
        i = _i(r.get('drone'))
        if i is not None:
            drone(i)['odom'].append(r)
    terminal = None
    target_xy = {}                        # (drone, target_id) -> (x, y) of its latest ASSIGN
    for r in ev or []:
        et = r.get('event_type')
        i = _i(r.get('drone_id'))
        t = (_f(r.get('wall_clock')) or t0) - t0
        if et in ('ASSIGN', 'REACHED') and i is not None:
            tid = r.get('target_id', '')
            drone(i)['orch'].append((t, et, tid))
            xy = (_f(r.get('target_x')), _f(r.get('target_y')))
            if et == 'ASSIGN' and None not in xy:
                target_xy[(i, tid)] = xy
            if et == 'REACHED':
                xy = xy if None not in xy else target_xy.get((i, tid))
                drone(i).setdefault('reached', []).append((t, xy))
        elif et in ('COMPLETE', 'ABORT'):
            terminal = (t, et, r.get('extra', ''))
    return {'t0': t0, 'drones': d, 'terminal': terminal, 'have': {
        'relay.csv': relay is not None, 'relay_wp.csv': wp is not None, 'odom_rate.csv': odom is not None,
        'events.csv': ev is not None}}


def report(a, say=print):
    say(f"files: " + ', '.join(f"{k} {'ok' if v else 'missing'}" for k, v in a['have'].items()))
    if not a['have']['relay_wp.csv']:
        say('relay_wp.csv missing: no waypoint timeline (folder from before the relay logged waypoints?)')
    if a['terminal']:
        t, et, extra = a['terminal']
        say(f"terminal: {et} at t+{t:.1f} s {extra}")
    flags = []
    for i in sorted(a['drones']):
        x = a['drones'][i]
        say(f"\n== drone {i}")
        lines = []                       # (time, order, text): one timeline in time order
        for t, et, tid in x['orch']:
            lines.append((t, 0, f"orchestrator {et} target {tid}"))
        for g in x['goals']:
            t = (_f(g.get('t_ros')) or a['t0']) - a['t0']
            lines.append((t, 1, f"relay goal ({g.get('goal_x')}, {g.get('goal_y')}) path {g.get('path_m')} m, "
                                f"{g.get('n_wp')} waypoints, straight {g.get('straight_m')} m, found {g.get('found')}"))
        if not x['goals'] and not x['wp']:
            say('  no goal in relay.csv or relay_wp.csv')
        n_status = 0
        for r in x['wp']:
            if r['event'] == 'status':
                n_status += 1
                continue
            dist = f"{r['dist']:.1f} m" if r['dist'] is not None else '-'
            lines.append((r['t'], 2, f"{r['event']:18s} waypoint {r['wp_index']}/{r['n_wp']} ({r['wp_x']}, "
                                     f"{r['wp_y']}) drone ({r['drone_x']}, {r['drone_y']}) distance {dist}"))
        for t, _o, text in sorted(lines, key=lambda v: (v[0], v[1])):
            say(f"  t+{t:8.1f}  {text}")
        if x['wp']:
            last = [r for r in x['wp'] if r['dist'] is not None]
            say(f"  status rows: {n_status}")
            if last:
                r = last[-1]
                since = f", since switch {r['since']:.0f} s" if r['since'] is not None else ''
                say(f"  last relay_wp row: t+{r['t']:.1f} {r['event']} waypoint {r['wp_index']}/{r['n_wp']} "
                    f"distance to waypoint {r['dist']:.1f} m{since}, drone ({r['drone_x']}, {r['drone_y']})")
        pos = [r for r in x['odom'] if (r.get('x') or '') != '']
        if pos:
            r = pos[-1]
            t = (_f(r.get('t_wall')) or a['t0']) - a['t0']
            say(f"  last position ({_f(r['x'])}, {_f(r['y'])}, {_f(r['z'])}) at t+{t:.1f} s (odom_rate.csv, "
                f"hz {r.get('hz')})")
        elif x['wp']:
            r = [w for w in x['wp'] if w['drone_x'] != ''][-1:] or [None]
            if r[0]:
                say(f"  last position ({r[0]['drone_x']}, {r[0]['drone_y']}) at t+{r[0]['t']:.1f} s (relay_wp.csv)")
        segs = segments(x['wp'])
        for k, s in enumerate(segs):
            if any(r['event'] == 'goal_reached' for r in s):
                continue
            no, best, tb = stall(until_reached(s, x.get('reached')))
            if no > STALL_S:
                r = s[-1]
                kind = 'STUCK' if k == len(segs) - 1 else 'STALLED'
                line = (f"{kind} drone {i}: distance to waypoint {r['wp_index']}/{r['n_wp']} ({r['wp_x']}, "
                        f"{r['wp_y']}) not decreased for {no:.0f} s (best {best:.1f} m at t+{tb:.0f} s, last "
                        f"{[w for w in s if w['dist'] is not None][-1]['dist']:.1f} m at t+{r['t']:.0f} s)"
                        + ('' if kind == 'STUCK' else '; the drone later moved on'))
                flags.append(line)
                say('  ' + line)
    say('\n' + ('\n'.join(flags) if flags else f'no drone without progress for more than {STALL_S:.0f} s'))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='an attempt folder (runs/<run_id>/attempt_<k>)')
    a = ap.parse_args(argv)
    folder = os.path.expanduser(a.folder)
    if not os.path.isdir(folder):
        print(f'{folder}: not a folder', file=sys.stderr)
        return 2
    report(analyse(folder))
    return 0


if __name__ == '__main__':
    sys.exit(main())
