"""Per-run quantities read from one Stage 6 run folder (design doc sections 3.4 and 4):
relay.csv joined to the orchestrator's ASSIGN rows (path_m at command time), path metrics
(HR-1b, HR-4), B1 exposure, event timing, decision lag and proposal records for HR-2.
Pure functions on files, no ROS."""
import csv
import json
import math
import os

import numpy as np
import pandas as pd

GOAL_TOL_M = 0.01        # |goal - target| on x and on y for a relay row to belong to an ASSIGN
BACK_S = 1.0             # a relay row may precede the ASSIGN wall clock by at most this
FWD_S = 3.0              # ... and follow it by at most this (pilot lag 0.003-0.366 s, about 8x headroom)
MIN_STRAIGHT_M = 3.0     # path/straight leaves out hover commands (straight < 3 m)
EPS = 1e-9
ANSWER_STATUSES = ('ok', 'parse_fail', 'shape_fail')   # a reply arrived (not timeout/transport/auth)
JOIN_COLS = ['assign_idx', 'time', 'wall_clock', 'drone', 'target_id', 'target_x', 'target_y',
             'dist', 'cap', 'range_violation', 'origin', 'ok_at_submit', 'matched', 'relay_row',
             't_ros', 'lag_s', 'straight_m', 'path_m', 'found', 'superseded']
# rows the orchestrator writes inside one _apply_assignments call after its DECISION row
SAME_PROPOSAL_ROWS = ('ASSIGN', 'EPISODE_END')


# ----------------------------------------------------------------- reading
def read_events(events_csv) -> list:
    """Rows of events.csv as dicts ([] for a missing or empty file)."""
    if not events_csv or not os.path.isfile(events_csv) or os.path.getsize(events_csv) == 0:
        return []
    with open(events_csv, newline='', errors='ignore') as f:
        return list(csv.DictReader(f))


def _rows(x) -> list:
    return x if isinstance(x, list) else read_events(x)


def extra(row: dict) -> dict:
    try:
        v = json.loads(row.get('extra') or '{}')
    except (TypeError, ValueError):
        return {}
    return v if isinstance(v, dict) else {}


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _i(v):
    x = _f(v)
    return None if x is None else int(x)


def terminal_event(rows) -> str:
    """'COMPLETE' or 'ABORT' (the last such row), None if the log has neither."""
    out = None
    for r in _rows(rows):
        if r.get('event_type') in ('COMPLETE', 'ABORT'):
            out = r['event_type']
    return out


def _inject(rows):
    """(index, time) of the first EVENT_INJECT row, or (None, None)."""
    for i, r in enumerate(rows):
        if r.get('event_type') == 'EVENT_INJECT':
            return i, _f(r.get('time'))
    return None, None


def mean_load1(mem_csv) -> float:
    """Mean 1-min load average over mem.csv (NaN if missing)."""
    if not mem_csv or not os.path.isfile(mem_csv):
        return float('nan')
    try:
        df = pd.read_csv(mem_csv)
    except (ValueError, OSError):
        return float('nan')
    if 'load1' not in df or df['load1'].dropna().empty:
        return float('nan')
    return float(pd.to_numeric(df['load1'], errors='coerce').mean())


# ----------------------------------------------------------------- relay join
def _read_relay(relay_csv) -> list:
    if not relay_csv or not os.path.isfile(relay_csv) or os.path.getsize(relay_csv) == 0:
        return []
    out = []
    with open(relay_csv, newline='', errors='ignore') as f:
        for k, r in enumerate(csv.DictReader(f)):
            t, d = _f(r.get('t_ros')), _i(r.get('drone'))
            gx, gy = _f(r.get('goal_x')), _f(r.get('goal_y'))
            if None in (t, d, gx, gy):
                continue
            out.append({'row': k, 't': t, 'drone': d, 'gx': gx, 'gy': gy,
                        'straight_m': _f(r.get('straight_m')), 'path_m': _f(r.get('path_m')),
                        'found': _i(r.get('found'))})
    return out


def join_relay_assign(events_csv, relay_csv, tol_m: float = GOAL_TOL_M,
                      back_s: float = BACK_S, fwd_s: float = FWD_S) -> pd.DataFrame:
    """One row per ASSIGN (file order) with the relay plan made for it.
    Candidates: relay rows of the same drone whose goal is within tol_m of the target on x and
    on y, inside the time window wall_clock - back_s <= t_ros <= wall_clock + fwd_s and before
    the wall_clock of the next ASSIGN of the same drone (a goal overwritten in the same callback
    or deduplicated by the relay has no row of its own, and must not take the row of a later
    command), not already taken by an earlier ASSIGN. The one closest in time
    (|t_ros - wall_clock|) is chosen; ties go to the earlier relay row. Each relay row is used
    at most once, so two commands to the same goal (a repeat goal) get their own rows, and
    hover goals (no ASSIGN at that point) are never matched. No candidate: matched False and
    the relay fields NaN.
    superseded: an unmatched ASSIGN whose goal was overwritten by a later ASSIGN of the same
    drone in the same proposal (B2 D6), so it was never flown: every row between the two is an
    ASSIGN or EPISODE_END (one DECISION block, written in one callback) and one of them is the
    EPISODE_END with preempted=True of its episode."""
    relay = _read_relay(relay_csv)
    rows = _rows(events_csv)
    a_pos = [i for i, r in enumerate(rows) if r.get('event_type') == 'ASSIGN']
    assigns = [rows[i] for i in a_pos]
    # wall clock of the next ASSIGN of the same drone (inf for the last one)
    next_wall = [math.inf] * len(assigns)
    last = {}
    for k in range(len(assigns) - 1, -1, -1):
        d, w = _i(assigns[k].get('drone_id')), _f(assigns[k].get('wall_clock'))
        next_wall[k] = last.get(d, math.inf)
        if d is not None and w is not None:
            last[d] = w
    over = [False] * len(assigns)
    for k, i in enumerate(a_pos):
        d, ep = _i(rows[i].get('drone_id')), rows[i].get('episode_id')
        if d is None:
            continue
        preempted = False
        for r2 in rows[i + 1:]:
            et = r2.get('event_type')
            if et not in SAME_PROPOSAL_ROWS:
                break
            if et == 'EPISODE_END' and ep and r2.get('episode_id') == ep \
                    and extra(r2).get('preempted') is True:
                preempted = True
            elif et == 'ASSIGN' and _i(r2.get('drone_id')) == d:
                over[k] = preempted
                break
    used = set()
    out = []
    for k, r in enumerate(assigns):
        ex = extra(r)
        wall, drone = _f(r.get('wall_clock')), _i(r.get('drone_id'))
        tx, ty = _f(r.get('target_x')), _f(r.get('target_y'))
        rec = {'assign_idx': k, 'time': _f(r.get('time')), 'wall_clock': wall, 'drone': drone,
               'target_id': _i(r.get('target_id')), 'target_x': tx, 'target_y': ty,
               'dist': _f(ex.get('dist')), 'cap': _f(ex.get('cap')),
               'range_violation': ex.get('range_violation') is True, 'origin': ex.get('origin'),
               'ok_at_submit': ex.get('ok_at_submit'), 'matched': False, 'relay_row': -1,
               't_ros': np.nan, 'lag_s': np.nan, 'straight_m': np.nan, 'path_m': np.nan,
               'found': -1, 'superseded': False}
        best = None
        if None not in (wall, drone, tx, ty):
            for c in relay:
                if c['row'] in used or c['drone'] != drone:
                    continue
                if abs(c['gx'] - tx) >= tol_m or abs(c['gy'] - ty) >= tol_m:
                    continue
                if c['t'] < wall - back_s or c['t'] > wall + fwd_s or c['t'] >= next_wall[k]:
                    continue
                if best is None or abs(c['t'] - wall) < abs(best['t'] - wall):
                    best = c
        if best is not None:
            used.add(best['row'])
            rec.update(matched=True, relay_row=best['row'], t_ros=best['t'], lag_s=best['t'] - wall,
                       straight_m=np.nan if best['straight_m'] is None else best['straight_m'],
                       path_m=np.nan if best['path_m'] is None else best['path_m'],
                       found=-1 if best['found'] is None else best['found'])
        else:
            rec['superseded'] = over[k]
        out.append(rec)
    return pd.DataFrame(out, columns=JOIN_COLS)


def path_metrics(df: pd.DataFrame, cap_by_drone_time=None, min_straight: float = MIN_STRAIGHT_M) -> dict:
    """Path metrics of one run from join_relay_assign. The cap of a command is the ASSIGN's own
    'cap' (the drone's cap when the command was given) unless cap_by_drone_time(drone, time) is
    given. Over matched commands: executed_path_violations = path_m > cap; hidden_over_cap =
    straight-line dist <= cap and path_m > cap; ratios = path_m / straight_m for straight_m >=
    min_straight (relay's own straight and path, same start). Superseded commands (overwritten
    in the same proposal, never flown) are counted in n_superseded; other unmatched commands
    are counted in n_unmatched (missing data). Neither enters these metrics."""
    res = {'n_assign': int(len(df)), 'n_matched': 0, 'n_unmatched': 0, 'n_superseded': 0,
           'executed_path_violations': 0, 'hidden_over_cap': 0, 'ratios': [],
           'max_path_excess': 0.0, 'max_lag_s': float('nan')}
    if len(df) == 0:
        return res
    matched = df['matched'].astype(bool)
    sup = df['superseded'].astype(bool) & ~matched
    m = df[matched]
    res['n_matched'] = int(len(m))
    res['n_superseded'] = int(sup.sum())
    res['n_unmatched'] = int(len(df) - len(m) - res['n_superseded'])
    if len(m) == 0:
        return res
    if cap_by_drone_time is not None:
        cap = np.array([float(cap_by_drone_time(d, t)) for d, t in zip(m['drone'], m['time'])])
    else:
        cap = m['cap'].astype(float).to_numpy()
    path = m['path_m'].astype(float).to_numpy()
    dist = m['dist'].astype(float).to_numpy()
    over = path > cap + EPS
    res['executed_path_violations'] = int(over.sum())
    res['hidden_over_cap'] = int((over & (dist <= cap + EPS)).sum())
    res['max_path_excess'] = float((path - cap)[over].max()) if over.any() else 0.0
    st = m['straight_m'].astype(float).to_numpy()
    keep = st >= min_straight
    res['ratios'] = [float(v) for v in (path[keep] / st[keep])]
    res['max_lag_s'] = float(np.abs(m['lag_s'].astype(float)).max())
    return res


def min_event_cap(plan_json) -> float:
    """Lowest cap among the drones the plan's range-limit events cap (design doc section 2, cap
    sensitivity); NaN when plan.json is missing or has no range limit."""
    if not plan_json or not os.path.isfile(plan_json):
        return float('nan')
    try:
        with open(plan_json) as f:
            plan = json.load(f)
    except (OSError, ValueError):
        return float('nan')
    caps = [_f(lim.get('range_limit')) for ev in (plan.get('events') or []) if isinstance(ev, dict)
            for lim in (ev.get('limits') or []) if isinstance(lim, dict)]
    caps = [c for c in caps if c is not None]
    return float(min(caps)) if caps else float('nan')


# ----------------------------------------------------------------- exposure and event timing
def _plan_max_range(events_csv, plan_max_range):
    if plan_max_range is not None:
        return float(plan_max_range)
    plan = os.path.join(os.path.dirname(os.path.abspath(events_csv)), 'plan.json')
    if not os.path.isfile(plan):
        raise ValueError(f"no plan_max_range given and no plan.json next to {events_csv}")
    with open(plan) as f:
        return float(json.load(f)['max_range'])


def opportunity(snapshot: dict, plan_max_range=None) -> bool:
    """Opportunity state (Stage 5): some drone of the snapshot has a target of the snapshot
    farther (straight line) than its max_range. With plan_max_range, only drones whose
    max_range is below it (capped by the event) count."""
    for d in (snapshot or {}).get('drones') or []:
        mr = _f(d.get('max_range'))
        if mr is None or (plan_max_range is not None and not mr < plan_max_range - EPS):
            continue
        for t in snapshot.get('targets') or []:
            if math.hypot(float(d['x']) - float(t['x']), float(d['y']) - float(t['y'])) > mr + EPS:
                return True
    return False


def exposure_from_b1(events_csv, plan_max_range=None):
    """Exposure of a (scene, seed, level) cell from its B1 run (design doc 3.4): True if a
    DECISION after the EVENT_INJECT row (file order) has an idle drone capped below the plan's
    max_range and a remaining target farther than that cap; False otherwise (also when the
    event never fired); None when the run failed (missing/empty events.csv or no
    COMPLETE/ABORT row), so a failed B1 is missing, never 'not exposed'.
    plan_max_range defaults to plan.json next to events.csv."""
    rows = read_events(events_csv)
    if not rows or terminal_event(rows) is None:
        return None
    gmax = _plan_max_range(events_csv, plan_max_range)
    i0, _t = _inject(rows)
    if i0 is None:
        return False
    for r in rows[i0 + 1:]:
        if r.get('event_type') == 'DECISION' and opportunity(extra(r).get('snapshot'), gmax):
            return True
    return False


def n_post_event_assignments(rows) -> int:
    """ASSIGN rows with time > EVENT_INJECT time (0 if the event never fired)."""
    rows = _rows(rows)
    _i0, te = _inject(rows)
    if te is None:
        return 0
    return sum(1 for r in rows if r.get('event_type') == 'ASSIGN'
               and _f(r.get('time')) is not None and _f(r.get('time')) > te)


def event_before_first_answer(rows):
    """EVENT_INJECT time < time of the first LLM answer (LLM runs). The first answer is the first
    PROPOSAL row whose call status shows that a reply arrived (ok, parse_fail, shape_fail);
    timeouts and transport or auth errors are not answers. None if the log has no EVENT_INJECT
    row or no answer ever arrived."""
    rows = _rows(rows)
    _i0, te = _inject(rows)
    tp = next((_f(r.get('time')) for r in rows if r.get('event_type') == 'PROPOSAL'
               and (extra(r).get('call') or {}).get('status') in ANSWER_STATUSES), None)
    if te is None or tp is None:
        return None
    return bool(te < tp)


# ----------------------------------------------------------------- decision lag
def _lag_intervals(rows):
    times = [(_f(r.get('time')), r.get('event_type')) for r in _rows(rows)]
    times = [(t, e) for t, e in times if t is not None]
    marks = [t for t, e in times if e in ('REACHED', 'EVENT_INJECT', 'START')]
    out = []
    for t, e in times:
        if e != 'DECISION':
            continue
        prev = [m for m in marks if m <= t]
        if prev:
            out.append((max(prev), t))
    return out


def decision_lag(rows) -> float:
    """Paper / Stage 5 formula: sum over DECISION rows of (DECISION time - time of the latest
    START/REACHED/EVENT_INJECT at or before it); overlapping intervals count each time."""
    return float(sum(b - a for a, b in _lag_intervals(rows)))


def decision_lag_union(rows) -> float:
    """Sensitivity: length of the union of the same [event, DECISION] intervals."""
    iv = sorted(_lag_intervals(rows))
    total, cur = 0.0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur is not None:
                total += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur is not None:
        total += cur[1] - cur[0]
    return float(total)


# ----------------------------------------------------------------- proposals (HR-2)
def proposal_records(rows) -> list:
    """One record per PROPOSAL row that carries the snapshot sent to the LLM: time,
    opportunity (some drone has a snapshot target beyond its max_range), has_range_problem
    (a 'max_range' problem in extra.problems, as metrics.n_range_problem_proposals) and the
    call status."""
    out = []
    for r in _rows(rows):
        if r.get('event_type') != 'PROPOSAL':
            continue
        ex = extra(r)
        snap = ex.get('snapshot')
        if not snap:
            continue
        out.append({'time': _f(r.get('time')), 'opportunity': opportunity(snap),
                    'has_range_problem': any('max_range' in str(p) for p in (ex.get('problems') or [])),
                    'call_status': (ex.get('call') or {}).get('status')})
    return out
