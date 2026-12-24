#!/usr/bin/env python3
"""Verification of the simulation on the recorded runs (Sections 2.7 and 3.8, Table 9 and Section S12).

    python tools/simulator_checks.py            # less than a minute, reads data_archives/ directly

Checks B1 against exhaustive search, the range flags, the event times, the speed, the reach distance, the flown
distance against the relay path and the distance to obstacles, and counts the urgent targets of S3 reached in 20 s.
Written after both campaigns; not part of the registered analysis.
"""
import csv, io, itertools, json, sys, zipfile
from collections import Counter, defaultdict
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'data_archives'
VMAX, REACH, M, W = 2.0, 0.5, 1e6, 25.0
def optimum(dr, tg):
    c = np.array([[(lambda d: d - W*bool(t.get('priority')) if d <= r['max_range'] else M)(float(np.hypot(r['x']-t['x'], r['y']-t['y']))) for t in tg] for r in dr])
    if c.shape[0] > c.shape[1]: c = c.T
    n, m = c.shape
    idx = PERM.setdefault((n, m), np.array(list(itertools.permutations(range(m), n))))
    tot = c[np.arange(n), idx]; k = tot.sum(1).argmin(); v = tot[k]
    return v[v < M].sum(), int((v < M).sum())
PERM = {}


def check(which):
    z = zipfile.ZipFile(A / f'{which}_runs.zip')
    def rd(n): return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8'))))
    C = Counter(); sp = []; ev = []; dd = []; reach = []; det = []; costdiff = []; flown = []; possum = []; pos = defaultdict(list); bad = []
    for n in sorted(x for x in z.namelist() if x.endswith('/events.csv')):
        d = n[:-10]; rows = rd(n); plan = json.loads(z.read(d+'plan.json')); C['attempts'] += 1
        b1 = plan['condition'].startswith('B1')
        prev = None; dec = None; cap = {}; start = {}
        def flush():
            if not dec: return
            D, a = dec
            if not D['drones'] or not D['targets']: return
            opt, k = optimum(D['drones'], D['targets'])
            got = sum(a); C['b1_decisions'] += 1; costdiff.append(abs(got-opt)); 
            if len(a) != k: C['b1_count_differs'] += 1; bad.append((n, k, len(a)))
        for r in rows:
            t = float(r['time']); x = json.loads(r['extra']) if r['extra'] else {}
            cum = json.loads(r['per_drone_cum_distance']) if r['per_drone_cum_distance'] else None
            if cum:
                if prev and t-prev[0] >= 2:
                    sp += [(cum[k]-prev[1][k])/(t-prev[0]) for k in cum if k in prev[1]]
                if not prev or t-prev[0] >= 2: prev = (t, cum)
            e = r['event_type']
            if e == 'EVENT_INJECT' and 't' in x: ev.append(t-x['t'])
            if e == 'DECISION':
                if b1:
                    flush(); dec = (x['snapshot'], []) if 'snapshot' in x else None
            if e == 'ASSIGN':
                C['commands'] += 1
                s = float(np.hypot(float(r['assign_x'])-float(r['target_x']), float(r['assign_y'])-float(r['target_y'])))
                dd.append(abs(s-x['dist'])); C['flag_differs'] += ((s > x['cap']) != x['range_violation'])
                start[r['drone_id'], r['target_id']] = (s, t)
                if dec:
                    T = next((q for q in dec[0]['targets'] if str(q['id']) == r['target_id']), None)
                    dec[1].append(s - (W if T and T.get('priority') else 0))
            if e == 'REACHED':
                C['reached'] += 1; reach.append(x['reach_dist'])
                q = start.get((r['drone_id'], r['target_id']))
                if q and r['path_len']:
                    det.append(float(r['path_len']) - (q[0]-REACH)); 
                    if t > q[1]: C['too_fast'] += (q[0]-REACH)/(t-q[1]) > VMAX*1.02
        flush()
        if which == 'experiment2':
            od = rd(d+'odom_rate.csv'); P = defaultdict(list)
            for r in od:
                if r['x'] not in ('', 'nan'): P[r['drone']].append((float(r['t_wall']), float(r['x']), float(r['y']), float(r['z'])))
            sc = 'factory' if 'factory' in d else 'farm'
            for k, v in P.items():
                v = np.array(v); 
                if len(v) < 3: continue
                pos[sc].append(v[:, 1:]); dt = np.diff(v[:, 0]); st = np.linalg.norm(np.diff(v[:, 1:3], axis=0), axis=1)
                g = dt > 2; C['odom_pairs'] += int(g.sum()); possum += list(st[g]/dt[g])
            rl = rd(d+'relay.csv'); RP = {}
            for r in rl: RP[r['drone'], round(float(r['goal_x']), 1), round(float(r['goal_y']), 1)] = float(r['path_m'])
            for r in rows:
                if r['event_type'] == 'REACHED' and r['path_len']:
                    key = (r['drone_id'], None)
                    a = next((q for q in rows if q['event_type'] == 'ASSIGN' and q['episode_id'] == r['episode_id'] and q['drone_id'] == r['drone_id'] and q['target_id'] == r['target_id']), None)
                    if a:
                        L = RP.get((r['drone_id'], round(float(a['target_x']), 1), round(float(a['target_y']), 1)))
                        if L and L >= 20: flown.append((float(r['path_len'])+float(json.loads(r['extra'])['reach_dist'])-L)/L)
    q = lambda a: dict(n=len(a), min=round(float(np.min(a)), 4), median=round(float(np.median(a)), 4), p99=round(float(np.percentile(a, 99)), 4), max=round(float(np.max(a)), 4)) if len(a) else None
    print(which, dict(C))
    for k, v in dict(speed=sp, event_delay=ev, distance_diff=dd, reach_dist=reach, path_minus_straight=det, b1_cost_minus_optimum=costdiff, flown_vs_relay=flown, odom_speed=possum).items(): print(' ', k, q(v))
    if flown: f = np.array(flown); print('  |excess|<=2%:', np.mean(abs(f) <= .02), 'over 5%:', int((f > .05).sum()), 'below -2%', int((f < -.02).sum()))
    print('  speed>2.0', sum(x > 2 for x in sp), 'count diff examples', bad[:3])
    return {k: np.vstack(v) for k, v in pos.items()}


def clearance(pos):
    from scipy.spatial import cKDTree
    z = zipfile.ZipFile(A / 'experiment2_scenes.zip'); total = 0
    for sc, alt in (('factory', 5.0), ('farm', 3.0)):
        b = z.read(next(x for x in z.namelist() if x.endswith('map.pcd') and sc in x)); j = b.index(b'\n', b.index(b'DATA ')) + 1
        c = np.loadtxt(io.BytesIO(b[j:]))[:, :3]; p = pos[sc]; p = p[p[:, 2] > alt - 0.5]
        d, _ = cKDTree(c[c[:, 2] > 0.6]).query(p); total += len(p)
        print(f'clearance {sc}: {len(p)} positions in flight, smallest distance {d.min():.3f} m, median {np.median(d):.2f} m')
    print('positions in flight', total)


def urgent():
    z = zipfile.ZipFile(A / 'experiment1_runs.zip'); N = {n.split('/')[-2]: n for n in z.namelist() if n.endswith('/events.csv')}
    ok, n_ = Counter(), Counter()
    for r in csv.DictReader(open(ROOT / 'results/experiment1/partA_runs.csv', encoding='utf-8')):
        if r['scenario'] != 'S3': continue
        n = N[r['run_id']]; e = json.loads(z.read(n.replace('events.csv', 'plan.json')))['events'][0]
        if e.get('mode') != 'priority': continue
        rows = list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8'))))
        t0 = next(float(x['time']) for x in rows if x['event_type'] == 'EVENT_INJECT')
        t = [float(x['time']) for x in rows if x['event_type'] == 'REACHED' and int(float(x['target_id'])) == e['target_id']]
        k = (r['condition'], r['run_id'].split('__')[1] if '__' in r['run_id'] else 'B1'); n_[k] += 1; ok[k] += bool(t) and t[0] - t0 <= 20
    for k in sorted(n_): print(f'urgent target within 20 s  {k[0]:9s}{k[1]:20s}{ok[k]:3d} of {n_[k]}')


if __name__ == '__main__':
    check('experiment1')
    clearance(check('experiment2'))
    urgent()
