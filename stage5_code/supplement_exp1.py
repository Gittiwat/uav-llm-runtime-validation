"""Numbers of Supplementary Sections S10 to S12 (Experiment 1) that analyze_stage5.py does not print.

usage: python supplement_exp1.py --runs data/experiment1_runs/runs_s5 --partA results/experiment1/partA_runs.csv --out OUT_DIR

Writes tableS5_safety_activity.csv, attempts.csv and lag_overlap.csv and prints a summary. Only the first attempt
of each run slot is used, except for the attempt counts.
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--runs', required=True)
ap.add_argument('--partA', required=True, help='partA_runs.csv written by analyze_stage5.py')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
MODELS = ['claude-sonnet-4.6', 'deepseek-v4-pro', 'mistral-small-3.2', 'deepseek-chat', 'gpt-4.1-mini',
          'llama-3.3-70b', 'gpt-oss-120b']


def rows_of(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['t'] = float(r['time'])
        r['x'] = json.loads(r['extra']) if r['extra'] else {}
    return rows


def feasible(snap):
    """True when some idle drone reaches some open target within its cap."""
    return any(np.hypot(d['x'] - t['x'], d['y'] - t['y']) <= d['max_range'] for d in snap['drones'] for t in snap['targets'])


def n_hungarian(snap):
    """Number of pairs of the Hungarian fallback on the snapshot (pairs within the caps only)."""
    d = np.array([[np.hypot(i['x'] - t['x'], i['y'] - t['y']) for t in snap['targets']] for i in snap['drones']])
    ok = d <= np.array([[i['max_range']] for i in snap['drones']])
    r, c = linear_sum_assignment(np.where(ok, d, 1e6))
    return int(ok[r, c].sum())


def lags(rows):
    """Decision lag: each decision minus the latest mission event before it (summed, and with overlaps merged)."""
    ev, total, spans = [], 0.0, []
    for r in rows:
        if r['event_type'] in ('START', 'REACHED', 'EVENT_INJECT'):
            ev.append(r['t'])
        elif r['event_type'] == 'DECISION':
            prev = [e for e in ev if e <= r['t']]
            if prev:
                total += r['t'] - max(prev)
                spans.append((max(prev), r['t']))
    union, end = 0.0, -1e9
    for s, e in sorted(spans):
        union += max(0.0, e - max(s, end))
        end = max(end, e)
    return total, union


att = {}
for label in ['B1'] + MODELS:
    d = pd.read_csv(os.path.join(a.runs, 'A_' + label, 'attempts_log.csv'))
    att[label] = d
allatt = pd.concat([d.assign(label=k) for k, d in att.items()], ignore_index=True)
key = ['label', 'scenario', 'seed', 'condition']
bad = allatt[allatt.ok != 1]
g = allatt.groupby(key)
fails = g.ok.max() == 0
S = pd.DataFrame({'attempts': allatt.groupby('label').size(), 'slots': g.size().groupby('label').size(),
                  'failed_slots': fails.groupby('label').sum()})
S['reruns'] = S.attempts - S.slots
S.to_csv(os.path.join(a.out, 'attempts.csv'))
print(f"S10: slots {S.slots.sum()}, attempts {S.attempts.sum()}, reruns {S.reruns.sum()}, unusable attempts {len(bad)} "
      f"{bad.reason.value_counts().to_dict()}, slots that failed every attempt {S.failed_slots.sum()}")
print(S.to_string())

A = pd.read_csv(a.partA, low_memory=False)
A['m'] = A.label.astype(str).str.replace('^A_', '', regex=True)
b1 = A[(A.scenario == 'S4') & (A.condition == 'B1')].set_index('seed')
out, over = [], []


def first_dirs(label, cond, scen=None):
    d = att[label]
    d = d[(d.attempt == 0) & (d.condition == cond)]
    if scen:
        d = d[d.scenario == scen]
    for r in d.itertuples():
        yield int(r.seed), os.path.join(a.runs, 'A_' + label, os.path.basename(str(r.rundir).rstrip('/')))


ref = {s: lags(rows_of(os.path.join(p, 'events.csv'))) for s, p in first_dirs('B1', 'B1', 'S4')}
for m in MODELS:
    c = dict(calls=0, failed=0, rule=0, empty=0, some=0, all_=0, removed=0, llm=0, hs=0, hc=0, nf=0, nf_empty=0, nf_rej=0)
    L = {}
    for seed, p in first_dirs(m, 'Proposed', 'S4'):
        rows = rows_of(os.path.join(p, 'events.csv'))
        L[seed] = lags(rows)
        for i, r in enumerate(rows):
            if r['event_type'] == 'ASSIGN':
                o = r['x'].get('origin')
                c['llm'] += o == 'llm'
                c['hs'] += o == 'fallback'
                c['hc'] += o == 'apply_fallback'
            if r['event_type'] != 'PROPOSAL':
                continue
            x = r['x']
            c['calls'] += 1
            ok = x['call']['status'] == 'ok'
            c['failed'] += not ok
            f = feasible(x['snapshot'])
            pairs = x['pairs'] or []
            if ok and not f:
                c['nf'] += 1
                c['nf_empty'] += not pairs
                c['nf_rej'] += bool(pairs) and x['n_problems'] > 0
            elif ok:
                c['rule'] += x['n_problems'] > 0
                c['empty'] += not pairs
            # Check 2: pairs of the model, or of the Hungarian fallback on the snapshot, that were not executed
            model_pairs = ok and pairs and not x['n_problems']
            if model_pairs or f:
                size, origin = (len(pairs), 'llm') if model_pairs else (n_hungarian(x['snapshot']), 'fallback')
                n = 0
                for q in rows[i + 1:]:
                    if q['event_type'] == 'PROPOSAL':
                        break
                    n += q['event_type'] == 'ASSIGN' and q['x'].get('origin') == origin
                gone = size - n
                c['removed'] += gone
                c['some'] += 0 < gone < size
                c['all_'] += gone == size
    q = A[(A.m == m) & (A.scenario == 'S4')]
    pr, b2 = q[q.condition == 'Proposed'].set_index('seed'), q[q.condition == 'B2'].set_index('seed')
    both = (pr.success == 1) & (b1.success.reindex(pr.index) == 1)
    lat = np.array([r['x']['call']['latency'] for cond in ('Proposed', 'B2') for _, p in first_dirs(m, cond)
                    for r in rows_of(os.path.join(p, 'events.csv')) if r['event_type'] == 'PROPOSAL'
                    and r['x'].get('call', {}).get('latency') is not None], float)
    u = np.percentile(lat, [50, 25, 75, 95, 100])
    out.append(dict(model=m, llm_calls=c['calls'], failed_calls=c['failed'], check1_rule=c['rule'] + c['nf_rej'],
                    check1_empty=c['empty'], check2_some=c['some'], check2_all=c['all_'], pairs_removed=c['removed'],
                    pairs_llm=c['llm'], pairs_hungarian_snapshot=c['hs'], pairs_hungarian_current=c['hc'], no_feasible=c['nf'],
                    no_feasible_empty=c['nf_empty'], no_feasible_rejected=c['nf_rej'], failures_proposed=int((pr.success != 1).sum()),
                    failures_b2=int((b2.success != 1).sum()), seeds_paired=int(both.sum()), latency_median=round(u[0], 3),
                    latency_q1=round(u[1], 3), latency_q3=round(u[2], 3), latency_p95=round(u[3], 3),
                    latency_max=round(u[4], 3), latency_calls=len(lat)))
    ov = pd.Series({s: v[0] - v[1] for s, v in L.items()})
    use = [s for s in pr.index if both[s]]
    d_sum = np.array([(pr.makespan[s] - L[s][0]) - (b1.makespan[s] - ref[s][0]) for s in use])
    d_uni = np.array([(pr.makespan[s] - L[s][1]) - (b1.makespan[s] - ref[s][1]) for s in use])
    over.append(dict(model=m, runs_with_overlap=int((ov > 1e-6).sum()), max_overlap_s=round(ov.max(), 1),
                     median_diff_as_planned=round(np.median(d_sum), 3), median_diff_merged=round(np.median(d_uni), 3),
                     p_merged=wilcoxon(d_uni).pvalue))
T = pd.DataFrame(out)
T.to_csv(os.path.join(a.out, 'tableS5_safety_activity.csv'), index=False)
O = pd.DataFrame(over)
O.to_csv(os.path.join(a.out, 'lag_overlap.csv'), index=False)
pd.set_option('display.width', 250, 'display.max_columns', 40)
print('\nTable S5\n' + T.T.to_string())
print('\nS11 decision lag, overlaps merged\n' + O.to_string())
q = A[A.scenario.isin(['S0', 'S1', 'S2', 'S3'])]
print('\nS12 B2 runs with an invalid proposal, of 20\n' + q[q.condition == 'B2'].assign(v=q.n_proposals_invalid > 0).pivot_table(
    index='m', columns='scenario', values='v', aggfunc='sum').to_string())
print('\nS12 safety catches under Proposed\n' + q[q.condition == 'Proposed'].pivot_table(
    index='m', columns='scenario', values='safety_catch_count', aggfunc='sum').to_string())
