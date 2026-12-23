#!/usr/bin/env python3
"""S3 runs with a priority event: time from the event to the raised target, and whether the 20 s deadline was met.

usage: python s3_priority.py STAGE3_RUNS OUT_CSV
STAGE3_RUNS holds runs_full_p1 and runs_full_p2. The final attempt of each run is used.
"""
import csv
import json
import os
import sys

DEADLINE = 20.0
root, out = sys.argv[1:3]
rows = []
for a in csv.DictReader(open(os.path.join(root, 'runs_full', 'run_summary.csv'), newline='')):
    if a['scenario'] != 'S3':
        continue
    k = int(float(a['attempt_used']))
    name = a['run_id'] + (f'_try{k}' if k else '')
    run = next(p for p in (os.path.join(root, d, name) for d in ('runs_full_p1', 'runs_full_p2')) if os.path.isdir(p))
    ev = json.load(open(os.path.join(run, 'plan.json')))['events'][0]
    if ev['type'] != 'S3_priority':
        continue
    e = list(csv.DictReader(open(os.path.join(run, 'events.csv'), newline='')))
    t0 = next(float(r['time']) for r in e if r['event_type'] == 'EVENT_INJECT')
    mine = [r for r in e if r['target_id'] not in ('', None) and int(float(r['target_id'])) == int(ev['target_id'])]
    before = [int(any(r['event_type'] == t and float(r['time']) < t0 for r in mine)) for t in ('ASSIGN', 'REACHED')]
    hit = [float(r['time']) for r in mine if r['event_type'] == 'REACHED']
    ttr = hit[0] - t0 if hit else float('nan')
    rows.append([a['run_id'], a['condition'], int(a['seed']), *before, ttr, int(ttr <= DEADLINE)])
order = {'B1': 0, 'Proposed': 1, 'B2': 2}
rows.sort(key=lambda r: (r[2], order[r[1]]))
with open(out, 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['run', 'cond', 'seed', 'assigned_before_event', 'reached_before_event', 'ttr', 'met'])
    w.writerows(rows)
print(len(rows), 'runs;', {c: f'{sum(r[6] for r in rows if r[1] == c)}/{sum(r[1] == c for r in rows)}' for c in order})
