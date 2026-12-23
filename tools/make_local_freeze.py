#!/usr/bin/env python3
"""Prepare Experiment 2 on a new machine: write a run order, a freeze map and a freeze for run_stage6.py.

The driver refuses to run when a file differs from the freeze. The registered freeze.json cannot hold on another
machine, because the two EGO-Swarm programs are compiled there, one scene file has the site coordinates withheld and
its stop date has passed. This script makes a freeze for your machine and lists every registered file that differs.

usage, with ~/drone_ws laid out as in REPRODUCE.md:
  python3 tools/make_local_freeze.py --stop-date 2027-12-31                       # full registered run order
  python3 tools/make_local_freeze.py --stop-date 2027-12-31 --conditions B1 --targets 5 --seeds 301 311   # small test, no API key
"""
import argparse
import csv
import json
import os
import sys

S6 = os.path.expanduser('~/drone_ws/stage6')
sys.path.insert(0, os.path.join(S6, 'experiment'))
import freeze  # noqa: E402

def short(path):
    return '~/' + os.path.relpath(path, os.path.expanduser('~'))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--stop-date', required=True, help='YYYY-MM-DD, the driver stops after this day')
ap.add_argument('--conditions', nargs='+', default=None)
ap.add_argument('--targets', nargs='+', type=int, default=None)
ap.add_argument('--seeds', nargs='+', type=int, default=None)
a = ap.parse_args()

reg = json.load(open(os.path.join(S6, 'registration', 'freeze.json')))
rows = list(csv.DictReader(open(os.path.join(S6, 'registration', 'run_order.csv'), newline='')))
fields = list(rows[0])
keep = [r for r in rows if (not a.conditions or r['cond'] in a.conditions) and (not a.targets or int(r['n']) in a.targets)
        and (not a.seeds or int(r['seed']) in a.seeds)]
if not keep:
    sys.exit('no run of the registered order matches')
if len(keep) == len(rows):
    order = os.path.join(S6, 'registration', 'run_order.csv')
else:
    for i, r in enumerate(keep, 1):          # one block, numbered from 1
        r['block'], r['order'] = 1, i
    order = os.path.join(S6, 'my_run_order.csv')
    with open(order, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(keep)

fmap = json.load(open(os.path.join(S6, 'experiment', 'freeze_map_vm_campaign.json')))
fmap = {k: v.replace('/mnt/share/realmap', '~/drone_ws/stage6') for k, v in fmap.items()}
fmap['run_order_csv'] = short(order)
missing = [f'{k}: {v}' for k, v in fmap.items() if not os.path.isfile(os.path.expanduser(v))]
if missing:
    sys.exit('missing files:\n  ' + '\n  '.join(missing))
man = freeze.make_freeze({k: os.path.expanduser(v) for k, v in fmap.items()}, a.stop_date,
                         {'prompt_hash': reg['extra']['prompt_hash'], 'cost_cap_usd': 35})
json.dump(fmap, open(os.path.join(S6, 'my_freeze_map.json'), 'w'), indent=1)
freeze.write_freeze(os.path.join(S6, 'my_freeze.json'), man)
diff = [k for k, v in man['files'].items() if reg['files'].get(k, {}).get('sha256') != v['sha256']]
print(f'{len(keep)} run(s) in {short(order)}')
print(f'{len(man["files"]) - len(diff)} of {len(man["files"])} files match the registration; different: {diff}')
print('next:\n  cd ~/drone_ws/stage6 && python3 experiment/run_stage6.py --run-order', short(order),
      '\\\n    --freeze my_freeze.json --freeze-map my_freeze_map.json --out ~/drone_ws/stage6_runs')
