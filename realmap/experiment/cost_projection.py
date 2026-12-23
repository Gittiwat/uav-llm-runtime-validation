#!/usr/bin/env python3
"""Cost projection after smoke and the campaign cost cap (design v6 section 8). Print-only.

  python3 cost_projection.py <smoke_dir> [--models m1 ...] \
      [--pool MODEL=DIR ...] [--replace MODEL=DIR ...] [--out-csv <file>]

On the VM (smoke folders as in design 10; write $HOME, not ~, inside MODEL=DIR):
  python3 cost_projection.py ~/drone_ws/stage6_smoke/s1/smoke
  python3 cost_projection.py ~/drone_ws/stage6_smoke/s1/smoke \
      --pool <model>=$HOME/drone_ws/stage6_smoke/resmoke_<model>/smoke
  python3 cost_projection.py ~/drone_ws/stage6_smoke/s1/smoke \
      --replace gpt-oss-120b=$HOME/drone_ws/stage6_smoke/t1/smoke \
      --replace <model>=$HOME/drone_ws/stage6_smoke/sys_<model>/smoke
  # a model whose new smoke after a system failure was followed by step (1): its 4 deciding runs
  python3 cost_projection.py ~/drone_ws/stage6_smoke/s1/smoke \
      --replace m=$HOME/drone_ws/stage6_smoke/sys_m/smoke --replace m=$HOME/drone_ws/stage6_smoke/resmoke_m/smoke

Per model: the mean cost per run of the final attempts of the smoke runs that decided its smoke
pass/fail (the attempts.csv cost column, which is what the driver counts against the cap):
  default             its 2 runs in <smoke_dir>
  --pool MODEL=DIR    plus its runs in DIR (design 10 step (1): 4 runs pooled)
  --replace MODEL=DIR only its runs in DIR (step (4): gpt-oss-120b at temperature 1.0; a model
                      stopped by the pause cap in the first smoke, judged on its re-smoke alone; a
                      new smoke after a system failure). Given more than once for one model, its
                      runs are those of all these folders together (and never <smoke_dir>).
Both options repeat; --pool once per model, a model never in both. P = sum over the campaign's models (--models, default the 7
run_order.DEFAULT_MODELS; fewer after step (2)) of mean x 120 (the Proposed and B2 runs of one
model in the campaign).
Driver cap = max($35, ceil(P x 1.25)) but not above $48; OpenRouter limit = cap + $2. If
ceil(P x 1.25) > $48 the campaign must stop before freeze and decide again (recorded as a
deviation). Prints the table, P, the cap, the limit and the freeze.py option to use. Writes nothing
unless --out-csv is given. Exit 0 ok, 1 stop (cap over $48), 2 usage or input error (a model
without any final attempt in its folders, a folder without attempts.csv, a bad MODEL=DIR, a model
given to both --pool and --replace, --pool twice for one model, the same folder twice for one model,
or a model not in --models).
"""
import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import run_order as RO  # noqa: E402

RUNS_PER_MODEL = 120          # 20 clusters x 3 levels x (Proposed + B2)
OUT_COLS = ['slug', 'runs', 'mean_cost', 'projected', 'cap', 'openrouter_limit', 'ok', 'sources']


def model_costs(smoke_dir: str) -> dict:
    """{slug: [cost of the final attempt of each smoke run]} from <smoke_dir>/attempts.csv. The slug is
    the run_id suffix after '__' (smoke runs are Proposed, one per model and seed)."""
    final = {}
    for a in C.read_attempts(os.path.join(smoke_dir, 'attempts.csv')):
        if a['final']:
            final[a['run_id']] = a
    by = {}
    for rid, a in sorted(final.items()):
        if '__' not in rid:
            continue
        cost = float(a['cost']) if str(a['cost']).strip() else 0.0
        by.setdefault(rid.split('__', 1)[1], []).append(cost if math.isfinite(cost) else 0.0)
    return by


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('smoke_dir')
    ap.add_argument('--models', nargs='+', default=None, help='default: the 7 run_order.DEFAULT_MODELS')
    ap.add_argument('--pool', action='append', default=[], metavar='MODEL=DIR',
                    help="add MODEL's final attempts from DIR (repeatable)")
    ap.add_argument('--replace', action='append', default=[], metavar='MODEL=DIR',
                    help="use only MODEL's final attempts in DIR (repeatable)")
    ap.add_argument('--out-csv', default=None)
    a = ap.parse_args(argv)
    models = list(a.models or RO.DEFAULT_MODELS)
    d = os.path.expanduser(a.smoke_dir)
    sources = {m: [d] for m in models}
    pooled, replaced = {}, {}
    for opt, items, into in (('--pool', a.pool, pooled), ('--replace', a.replace, replaced)):
        for item in items:
            m, sep, folder = item.partition('=')
            if not sep or not m or not folder:
                print(f'{opt} {item!r}: expected MODEL=DIR', file=sys.stderr)
                return 2
            if m not in sources:
                print(f'{opt} {item!r}: {m} is not in the campaign models ({", ".join(models)})', file=sys.stderr)
                return 2
            folder = os.path.expanduser(folder)
            if opt == '--pool' and m in pooled:
                print(f'{opt} {item!r}: --pool is given once per model', file=sys.stderr)
                return 2
            if folder in into.get(m, []):
                print(f'{opt} {item!r}: the same folder twice for {m}', file=sys.stderr)
                return 2
            into.setdefault(m, []).append(folder)
    both = sorted(set(pooled) & set(replaced))
    if both:
        print(f"{', '.join(both)}: given to both --pool and --replace", file=sys.stderr)
        return 2
    for m, folders in pooled.items():
        sources[m] = [d] + folders
    for m, folders in replaced.items():
        sources[m] = list(folders)
    cache = {}
    for m in models:
        for folder in sources[m]:
            if folder in cache:
                continue
            if not os.path.isfile(os.path.join(folder, 'attempts.csv')):
                print(f'{C.freeze.public_path(folder)}: no attempts.csv', file=sys.stderr)
                return 2
            cache[folder] = model_costs(folder)
    by = {m: [c for folder in sources[m] for c in cache[folder].get(m, [])] for m in models}
    shown = {m: ';'.join(C.freeze.public_path(folder) for folder in sources[m]) for m in models}
    missing = [m for m in models if not by.get(m)]
    if missing:
        print(f"no final smoke attempt for {', '.join(missing)} in its folders: P cannot be computed "
              f"(use --replace MODEL=DIR for a model judged on a re-smoke alone)", file=sys.stderr)
        return 2
    rows, p = [], 0.0
    print(f"{'model':20s} {'runs':>4s} {'mean $/run':>11s} {'x 120':>9s}  sources")
    for m in models:
        mean = sum(by[m]) / len(by[m])
        proj = mean * RUNS_PER_MODEL
        p += proj
        rows.append({'slug': m, 'runs': len(by[m]), 'mean_cost': f'{mean:.6f}', 'projected': f'{proj:.4f}',
                     'sources': shown[m]})
        print(f"{m:20s} {len(by[m]):4d} {mean:11.4f} {proj:9.2f}  {shown[m]}")
    cap, limit, ok = C.cap_from_projection(p)
    print(f"P = ${p:.2f} (sum over {len(models)} models of mean cost per final smoke attempt x {RUNS_PER_MODEL})")
    if ok:
        print(f"driver cap ${cap} = max(${C.CAP_MIN}, ceil(P x {C.CAP_FACTOR:g}) = "
              f"${math.ceil(round(p * C.CAP_FACTOR, 9))}), OpenRouter limit ${limit} (cap + ${C.OPENROUTER_MARGIN})")
        print(f"OK: freeze with  python3 freeze.py ... --cost-cap-usd {cap}  and set the OpenRouter key limit to "
              f"${limit}; top up the credit before the first block")
    else:
        print(f"STOP: ceil(P x {C.CAP_FACTOR:g}) = ${math.ceil(round(p * C.CAP_FACTOR, 9))} > ${C.CAP_MAX}: do not "
              f"freeze; decide again and record the decision as a deviation (design 8)")
    rows.append({'slug': 'TOTAL', 'runs': sum(r['runs'] for r in rows), 'mean_cost': '', 'projected': f'{p:.4f}',
                 'cap': cap if ok else '', 'openrouter_limit': limit if ok else '', 'ok': int(ok)})
    if a.out_csv:
        with open(os.path.expanduser(a.out_csv), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=OUT_COLS, lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
