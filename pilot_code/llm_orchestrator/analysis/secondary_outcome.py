"""Secondary outcome (read-only). Reads runs_full/run_summary.csv, never writes there.

Two exclusion modes (mutually exclusive):
  --exclude-failed-all  (DEFAULT, per analysis plan): for each (comparison,
      scenario) drop every (scenario, seed) pair in which EITHER run has
      success==0, and apply that drop to ALL metrics uniformly.
  --exclude-nan-only    (sensitivity): drop a pair only for the specific metric
      whose value is NaN for one of the two runs (per-metric drop).

Writes one CSV (columns: metric, comparison, scenario, n_pairs, med_A, med_B,
med_diff, ci_lo, ci_hi, W, p, p_holm, excluded_pairs) to --out.
"""
import argparse
import csv
import math
import numpy as np
from scipy.stats import wilcoxon

METRICS = ['makespan', 'spl', 'total_path', 'load_balance_cv']
SCENS = ['S0', 'S1', 'S2', 'S3']
COMPS = [('Proposed', 'B1'), ('B2', 'B1'), ('Proposed', 'B2')]


def val(r, m):
    v = (r[m] or '').strip()
    if v == '' or v.lower() == 'nan':
        return float('nan')
    try:
        return float(v)
    except ValueError:
        return float('nan')


def holm(pvals):
    """Holm step-down adjusted p-values. pvals: list. returns list same order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0]*m
    running = 0.0
    for rank, i in enumerate(order):
        a = (m - rank) * pvals[i]
        running = max(running, a)
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', default='/home/user/drone_ws/runs_full/run_summary.csv')
    ap.add_argument('--out', required=True, help='output CSV path (not under runs_full/)')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--exclude-failed-all', dest='mode', action='store_const',
                   const='failed_all', help='DEFAULT: drop pairs where either run '
                   'success==0, across all metrics (per plan)')
    g.add_argument('--exclude-nan-only', dest='mode', action='store_const',
                   const='nan_only', help='sensitivity: drop per-metric on NaN only')
    ap.set_defaults(mode='failed_all')
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    idx = {}
    for r in rows:
        idx[(r['condition'], r['scenario'], int(r['seed']))] = r
    SEEDS = sorted({int(r['seed']) for r in rows})

    def succ(r):
        return (r['success'] or '').strip() == '1'

    results = {}  # (metric, comp, scen) -> dict
    for metric in METRICS:
        for (A, B) in COMPS:
            for scen in SCENS:
                used_diffs, used_A, used_B, excluded = [], [], [], []
                for s in SEEDS:
                    ra = idx.get((A, scen, s)); rb = idx.get((B, scen, s))
                    if ra is None or rb is None:
                        excluded.append((s, 'missing row'))
                        continue
                    if args.mode == 'failed_all':
                        fail = []
                        if not succ(ra): fail.append(f'{A} success=0')
                        if not succ(rb): fail.append(f'{B} success=0')
                        if fail:
                            excluded.append((s, ','.join(fail)))
                            continue
                    va = val(ra, metric); vb = val(rb, metric)
                    if math.isnan(va) or math.isnan(vb):
                        why = []
                        if math.isnan(va): why.append(f'{A}=NaN')
                        if math.isnan(vb): why.append(f'{B}=NaN')
                        excluded.append((s, ','.join(why)))
                        continue
                    used_diffs.append(va - vb); used_A.append(va); used_B.append(vb)
                n = len(used_diffs)
                d = np.array(used_diffs, dtype=float)
                medA = float(np.median(used_A)) if used_A else float('nan')
                medB = float(np.median(used_B)) if used_B else float('nan')
                med_diff = float(np.median(d)) if n else float('nan')
                if n >= 1:
                    rng = np.random.default_rng(0)
                    boots = np.empty(10000)
                    for i in range(10000):
                        samp = rng.choice(d, size=n, replace=True)
                        boots[i] = np.median(samp)
                    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
                else:
                    ci_lo = ci_hi = float('nan')
                wstat = wp = float('nan'); wnote = ''
                if n == 0:
                    wnote = 'no pairs'
                elif np.allclose(d, 0.0):
                    wnote = 'all diffs zero'
                else:
                    try:
                        wstat, wp = wilcoxon(d)
                        wstat = float(wstat); wp = float(wp)
                    except Exception as e:  # noqa: BLE001
                        wnote = f'err:{e}'
                results[(metric, (A, B), scen)] = dict(
                    n=n, excluded=excluded, medA=medA, medB=medB, med_diff=med_diff,
                    ci=(float(ci_lo), float(ci_hi)), wstat=wstat, wp=wp, wnote=wnote)

    holm_adj = {}
    for metric in METRICS:
        keys = [(metric, c, s) for c in COMPS for s in SCENS]
        pv = [results[k]['wp'] if not math.isnan(results[k]['wp']) else 1.0 for k in keys]
        for k, a in zip(keys, holm(pv)):
            holm_adj[k] = a

    def num(x):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ''
        return f'{x:.6f}'

    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'comparison', 'scenario', 'n_pairs', 'med_A', 'med_B',
                    'med_diff', 'ci_lo', 'ci_hi', 'W', 'p', 'p_holm', 'excluded_pairs'])
        for metric in METRICS:
            for (A, B) in COMPS:
                for scen in SCENS:
                    r = results[(metric, (A, B), scen)]
                    exc = ';'.join(f'seed{s}({why})' for s, why in r['excluded'])
                    wv = num(r['wstat']) if not math.isnan(r['wstat']) else r['wnote']
                    w.writerow([metric, f'{A}-{B}', scen, r['n'], num(r['medA']),
                                num(r['medB']), num(r['med_diff']), num(r['ci'][0]),
                                num(r['ci'][1]), wv, num(r['wp']),
                                num(holm_adj[(metric, (A, B), scen)]), exc])
    print(f'mode={args.mode} -> wrote {args.out}')


if __name__ == '__main__':
    main()
