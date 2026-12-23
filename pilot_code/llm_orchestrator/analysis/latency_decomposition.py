"""Latency decomposition (read-only). Reads runs_full/run_summary.csv, never writes there.

llm_wait_est = n_decisions * llm_latency_mean, per run.

IMPORTANT: llm_wait_est is an approximation of the mission-time cost of LLM
latency, not the realised cost. It can overstate the cost, because drones that
are already airborne keep flying while the allocator waits (allocation is
asynchronous). It can also understate the cost, because llm_latency_mean and
n_decisions only cover LLM calls that produced a DECISION row (metrics.py L146-154).
Calls rejected by the safety layer that ended with an empty Hungarian fallback
produce no DECISION row and are not counted (e.g. Proposed_S3_seed10 and
Proposed_S3_seed12). (makespan - llm_wait_est) is therefore reported
descriptively only and is not evidence about planning quality.

Pairing uses the analysis-plan exclusion (drop a (scenario, seed) pair if either
run has success==0). Bootstrap 95% CI: 10,000 resamples, numpy default_rng(0),
percentile method. No hypothesis test (the plan specifies none for recovery/latency).
"""
import argparse
import csv
import math
import numpy as np

SCENS = ['S0', 'S1', 'S2', 'S3']


def f(r, m):
    v = (r[m] or '').strip()
    if v == '' or v.lower() == 'nan':
        return float('nan')
    try:
        return float(v)
    except ValueError:
        return float('nan')


def succ(r):
    return (r['success'] or '').strip() == '1'


def wait_est(r):
    nd = f(r, 'n_decisions'); lm = f(r, 'llm_latency_mean')
    if math.isnan(nd) or math.isnan(lm):
        return float('nan')
    return nd * lm


def med(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.median(xs)) if xs else float('nan')


def boot_ci(d):
    d = np.asarray(d, float)
    if len(d) == 0:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(0)
    b = np.empty(10000)
    for i in range(10000):
        b[i] = np.median(rng.choice(d, size=len(d), replace=True))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def num(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ''
    return f'{x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', default='/home/user/drone_ws/runs_full/run_summary.csv')
    ap.add_argument('--out', default='/home/user/drone_ws/analysis_out/latency_decomposition.csv',
                    help='output CSV (must not be under runs_full/)')
    args = ap.parse_args()
    if '/runs_full/' in args.out:
        raise SystemExit('refusing to write under runs_full/')

    rows = list(csv.DictReader(open(args.csv)))
    idx = {(r['condition'], r['scenario'], int(r['seed'])): r for r in rows}
    SEEDS = sorted({int(r['seed']) for r in rows})

    out = []  # dict rows for CSV

    # ---- A) per condition x scenario medians ----
    for cond in ['Proposed', 'B2']:
        for scen in SCENS:
            mk, we, adj = [], [], []
            for s in SEEDS:
                r = idx.get((cond, scen, s))
                if r is None:
                    continue
                m = f(r, 'makespan'); w = wait_est(r)
                if math.isnan(m) or math.isnan(w):
                    continue
                mk.append(m); we.append(w); adj.append(m - w)
            out.append(dict(section='A_per_cell', key=cond, scenario=scen,
                            n=len(mk), med_makespan=num(med(mk)),
                            med_wait_est=num(med(we)),
                            med_makespan_minus_wait=num(med(adj)),
                            med_diff='', ci_lo='', ci_hi='', excluded_pairs=''))

    # ---- B) paired diff (makespan - wait)[cond] - makespan[B1] ----
    for cond in ['Proposed', 'B2']:
        for scen in SCENS:
            diffs, exc = [], []
            for s in SEEDS:
                rc = idx.get((cond, scen, s)); rb = idx.get(('B1', scen, s))
                if rc is None or rb is None:
                    exc.append(f'seed{s}(missing)'); continue
                fail = []
                if not succ(rc): fail.append(f'{cond} success=0')
                if not succ(rb): fail.append('B1 success=0')
                if fail:
                    exc.append(f"seed{s}({','.join(fail)})"); continue
                mc = f(rc, 'makespan'); w = wait_est(rc); mb = f(rb, 'makespan')
                if any(math.isnan(x) for x in (mc, w, mb)):
                    why = []
                    if math.isnan(mc): why.append(f'{cond}.mk=NaN')
                    if math.isnan(w): why.append(f'{cond}.wait=NaN')
                    if math.isnan(mb): why.append('B1.mk=NaN')
                    exc.append(f"seed{s}({','.join(why)})"); continue
                diffs.append((mc - w) - mb)
            lo, hi = boot_ci(diffs)
            out.append(dict(section='B_paired', key=f'({cond}:mk-wait)-B1:mk',
                            scenario=scen, n=len(diffs), med_makespan='',
                            med_wait_est='', med_makespan_minus_wait='',
                            med_diff=num(med(diffs)), ci_lo=num(lo), ci_hi=num(hi),
                            excluded_pairs=';'.join(exc)))

    cols = ['section', 'key', 'scenario', 'n', 'med_makespan', 'med_wait_est',
            'med_makespan_minus_wait', 'med_diff', 'ci_lo', 'ci_hi', 'excluded_pairs']
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in out:
            w.writerow(row)
    print(f'wrote {args.out} ({len(out)} rows)')


if __name__ == '__main__':
    main()
