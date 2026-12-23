"""Recovery analysis (read-only). Reads runs_full/* + analysis_out/s1_ttr_corrected.csv;
writes only analysis_out/. Does NOT modify metrics.py or runs_full/.

time_to_recover per the pre-registered plan, reported for S1, S2, S3.

S1 is reported in TWO series:
  S1_original  = time_to_recover from runs_full/run_summary.csv (the metrics.py value;
                 carries the L286 boundary defect -> NaN in 20/60 runs, Addendum 3).
  S1_corrected = ttr_corrected from analysis_out/s1_ttr_corrected.csv. Per Addendum 3,
                 S1_original is SUPERSEDED by S1_corrected (validation PASS 39/39: every
                 originally-non-NaN run is unchanged; 20 boundary-NaN runs recovered).
S2 and S3 use run_summary.csv unchanged (checked free of the same boundary pattern).
S3 recovery covers the 12 priority-mode runs per condition only; the 8 constraint-mode
runs are NaN by design (metrics.py L294) and never enter the recovery numbers.

Matched pairs use the plan exclusion: drop a (scenario, seed) pair if either run has
success==0, then drop any pair whose metric value is NaN. Bootstrap 95% CI: 10,000
resamples, numpy default_rng(0) fresh per cell, percentile method. No hypothesis test
(the plan specifies none for recovery).
"""
import argparse
import csv
import json
import math
import os
import numpy as np

CONDS = ['B1', 'Proposed', 'B2']
COMPS = [('Proposed', 'B1'), ('B2', 'B1'), ('Proposed', 'B2')]


def fval(v):
    v = (v or '').strip()
    if v == '' or v.lower() == 'nan':
        return float('nan')
    try:
        return float(v)
    except ValueError:
        return float('nan')


def iqr(xs):
    xs = sorted(x for x in xs if not math.isnan(x))
    if not xs:
        return (float('nan'),) * 3
    q1, md, q3 = np.percentile(xs, [25, 50, 75])
    return float(q1), float(md), float(q3)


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
    base = '/home/user/drone_ws'
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summary', default=f'{base}/runs_full/run_summary.csv')
    ap.add_argument('--s1corr', default=f'{base}/analysis_out/s1_ttr_corrected.csv')
    ap.add_argument('--out', default=f'{base}/analysis_out/recovery.csv')
    args = ap.parse_args()
    if '/runs_full/' in args.out:
        raise SystemExit('refusing to write under runs_full/')

    summ = list(csv.DictReader(open(args.summary)))
    # value map: (series, condition, seed) -> ttr float
    # series: 'S1_original','S1_corrected','S2','S3'
    val = {}
    succ = {}
    seeds_of = {}
    for r in summ:
        scen = r['scenario']; cond = r['condition']; seed = int(r['seed'])
        succ[(scen, cond, seed)] = (r['success'].strip() == '1')
        if scen == 'S1':
            val[('S1_original', cond, seed)] = fval(r['time_to_recover'])
        elif scen in ('S2', 'S3'):
            val[(scen, cond, seed)] = fval(r['time_to_recover'])
        seeds_of.setdefault(scen, set()).add(seed)
    # S1 corrected from the separate file
    for r in csv.DictReader(open(args.s1corr)):
        val[('S1_corrected', r['condition'], int(r['seed']))] = fval(r['ttr_corrected'])
        succ[('S1', r['condition'], int(r['seed']))] = (r['success'].strip() == '1')

    SERIES = [('S1_original', 'S1'), ('S1_corrected', 'S1'), ('S2', 'S2'), ('S3', 'S3')]
    SEEDS = sorted(seeds_of['S1'])

    out = []

    # ---- A) per condition x series: n, median, Q1, Q3 ----
    for series, scen in SERIES:
        for cond in CONDS:
            xs = [val.get((series, cond, s), float('nan')) for s in sorted(seeds_of[scen])]
            nval = sum(1 for x in xs if not math.isnan(x))
            q1, md, q3 = iqr(xs)
            out.append(dict(part='A', series=series, key=cond, n=nval,
                            median=num(md), q1=num(q1), q3=num(q3),
                            med_diff='', ci_lo='', ci_hi='', excluded_pairs=''))

    # ---- B) matched-pair median diff (plan exclusion) ----
    for series, scen in SERIES:
        for (A, B) in COMPS:
            diffs, exc = [], []
            for s in sorted(seeds_of[scen]):
                sa = succ.get((scen, A, s)); sb = succ.get((scen, B, s))
                fail = []
                if sa is False: fail.append(f'{A} success=0')
                if sb is False: fail.append(f'{B} success=0')
                if fail:
                    exc.append(f"seed{s}({','.join(fail)})"); continue
                va = val.get((series, A, s), float('nan'))
                vb = val.get((series, B, s), float('nan'))
                if math.isnan(va) or math.isnan(vb):
                    why = []
                    if math.isnan(va): why.append(f'{A}=NaN')
                    if math.isnan(vb): why.append(f'{B}=NaN')
                    exc.append(f"seed{s}({','.join(why)})"); continue
                diffs.append(va - vb)
            md = float(np.median(diffs)) if diffs else float('nan')
            lo, hi = boot_ci(diffs)
            out.append(dict(part='B', series=series, key=f'{A}-{B}', n=len(diffs),
                            median='', q1='', q3='', med_diff=num(md),
                            ci_lo=num(lo), ci_hi=num(hi),
                            excluded_pairs=';'.join(exc)))

    cols = ['part', 'series', 'key', 'n', 'median', 'q1', 'q3',
            'med_diff', 'ci_lo', 'ci_hi', 'excluded_pairs']
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in out:
            w.writerow(r)
    print(f'wrote {args.out} ({len(out)} rows)\n')

    # ---- print A ----
    print('=' * 70)
    print('A) time_to_recover per series x condition : n(non-NaN), median, Q1, Q3')
    print('=' * 70)
    print(f"{'series':14s}{'cond':10s}{'n':>4s}{'median':>10s}{'Q1':>10s}{'Q3':>10s}")
    print('-' * 58)
    for r in out:
        if r['part'] == 'A':
            print(f"{r['series']:14s}{r['key']:10s}{r['n']:>4d}"
                  f"{(r['median'] or 'NaN'):>10s}{(r['q1'] or 'NaN'):>10s}{(r['q3'] or 'NaN'):>10s}")
        if r['part'] == 'A' and r['key'] == 'B2':
            print()

    # ---- print B ----
    print('=' * 92)
    print('B) matched-pair median diff (plan exclusion), bootstrap 95% CI seed0; no test')
    print('=' * 92)
    print(f"{'series':14s}{'comparison':14s}{'n':>4s}{'med_diff':>11s}{'boot95CI':>24s}  n_excluded")
    print('-' * 75)
    for r in out:
        if r['part'] == 'B':
            ci = f"[{r['ci_lo']},{r['ci_hi']}]" if r['ci_lo'] else 'NaN'
            nexc = len([x for x in r['excluded_pairs'].split(';') if x])
            print(f"{r['series']:14s}{r['key']:14s}{r['n']:>4d}"
                  f"{(r['med_diff'] or 'NaN'):>11s}{ci:>24s}  {nexc}")
        if r['part'] == 'B' and r['key'] == 'Proposed-B2':
            print()


if __name__ == '__main__':
    main()
