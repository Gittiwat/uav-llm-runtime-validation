"""Corrected S1 time_to_recover (read-only). Reads runs_full/*, writes only analysis_out/.

Per Addendum 3 of docs/ANALYSIS_PLAN_stage3.md. This does NOT modify metrics.py or
runs_full/run_summary.csv. It recomputes ONLY the S1 affected-target selection, which in
metrics.py (_time_to_recover, L282-289) keys on the failed drone's first EPISODE_END with
time >= t_ev; that EPISODE_END is logged at t_ev-0.001 in 20/60 S1 runs, so the strict
>= excludes it and yields NaN. Everything after the affected set is taken VERBATIM from
metrics.py L296-311 (copied below with line citations). No time-tolerance parameter.
"""
import argparse
import csv
import json
import math
import os


# ---- verbatim from metrics.py L46-52 (the _f helper), needed by the copied block ----
def _f(v):
    if v is None or v == '':
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def last_attempt_rundir(attempts_csv):
    """rundir of the LAST attempt per (scenario,seed,condition) = the one metrics used."""
    best = {}
    for a in csv.DictReader(open(attempts_csv)):
        k = (a['scenario'], int(a['seed']), a['condition'])
        ai = int(a['attempt'])
        if k not in best or ai > best[k][0]:
            best[k] = (ai, a['rundir'])
    return {k: v[1] for k, v in best.items()}


def corrected_affected(rows, did, t_ev):
    """Corrected S1 affected target (Addendum 3): target of the failed drone's LAST ASSIGN
    with time <= t_ev, provided the drone had NOT REACHED that target before t_ev.
    Returns (affected_list, release_delta) where release_delta = EPISODE_END(reached=0)
    time - t_ev for that drone+target (None if no such EPISODE_END)."""
    # latest ASSIGN of the failed drone at or before t_ev
    last_assign = None  # (time, target_id)
    for r in rows:
        if (r['event_type'] == 'ASSIGN' and str(r.get('drone_id')) == did
                and _f(r['time']) is not None and _f(r['time']) <= t_ev
                and r.get('target_id')):
            ta = _f(r['time'])
            if last_assign is None or ta >= last_assign[0]:
                last_assign = (ta, r['target_id'])
    if last_assign is None:
        return [], None
    tid = last_assign[1]
    # was that target already REACHED (reached=1) by this drone before t_ev? -> idle -> empty
    for r in rows:
        if (r['event_type'] == 'REACHED' and str(r.get('drone_id')) == did
                and str(r.get('target_id')) == str(tid) and _f(r.get('reached')) == 1
                and _f(r['time']) is not None and _f(r['time']) < t_ev):
            return [], None
    # verify a fail EPISODE_END(reached=0) for this drone+target exists; record its delta
    release_delta = None
    for r in rows:
        if (r['event_type'] == 'EPISODE_END' and str(r.get('drone_id')) == did
                and str(r.get('target_id')) == str(tid) and _f(r.get('reached')) == 0
                and _f(r['time']) is not None):
            release_delta = _f(r['time']) - t_ev
            break
    return [tid], release_delta


def ttr_from_affected(rows, affected, t_ev):
    """VERBATIM logic from metrics.py L296-311 (only variable `rows`,`affected`,`t_ev`
    supplied here; body unchanged)."""
    # --- begin copy metrics.py L296-311 ---
    reach_time = {}
    for r in rows:
        if r['event_type'] == 'REACHED' and _f(r.get('reached')) == 1:
            reach_time[str(r['target_id'])] = _f(r['time'])

    per = {}
    recovered = []
    for tid in affected:
        rt = reach_time.get(str(tid))
        if rt is not None and rt >= t_ev:
            per[str(tid)] = round(rt - t_ev, 3)
            recovered.append(rt - t_ev)
        else:
            per[str(tid)] = None
    ttr = max(recovered) if recovered else float('nan')
    return ttr, per
    # --- end copy metrics.py L296-311 ---


def main():
    base = '/home/user/drone_ws'
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summary', default=f'{base}/runs_full/run_summary.csv')
    ap.add_argument('--root', default=base, help='folder that holds runs_full_p1 and runs_full_p2')
    ap.add_argument('--attempts', default=f'{base}/runs_full/attempts_log.csv')
    ap.add_argument('--out', default=f'{base}/analysis_out/s1_ttr_corrected.csv')
    args = ap.parse_args()
    if '/runs_full/' in args.out:
        raise SystemExit('refusing to write under runs_full/')

    rundirs = last_attempt_rundir(args.attempts)
    summ = [r for r in csv.DictReader(open(args.summary)) if r['scenario'] == 'S1']

    out_rows = []
    for s in sorted(summ, key=lambda r: (int(r['seed']),
                    {'B1': 0, 'Proposed': 1, 'B2': 2}[r['condition']])):
        d = rundirs[('S1', int(s['seed']), s['condition'])]
        d = os.path.join(args.root, d.split('/drone_ws/')[-1])
        rows = list(csv.DictReader(open(os.path.join(d, 'events.csv'))))
        inj = next((r for r in rows if r['event_type'] == 'EVENT_INJECT'), None)
        ev = json.loads(inj['extra']) if inj and inj['extra'] else {}
        did = str(ev.get('drone_id')); t_ev = _f(inj['time'])
        aff_c, delta = corrected_affected(rows, did, t_ev)
        ttr_c, per_c = ttr_from_affected(rows, aff_c, t_ev)
        # original values straight from the summary row (what metrics.py produced)
        ttr_o = s['time_to_recover'].strip()
        try:
            per_o = json.loads(s['time_to_recover_per_target'] or '{}')
        except json.JSONDecodeError:
            per_o = {}
        aff_o = sorted(per_o.keys())
        is_nan = isinstance(ttr_c, float) and math.isnan(ttr_c)
        out_rows.append(dict(
            run_id=s['run_id'], condition=s['condition'], seed=s['seed'],
            success=s['success'], ttr_original=ttr_o,
            # (1) full-precision repr of the float, NaN -> empty string
            ttr_corrected=('' if is_nan else repr(ttr_c)),
            _ttr_c_float=ttr_c,
            affected_original=';'.join(aff_o), affected_corrected=';'.join(aff_c),
            release_delta=('' if delta is None else f'{delta:+.4f}'),
            rundir=os.path.basename(d)))

    cols = ['run_id', 'condition', 'seed', 'success', 'ttr_original', 'ttr_corrected',
            'affected_original', 'affected_corrected', 'release_delta', 'rundir']
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in out_rows:
            w.writerow({k: r[k] for k in cols})

    # ---- validation report ----
    orig_nonan = [r for r in out_rows if r['ttr_original'] != '']
    orig_nan = [r for r in out_rows if r['ttr_original'] == '']

    # (2) numeric comparison: equal iff abs(corr - orig) <= 1e-9 (float repr slack, NOT a
    #     time tolerance). Also report the max abs difference over the 39 runs.
    TOL = 1e-9
    eq, neq, max_abs = [], [], 0.0
    for r in orig_nonan:
        corr = r['_ttr_c_float']; orig = float(r['ttr_original'])
        if isinstance(corr, float) and math.isnan(corr):
            neq.append((r, float('nan'))); continue
        diff = abs(corr - orig)
        max_abs = max(max_abs, diff)
        (eq if diff <= TOL else neq).append((r, diff))

    # (3) affected-set equality (as sets) over the 39 runs
    aff_eq = [r for r in orig_nonan
              if set(filter(None, r['affected_corrected'].split(';')))
              == set(filter(None, r['affected_original'].split(';')))]
    aff_neq = [r for r in orig_nonan
               if set(filter(None, r['affected_corrected'].split(';')))
               != set(filter(None, r['affected_original'].split(';')))]

    now_val = [r for r in orig_nan if r['ttr_corrected'] != '']
    still_nan = [r for r in orig_nan if r['ttr_corrected'] == '']

    print(f'wrote {args.out} ({len(out_rows)} rows)')
    print(f'\n[VALIDATION value] {len(orig_nonan)} originally-non-NaN runs: '
          f'{len(eq)} equal (|corr-orig|<=1e-9), {len(neq)} differ ; '
          f'max |corr-orig| = {max_abs:.3e}')
    for r, dff in neq:
        print(f'   DIFFER {r["run_id"]}: orig={r["ttr_original"]} '
              f'corr={r["ttr_corrected"]} absdiff={dff}')
    print(f'\n[VALIDATION affected-set] {len(aff_eq)}/{len(orig_nonan)} '
          f'affected_corrected == affected_original ; {len(aff_neq)} differ')
    for r in aff_neq:
        print(f'   AFF DIFFER {r["run_id"]}: orig={{{r["affected_original"]}}} '
              f'corr={{{r["affected_corrected"]}}}')
    passed = (len(neq) == 0 and len(aff_neq) == 0)
    print(f'\n[Addendum-3 PASS CRITERION] all 39 value-equal AND affected-set-equal: '
          f'{"PASS" if passed else "FAIL"}')
    print(f'\n[RECOVERED] {len(orig_nan)} originally-NaN runs: '
          f'{len(now_val)} now have a value ; {len(still_nan)} still NaN')
    for r in still_nan:
        print(f'   STILL NaN {r["run_id"]}: aff_c={r["affected_corrected"] or "(empty)"} '
              f'release_delta={r["release_delta"] or "-"}')


if __name__ == '__main__':
    main()
