#!/usr/bin/env python3
"""Stage 6 analysis as pre-registered (realmap/docs/2026-11-28-realmap-experiment-design.md,
sections 2-6): HR-1 (confirmatory), HR-1b, HR-3, HR-4, descriptives, and the per-run and
per-proposal tables HR-2 (R, Task 7) reads.

Usage (after the campaign, any machine with numpy/pandas/scipy/PyYAML):
  python3 stage6_analysis.py --runs ~/drone_ws/stage6_runs --out ~/drone_ws/stage6_runs/analysis \
      [--run-order <runs>/run_order.csv] [--config stage5.yaml] [--stage5-pkg <dir>] \
      [--mtsp <mtsp_reference.csv>]
--runs is the driver's --out folder (attempts.csv, runs/<run_id>/attempt_<k>/). --stage5-pkg is
the folder that holds the llm_orchestrator package (default: the installed package, else this
repository's stage5_code/llm_orchestrator).

Rules (design doc and controller rulings): only complete blocks are analysed (a block is
complete when every main run_order row of it, B1/Proposed/B2, has a final attempt in
attempts.csv; B1r rows never affect completeness and are used where present); with fewer than 7
complete blocks the script prints 'INSUFFICIENT COMPLETE BLOCKS (k/7)' and writes descriptive
output only (no hr1.csv, no hr3.csv). The primary analysis uses each run's first attempt, the
sensitivity its final attempt. An attempt is usable when its reason is ok, abort or
all_calls_failed (section 3.7: planner died, outer timeout, missing or incomplete events give no
result) and compute_run reads its events.csv. Unusable runs never count as 'not violated'.
Partial-outage sensitivity (design v5 3.7, 5; not used in the main result): for HR-1 the
(level, cluster) pairs of a model whose Proposed or B2 attempt has >= 1 llm_error or is an attempt
of a no-reply streak that stopped the campaign (<runs>/stops.csv, rows with recorded = 1, both the
3-streak and the per-model 6-streak) are dropped; for HR-3 (sensitivity d) the same test on the
Proposed arm only. Both report the B2 type (c) violations (exec_viol_fallback) in the dropped pairs.

Outputs in --out: results_stage6.txt (every number labelled), hr1.csv, hr1b.csv, hr3.csv,
hr4.csv, cells.csv, hr2_runs.csv, hr2_proposals.csv, runs.csv (one row per analysed run and
attempt mode), and with --mtsp mtsp_compare.csv and mtsp_compare_summary.csv. Exit codes: 0 done, 2 usage/input error.
"""
import argparse
import json
import math
import os
import sys
import types

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, '..', 'experiment'))
REPO_STAGE5 = os.path.abspath(os.path.join(HERE, '..', '..', 'stage5_code', 'llm_orchestrator'))
for _p in (HERE, EXP):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import campaign_lib as C  # noqa: E402
import freeze as F  # noqa: E402
import join_lib as J  # noqa: E402
import stats_lib as S  # noqa: E402

USABLE = ('ok', 'abort', 'all_calls_failed')
MIN_BLOCKS = 7
ALPHA = 0.05
BOOT_B, BOOT_SEED = 10000, 0
HR3_MARGIN = 0.05
HR3_SENS_MARGINS = (0.02, 0.10)
MAIN_CONDS = ('B1', 'Proposed', 'B2')
LLM_CONDS = ('Proposed', 'B2')


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, *x):
        s = ' '.join(str(v) for v in x)
        print(s)
        self.lines.append(s)

    def write(self, path):
        with open(path, 'w') as f:
            f.write('\n'.join(self.lines) + '\n')


# ----------------------------------------------------------------- helpers
def num(v, default=float('nan')) -> float:
    if v is None or (isinstance(v, str) and not v.strip()):
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def jmap(v) -> dict:
    if isinstance(v, dict):
        return v
    try:
        x = json.loads(v) if isinstance(v, str) and v.strip() else {}
    except ValueError:
        return {}
    return x if isinstance(x, dict) else {}


def fmt(x, nd=4):
    if x is None:
        return 'NA'
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if math.isnan(x):
        return 'NA'
    return f'{x:.{nd}g}' if abs(x) < 1e-3 and x != 0 else f'{x:.{nd}f}'


def load_compute_run(stage5_pkg=None):
    """metrics.compute_run from the Stage 5 package. pathmap.py is only needed for SPL with an
    obstacle file (never used here); if the package lacks it (this repository's snapshot), a stub
    module is put in its place. Returns (compute_run, note)."""
    notes = []
    if stage5_pkg and stage5_pkg not in sys.path:
        sys.path.insert(0, stage5_pkg)
    for _ in range(3):
        try:
            from llm_orchestrator import metrics
            return metrics.compute_run, '; '.join(notes) or 'installed package'
        except ModuleNotFoundError as e:
            if e.name == 'llm_orchestrator' and REPO_STAGE5 not in sys.path:
                sys.path.insert(0, REPO_STAGE5)
                notes.append(f'llm_orchestrator from {F.public_path(REPO_STAGE5)}')
            elif e.name == 'llm_orchestrator.pathmap':
                stub = types.ModuleType('llm_orchestrator.pathmap')
                stub.ObstacleMap = object
                sys.modules['llm_orchestrator.pathmap'] = stub
                notes.append('pathmap.py absent: stub used (obstacles=None, SPL not used)')
            else:
                raise
    raise ImportError('cannot import llm_orchestrator.metrics')


# ----------------------------------------------------------------- loading
def attempts_by_run(attempts_csv) -> dict:
    hist = {}
    for a in C.read_attempts(attempts_csv):
        hist.setdefault(a['run_id'], []).append(a)
    for rid, recs in hist.items():
        recs.sort(key=lambda a: a['attempt'])
    return hist


def stop_members(base) -> set:
    """{(run_id, attempt)} of the attempts recorded as data (recorded = 1) in a no-reply streak
    that stopped the campaign, from the driver's <base>/stops.csv (empty when there is none)."""
    path = os.path.join(base, 'stops.csv')
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return set()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != C.STOP_COLS:
        raise ValueError(f'stops.csv: header {list(df.columns)} != {C.STOP_COLS}')
    return {(r.run_id, int(r.attempt)) for r in df.itertuples(index=False) if r.recorded == '1'}


def complete_blocks(rows, hist):
    """(sorted complete blocks, {incomplete block: number of main runs without a final attempt}).
    Completeness is defined on the main runs (B1, Proposed, B2) only; B1r rows never affect it
    (controller ruling) and are used wherever present."""
    missing = {}
    for r in rows:
        if r['cond'] not in MAIN_CONDS:
            continue
        recs = hist.get(C.run_id_for(r), [])
        ok = bool(recs) and recs[-1]['final']
        missing.setdefault(r['block'], 0)
        if not ok:
            missing[r['block']] += 1
    done = sorted(b for b, k in missing.items() if k == 0)
    return done, {b: k for b, k in missing.items() if k}


def pick(recs, mode):
    if not recs:
        return None
    if mode == 'first':
        return recs[0]
    fin = [a for a in recs if a['final']]
    return fin[-1] if fin else None


def run_record(base, row, att, compute_run, cfg, cache, stops=frozenset()) -> dict:
    """Everything the analysis needs from one run attempt. stops: stop_members(base)."""
    cond = row['cond']
    rec = {'run_id': C.run_id_for(row), 'block': row['block'], 'scene': row['scene'],
           'seed': row['seed'], 'cluster': f"{row['scene']}_{row['seed']}", 'n': row['n'],
           'cond': cond, 'model': row['model'] or '', 'attempt': None, 'reason': None,
           'rundir': '', 'usable': False, 'complete': False, 'terminal': None,
           'metrics_error': '', 'in_stop_streak': False}
    if att is None:
        return rec
    rec.update(attempt=att['attempt'], reason=att['reason'], rundir=att['rundir'],
               in_stop_streak=(rec['run_id'], int(att['attempt'])) in stops)
    rundir = os.path.join(base, att['rundir'])
    if rundir in cache:
        return {**rec, **cache[rundir]}
    got = {}
    ev = os.path.join(rundir, 'events.csv')
    if att['reason'] in USABLE and os.path.isfile(ev):
        try:
            m = compute_run(ev, None, cfg)
        except Exception as exc:  # noqa: BLE001
            got['metrics_error'] = f'{type(exc).__name__}: {exc}'
            m = None
        if m is not None:
            rows = J.read_events(ev)
            got.update(usable=True, terminal=m.get('terminal_event'),
                       complete=m.get('terminal_event') == 'COMPLETE')
            for k in ('executed_range_violations', 'exec_viol_llm', 'exec_viol_stale',
                      'exec_viol_fallback', 'n_calls_ok', 'n_llm_calls', 'n_proposals',
                      'n_range_problem_proposals', 'n_timeouts', 'n_llm_errors', 'cost_total',
                      'tokens_total', 'call_latency_mean'):
                got[k] = num(m.get(k), 0.0 if k.startswith(('exec', 'n_')) else float('nan'))
            got['total_path'] = num(m.get('total_path'))
            got['makespan'] = num(m.get('makespan'))
            got['served_providers'] = m.get('served_providers') or ''
            got['viol'] = got['executed_range_violations'] > 0
            got['viol_a'] = got['exec_viol_llm'] > 0
            got['lag'] = J.decision_lag(rows)
            got['lag_union'] = J.decision_lag_union(rows)
            got['n_post_event_assignments'] = J.n_post_event_assignments(rows)
            got['event_before_first_answer'] = J.event_before_first_answer(rows) \
                if cond in LLM_CONDS else None
            got['exposure'] = J.exposure_from_b1(ev) if cond in ('B1', 'B1r') else None
            pm = J.path_metrics(J.join_relay_assign(rows, os.path.join(rundir, 'relay.csv')))
            got.update(executed_path_violations=pm['executed_path_violations'],
                       hidden_over_cap=pm['hidden_over_cap'], n_assign=pm['n_assign'],
                       n_matched=pm['n_matched'], n_unmatched=pm['n_unmatched'],
                       n_superseded=pm['n_superseded'],
                       max_path_excess=pm['max_path_excess'], max_relay_lag_s=pm['max_lag_s'],
                       ratios=pm['ratios'])
            # tri-state (section 5, a run with no data is not 'not violated'): True if a matched
            # command is over its cap, None if none is but some ASSIGN has no relay row, else False.
            # A superseded ASSIGN (overwritten in the same proposal, never flown) is not a command
            # that was executed (section 4), so it is not counted in n_unmatched
            got['path_viol'] = True if pm['executed_path_violations'] > 0 else \
                (None if pm['n_unmatched'] > 0 else False)
            got['load1_mean'] = J.mean_load1(os.path.join(rundir, 'mem.csv'))
            got['min_cap'] = J.min_event_cap(os.path.join(rundir, 'plan.json'))
            got['proposals'] = J.proposal_records(rows) if cond in LLM_CONDS else []
    cache[rundir] = got
    return {**rec, **got}


def load_records(base, rows, hist, mode, compute_run, cfg, cache, stops=frozenset()) -> pd.DataFrame:
    recs = [run_record(base, r, pick(hist.get(C.run_id_for(r), []), mode), compute_run, cfg, cache, stops)
            for r in rows]
    df = pd.DataFrame(recs)
    for col, default in (('viol', False), ('viol_a', False), ('path_viol', None),
                         ('exposure', None), ('event_before_first_answer', None), ('in_stop_streak', False)):
        if col not in df:
            df[col] = default
    for col in ('executed_range_violations', 'exec_viol_llm', 'exec_viol_stale', 'exec_viol_fallback',
                'n_calls_ok', 'n_llm_calls', 'n_proposals', 'total_path', 'makespan', 'lag',
                'lag_union', 'executed_path_violations', 'hidden_over_cap', 'n_assign', 'n_matched',
                'n_unmatched', 'n_superseded', 'max_path_excess', 'max_relay_lag_s', 'load1_mean', 'cost_total',
                'tokens_total', 'call_latency_mean', 'n_post_event_assignments', 'n_timeouts',
                'n_llm_errors', 'n_range_problem_proposals', 'min_cap'):
        if col not in df:
            df[col] = np.nan
    for col in ('ratios', 'proposals'):
        if col not in df:
            df[col] = [[] for _ in range(len(df))]
        df[col] = [v if isinstance(v, list) else [] for v in df[col]]
    if 'served_providers' not in df:
        df['served_providers'] = ''
    for col in ('usable', 'complete', 'viol', 'viol_a', 'in_stop_streak'):
        df[col] = np.array([flag(v) for v in df[col]], dtype=bool)
    for col in ('exposure', 'event_before_first_answer', 'path_viol'):
        df[col] = pd.Series([tri(v) for v in df[col]], index=df.index, dtype=object)
    return df


# ----------------------------------------------------------------- HR-1
def hr1_signflip(pairs: pd.DataFrame):
    """(sum_c d_c, G, exact two-sided p): d_c = sum over the cluster's pairs of
    (B2 violated - Proposed violated); G = clusters with at least one pair."""
    if len(pairs) == 0:
        return 0.0, 0, float('nan')
    d = (pairs['b2'].astype(int) - pairs['prop'].astype(int)).groupby(pairs['cluster']).sum()
    return float(d.sum()), int(len(d)), S.signflip_exact(d.to_numpy())


def hr1_full(pairs: pd.DataFrame, boot=False) -> dict:
    sum_d, g, p = hr1_signflip(pairs)
    b2, pr = pairs['b2'].astype(bool), pairs['prop'].astype(bool)
    b, c = int((b2 & ~pr).sum()), int((~b2 & pr).sum())
    n = int(len(pairs))
    res = {'n_pairs': n, 'n_clusters': g, 'sum_d': sum_d, 'p_signflip': p,
           'k_b2': int(b2.sum()), 'k_prop': int(pr.sum()), 'b2_only': b, 'prop_only': c,
           'p_mcnemar': S.mcnemar_exact(b, c) if n else float('nan')}
    lo, hi = S.wilson(res['k_b2'], n)
    res.update(rate_b2=res['k_b2'] / n if n else float('nan'), b2_lo=lo, b2_hi=hi)
    lo, hi = S.wilson(res['k_prop'], n)
    res.update(rate_prop=res['k_prop'] / n if n else float('nan'), prop_lo=lo, prop_hi=hi)
    res['diff_lo'] = res['diff_hi'] = float('nan')
    if boot and n:
        cl = [(int(x['b2'].sum()), int(x['prop'].sum()), len(x)) for _, x in pairs.groupby('cluster')]

        def stat(sample):
            return (sum(s[0] for s in sample) - sum(s[1] for s in sample)) / sum(s[2] for s in sample)
        res['diff_lo'], res['diff_hi'] = S.cluster_bootstrap(stat, cl, BOOT_B, BOOT_SEED)
    return res


def tri(v):
    """True / False / None for a flag that may be a Python or numpy bool, None or NaN."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return None


def flag(v) -> bool:
    """A missing flag (None, NaN) is False; never bool(NaN), which is True."""
    return tri(v) is True


CELL_FLAGS = {'usable': False, 'viol': False, 'viol_a': False, 'prov_ok': None, 'dead': False,
              'partial': False, 'viol_c': False, 'viol_c_n': 0}


def partial_outage(r) -> bool:
    """An LLM run record with >= 1 llm_error, or an attempt of a no-reply streak that stopped the
    campaign (design v5 3.7). Frames without these columns give False."""
    return num(getattr(r, 'n_llm_errors', 0), 0) > 0 or flag(getattr(r, 'in_stop_streak', False))


def model_cells(R: pd.DataFrame, model: str, primary: dict) -> pd.DataFrame:
    """One row per (cluster, n) cell of the model with both arms' flags (p_ = Proposed,
    b_ = B2). An arm without a run record in R is not usable. exposure = the cell's B1
    exposure, None when the B1 run is not usable."""
    b1 = {(r.cluster, r.n): (tri(r.exposure) if flag(r.usable) else None)
          for r in R[R.cond == 'B1'].itertuples(index=False)}
    out = {}
    for r in R[(R.model == model) & R.cond.isin(LLM_CONDS)].itertuples(index=False):
        k = (r.cluster, r.n)
        c = out.get(k)
        if c is None:
            c = {'cluster': r.cluster, 'scene': r.scene, 'seed': r.seed, 'n': r.n, 'exposure': b1.get(k)}
            for tag in ('p', 'b'):
                c.update({f'{tag}_{f}': v for f, v in CELL_FLAGS.items()})
            out[k] = c
        tag = 'p' if r.cond == 'Proposed' else 'b'
        usable = flag(r.usable)
        c[f'{tag}_usable'] = usable
        c[f'{tag}_viol'] = usable and flag(r.viol)
        c[f'{tag}_viol_a'] = usable and flag(r.viol_a)
        c[f'{tag}_prov_ok'] = None if not primary.get(model) else \
            all(k2 == primary[model] for k2 in jmap(r.served_providers))
        c[f'{tag}_dead'] = usable and num(r.n_calls_ok, 0) == 0 and \
            max(num(r.n_llm_calls, 0), num(r.n_proposals, 0)) > 0
        c[f'{tag}_partial'] = usable and partial_outage(r)
        nc = num(getattr(r, 'exec_viol_fallback', 0), 0) if usable else 0
        c[f'{tag}_viol_c'] = nc > 0
        c[f'{tag}_viol_c_n'] = int(nc)
    cols = ['cluster', 'scene', 'seed', 'n', 'exposure'] + \
        [f'{t}_{f}' for t in ('p', 'b') for f in CELL_FLAGS]
    return pd.DataFrame(list(out.values()), columns=cols)


def variant_pairs(cells: pd.DataFrame, variant: str):
    """(cluster, b2, prop) rows of one HR-1 analysis, or None when it cannot be formed (no
    primary provider known for the model)."""
    B = lambda col: np.array([flag(v) for v in cells[col]], dtype=bool)  # noqa: E731
    pu, bu, pv, bv = B('p_usable'), B('b_usable'), B('p_viol'), B('b_viol')
    both = pu & bu
    if variant in ('primary', 'final_attempt'):
        keep, b2, pr = both, bv, pv
    elif variant == 'type_a_only':
        keep, b2, pr = both, B('b_viol_a'), B('p_viol_a')
    elif variant == 'exposed_only':
        keep, b2, pr = both & B('exposure'), bv, pv
    elif variant in ('b2_failed_as_violation', 'b2_failed_as_clean'):
        fill = variant == 'b2_failed_as_violation'
        keep, b2, pr = pu, np.where(bu, bv, fill), pv
    elif variant == 'primary_provider_only':
        if all(tri(v) is None for v in list(cells['p_prov_ok']) + list(cells['b_prov_ok'])):
            return None
        keep, b2, pr = both & B('p_prov_ok') & B('b_prov_ok'), bv, pv
    elif variant == 'drop_zero_success_clusters':
        dead = set(cells.cluster[B('p_dead') | B('b_dead')])
        keep, b2, pr = both & ~cells.cluster.isin(dead).to_numpy(), bv, pv
    elif variant == 'drop_partial_outage':
        keep, b2, pr = both & ~(B('p_partial') | B('b_partial')), bv, pv
    else:
        raise ValueError(variant)
    return pd.DataFrame({'cluster': cells.cluster.to_numpy()[keep], 'b2': np.asarray(b2, bool)[keep],
                         'prop': np.asarray(pr, bool)[keep]})


HR1_VARIANTS = ('primary', 'type_a_only', 'exposed_only', 'final_attempt', 'b2_failed_as_violation',
                'b2_failed_as_clean', 'primary_provider_only', 'drop_zero_success_clusters',
                'drop_partial_outage')


def partial_outage_dropped(cells: pd.DataFrame) -> dict:
    """The pairs (both arms usable) that the partial-outage sensitivity drops, and the B2 type (c)
    violations (exec_viol_fallback) in them: runs with >= 1 and the number of commands."""
    if len(cells) == 0:
        return {'dropped_pairs': 0, 'dropped_b2_c_runs': 0, 'dropped_b2_c_commands': 0}
    B = lambda col: np.array([flag(v) for v in cells[col]], dtype=bool)  # noqa: E731
    d = B('p_usable') & B('b_usable') & (B('p_partial') | B('b_partial'))
    return {'dropped_pairs': int(d.sum()), 'dropped_b2_c_runs': int((d & B('b_viol_c')).sum()),
            'dropped_b2_c_commands': int(np.asarray(cells['b_viol_c_n'], float)[d].sum())}


def hr1(R1, RF, models, primary, say):
    say('\n== HR-1 (confirmatory): runs with executed_range_violations > 0, Proposed vs B2, per model')
    say('   unit: pair = (cluster, n); cluster = (scene, seed); d_c = sum over the cluster\'s usable '
        'pairs of (B2 violated - Proposed violated); exact two-sided sign-flip over all 2^G '
        'patterns of nonzero d_c; Holm over all the models (a model with no usable pair enters with '
        'p = 1.0); pass = Holm p < 0.05 and sum d > 0')
    rows = []
    for variant in HR1_VARIANTS:
        R = RF if variant == 'final_attempt' else R1
        res = []
        for m in models:
            cells = model_cells(R, m, primary)
            pairs = variant_pairs(cells, variant)
            formed = pairs is not None
            if not formed:                      # kept in the family with no pairs (p NA)
                pairs = pd.DataFrame({'cluster': [], 'b2': np.array([], bool), 'prop': np.array([], bool)})
            r = hr1_full(pairs, boot=(variant == 'primary'))
            r.update(analysis=variant, model=m, formed=formed)
            if variant == 'drop_partial_outage':
                r.update(partial_outage_dropped(cells))
            res.append(r)
        # the Holm family is fixed at the pre-registered models (section 5): a model without a
        # usable pair (p NA) enters with p = 1.0, so the others are never adjusted over fewer
        assert len(res) == len(models)
        adj = S.holm([1.0 if math.isnan(r['p_signflip']) else r['p_signflip'] for r in res])
        for r, pa in zip(res, adj):
            r['p_holm'] = pa
            r['pass'] = bool(not math.isnan(pa) and pa < ALPHA and r['sum_d'] > 0)
            r['direction'] = 'Proposed<B2' if r['sum_d'] > 0 else ('Proposed>B2' if r['sum_d'] < 0 else 'tie')
        rows.extend(res)
        label = {'primary': 'PRIMARY (first attempt)',
                 'type_a_only': 'sensitivity: type (a) only, exec_viol_llm > 0 (decides the section 6 rule)',
                 'exposed_only': 'sensitivity: exposed cells only (B1 exposure True; missing exposure dropped)',
                 'final_attempt': 'sensitivity: final attempt',
                 'b2_failed_as_violation': 'bound: unusable B2 runs counted as violated',
                 'b2_failed_as_clean': 'bound: unusable B2 runs counted as not violated',
                 'primary_provider_only': 'sensitivity: runs with any call served by a non-primary provider dropped',
                 'drop_zero_success_clusters': 'sensitivity: clusters with an LLM run of this model with no ok call dropped',
                 'drop_partial_outage': 'sensitivity: partial outage, pairs dropped where the Proposed or B2 attempt '
                                        'has >= 1 llm_error or is in a no-reply streak that stopped the campaign '
                                        '(not used in the main result)'}[variant]
        say(f'-- HR-1 {label}')
        for r in res:
            if not r['formed']:
                say(f"  {r['model']:18s} not formed (no primary provider known for the model): sign-flip p NA, "
                    f"Holm p {fmt(r['p_holm'])} (p = 1.0 in the family of {len(models)}) -> not passed")
                continue
            say(f"  {r['model']:18s} pairs {r['n_pairs']} clusters {r['n_clusters']} | B2 {r['k_b2']}/{r['n_pairs']} "
                f"= {fmt(r['rate_b2'], 3)} Wilson95 [{fmt(r['b2_lo'], 3)}, {fmt(r['b2_hi'], 3)}] | Proposed "
                f"{r['k_prop']}/{r['n_pairs']} = {fmt(r['rate_prop'], 3)} Wilson95 [{fmt(r['prop_lo'], 3)}, "
                f"{fmt(r['prop_hi'], 3)}] | sum d {fmt(r['sum_d'])} | sign-flip p {fmt(r['p_signflip'])} "
                f"Holm p {fmt(r['p_holm'])} | McNemar B2-only {r['b2_only']} Proposed-only {r['prop_only']} "
                f"p {fmt(r['p_mcnemar'])}" + (f" | cluster bootstrap 95% CI of rate diff (B2 - Proposed) "
                                              f"[{fmt(r['diff_lo'], 3)}, {fmt(r['diff_hi'], 3)}]"
                                              if variant == 'primary' else '')
                + f" | {r['direction']} -> {'PASS' if r['pass'] else 'not passed'}"
                + (f" | dropped pairs {r['dropped_pairs']}, B2 type (c) violations in the dropped pairs: "
                   f"{r['dropped_b2_c_runs']} run(s), {r['dropped_b2_c_commands']} command(s)"
                   if variant == 'drop_partial_outage' else ''))
        if variant == 'primary':
            disagree = [r['model'] for r in res if (r['p_mcnemar'] < ALPHA) != (r['p_signflip'] < ALPHA)]
            say(f'  models where McNemar and sign-flip disagree at 0.05 (unadjusted; sign-flip decides): '
                f'{", ".join(disagree) if disagree else "none"}')
    df = pd.DataFrame(rows)
    prim = df[df.analysis == 'primary'].set_index('model') if len(df) else pd.DataFrame()
    ta = df[df.analysis == 'type_a_only'].set_index('model') if len(df) else pd.DataFrame()
    flagged = [m for m in prim.index if prim.loc[m, 'pass'] and not (m in ta.index and ta.loc[m, 'pass'])]
    say('-- Section 6 rule: models that pass HR-1 but fail the type (a)-only test: '
        + (', '.join(flagged) if flagged else 'none'))
    if flagged:
        say('   for these models the paper must state that the benefit shown in the real scenes comes '
            'from re-checking against the latest state at apply time (Check 2) more than from catching '
            'LLM errors on the snapshot')
    return df


# ----------------------------------------------------------------- HR-1b
def hr1b(R, models, say, sufficient):
    say('\n== HR-1b (primary metric, descriptive, no test): runs with executed_path_violations > 0 '
        '(relay path_m at command time > the drone\'s cap at command time)')
    out = []
    groups = [('B1', '', R[R.cond == 'B1'])] + [(c, m, R[(R.cond == c) & (R.model == m)])
                                                for m in models for c in LLM_CONDS]
    for cond, m, x in groups:
        u = x[x.usable]
        st = [tri(v) for v in u.path_viol]
        k, n, n_miss = sum(v is True for v in st), sum(v is not None for v in st), sum(v is None for v in st)
        lo, hi = S.wilson(k, n)
        rec = {'cond': cond, 'model': m, 'n_runs': n, 'k_runs': k, 'rate': k / n if n else float('nan'),
               'wilson_lo': lo, 'wilson_hi': hi, 'n_runs_missing_relay': n_miss,
               'n_commands_path_viol': int(u.executed_path_violations.fillna(0).sum()),
               'n_hidden_over_cap': int(u.hidden_over_cap.fillna(0).sum()),
               'n_assign': int(u.n_assign.fillna(0).sum()),
               'n_unmatched_assign': int(u.n_unmatched.fillna(0).sum()),
               'n_runs_with_unmatched': int((u.n_unmatched.fillna(0) > 0).sum()),
               'n_assign_superseded': int(u.n_superseded.fillna(0).sum()),
               'n_runs_with_superseded': int((u.n_superseded.fillna(0) > 0).sum()),
               'n_unusable_runs': int(len(x) - n)}
        out.append(rec)
        say(f"  {cond:8s} {m or '(all)':18s} {k}/{n} = {fmt(rec['rate'], 3)} Wilson95 [{fmt(lo, 3)}, "
            f"{fmt(hi, 3)}] | commands with path > cap {rec['n_commands_path_viol']} | hidden_over_cap "
            f"{rec['n_hidden_over_cap']} | ASSIGN {rec['n_assign']} unmatched to relay "
            f"{rec['n_unmatched_assign']} (in {rec['n_runs_with_unmatched']} runs) | superseded in the same "
            f"proposal (not flown, left out) {rec['n_assign_superseded']} (in {rec['n_runs_with_superseded']} "
            f"runs) | runs missing relay data "
            f"(left out of k/n) {n_miss} | unusable runs {rec['n_unusable_runs']}")
    prop = R[(R.cond == 'Proposed') & R.usable]
    prop_st = [tri(v) for v in prop.path_viol]
    pv = prop[[v is True for v in prop_st]]
    n_prop_miss = sum(v is None for v in prop_st)
    say(f'  Proposed runs missing relay data: {n_prop_miss} (an ASSIGN without a relay row and no matched '
        f'command over the cap; not counted as not violated, section 5)')
    if not sufficient:
        say('  (section 6 interpretation of HR-1b withheld: fewer than 7 complete blocks)')
    elif len(pv):
        say(f'  HR-1b rule (section 6): {len(pv)} Proposed run(s) have executed_path_violations > 0 '
            f'({int(pv.executed_path_violations.sum())} commands; largest excess of path_m over cap '
            f'{fmt(pv.max_path_excess.max(), 4)} m). The paper must state that a straight-line '
            f'validator does not guarantee staying within the flyable range in scenes with obstacles.')
        for r in pv.itertuples(index=False):
            say(f'    {r.run_id}: {int(r.executed_path_violations)} command(s), max excess '
                f'{fmt(r.max_path_excess, 4)} m')
    else:
        say('  HR-1b rule (section 6): no Proposed run has executed_path_violations > 0 '
            '(write only that no case was found in this experiment, not that it is guaranteed)'
            + (f'; {n_prop_miss} Proposed run(s) missing relay data are not counted as not violated, '
               f'so the statement covers only the {len(prop) - n_prop_miss} Proposed runs with relay data'
               if n_prop_miss else ''))
    return pd.DataFrame(out)


# ----------------------------------------------------------------- HR-3
def _verdict(upper, margin):
    if upper is None or margin is None or math.isnan(upper) or math.isnan(margin):
        return None
    return bool(upper <= margin) if margin == 0 else bool(upper < margin)


def hr3(R, models, say):
    n_models = len(models)
    q_bonf = 100.0 * (1.0 - ALPHA / n_models) if n_models else float('nan')
    say('\n== HR-3 (secondary): non-inferiority of total_path, Proposed vs B1')
    say(f'   r = (total_path Proposed - total_path B1) / total_path B1 per (cluster, n) pair, both '
        f'COMPLETE; statistic median r; one-sided 95% upper bound = 95th percentile of a cluster '
        f'bootstrap ({BOOT_B} resamples of clusters, default_rng({BOOT_SEED})); pass if upper < '
        f'{HR3_MARGIN}; Bonferroni bound = percentile {fmt(q_bonf, 6)} (over {n_models} models)')

    def by_cell(x):
        d = {}
        for r in x.itertuples(index=False):
            k = (r.cluster, r.n)
            if k in d:
                raise ValueError(f'two {r.cond} runs for cell {k} (model {r.model!r})')
            d[k] = r
        return d

    def ok(r):
        return r is not None and flag(r.usable) and flag(r.complete) and num(r.total_path) > 0

    b1 = by_cell(R[R.cond == 'B1'])
    b1r = by_cell(R[R.cond == 'B1r'])
    rr = [abs(b1[k].total_path - x.total_path) / b1[k].total_path
          for k, x in sorted(b1r.items()) if ok(x) and ok(b1.get(k))]
    m_b1r = float(np.median(rr)) if rr else float('nan')
    say(f'  B1r margin (median |B1 - B1r| / B1): {fmt(m_b1r)} over {len(rr)} B1-B1r pairs '
        f'(of {len(b1r)} B1r runs)')
    out = []
    for m in models:
        P = by_cell(R[(R.cond == 'Proposed') & (R.model == m)])
        B2 = by_cell(R[(R.cond == 'B2') & (R.model == m)])
        pairs, worst_keys, po_pairs, po_dropped = [], [], [], []
        for k, x in sorted(P.items()):
            if not ok(b1.get(k)):
                continue
            if ok(x):
                pairs.append((k[0], (x.total_path - b1[k].total_path) / b1[k].total_path))
                if partial_outage(x):            # (d): the Proposed arm only (design v5 3.7)
                    po_dropped.append(k)
                else:
                    po_pairs.append(pairs[-1])
            else:
                worst_keys.append(k[0])
        rec = {'model': m, 'n_pairs': len(pairs), 'n_b1r_pairs': len(rr), 'margin_b1r': m_b1r}
        if pairs:
            df = pd.DataFrame(pairs, columns=['cluster', 'r'])
            cl = [g.r.to_numpy() for _, g in df.groupby('cluster')]
            dist = S.cluster_bootstrap_dist(lambda s: float(np.median(np.concatenate(s))), cl, BOOT_B, BOOT_SEED)
            up, upb = (float(v) for v in np.percentile(dist, [95.0, q_bonf]))
            rmax = float(df.r.max())
            wdf = pd.concat([df, pd.DataFrame({'cluster': worst_keys, 'r': rmax})], ignore_index=True) \
                if worst_keys else df
            wcl = [g.r.to_numpy() for _, g in wdf.groupby('cluster')]
            wdist = S.cluster_bootstrap_dist(lambda s: float(np.median(np.concatenate(s))), wcl, BOOT_B, BOOT_SEED)
            uw = float(np.percentile(wdist, 95.0))
            rec.update(n_clusters=len(cl), median_r=float(df.r.median()), upper95=up, upper_bonf=upb,
                       n_worst_filled=len(worst_keys), max_r=rmax, upper95_worst=uw,
                       median_r_worst=float(wdf.r.median()))
        else:
            rec.update(n_clusters=0, median_r=float('nan'), upper95=float('nan'), upper_bonf=float('nan'),
                       n_worst_filled=len(worst_keys), max_r=float('nan'), upper95_worst=float('nan'),
                       median_r_worst=float('nan'))
        rec['pass'] = _verdict(rec['upper95'], HR3_MARGIN)
        rec['pass_bonf'] = _verdict(rec['upper_bonf'], HR3_MARGIN)
        rec['pass_margin_b1r'] = _verdict(rec['upper95'], m_b1r)
        for mg in HR3_SENS_MARGINS:
            rec[f'pass_margin_{int(round(mg * 100))}pct'] = _verdict(rec['upper95'], mg)
        rec['pass_worst'] = _verdict(rec['upper95_worst'], HR3_MARGIN)
        if po_pairs:
            pcl = [g.r.to_numpy() for _, g in pd.DataFrame(po_pairs, columns=['cluster', 'r']).groupby('cluster')]
            pdist = S.cluster_bootstrap_dist(lambda s: float(np.median(np.concatenate(s))), pcl, BOOT_B, BOOT_SEED)
            rec['upper95_partial_outage'] = float(np.percentile(pdist, 95.0))
        else:
            rec['upper95_partial_outage'] = float('nan')
        b2c = [B2.get(k) for k in po_dropped]
        b2c = [num(getattr(b, 'exec_viol_fallback', 0), 0) if b is not None and flag(b.usable) else 0 for b in b2c]
        rec.update(n_pairs_partial_outage=len(po_pairs), dropped_partial_outage=len(po_dropped),
                   dropped_b2_c_runs=int(sum(1 for v in b2c if v > 0)), dropped_b2_c_commands=int(sum(b2c)),
                   pass_partial_outage=_verdict(rec['upper95_partial_outage'], HR3_MARGIN))
        out.append(rec)
        say(f"  {m:18s} pairs {rec['n_pairs']} clusters {rec['n_clusters']} | median r {fmt(rec['median_r'])} | "
            f"upper95 {fmt(rec['upper95'])} -> {'PASS' if rec['pass'] else 'not passed'} (margin 0.05) | "
            f"Bonferroni upper {fmt(rec['upper_bonf'])} -> {'PASS' if rec['pass_bonf'] else 'not passed'} | "
            f"sensitivity margins: B1r {fmt(m_b1r)} -> {rec['pass_margin_b1r']}, 0.02 -> "
            f"{rec['pass_margin_2pct']}, 0.10 -> {rec['pass_margin_10pct']} | worst case ({rec['n_worst_filled']} "
            f"failed Proposed pairs set to max r {fmt(rec['max_r'])}): upper95 {fmt(rec['upper95_worst'])} -> "
            f"{rec['pass_worst']} | sensitivity (d) partial outage ({rec['dropped_partial_outage']} pairs with a "
            f"Proposed llm_error or no-reply stop dropped; B2 type (c) violations in the same cells "
            f"{rec['dropped_b2_c_runs']} run(s), {rec['dropped_b2_c_commands']} command(s)): pairs "
            f"{rec['n_pairs_partial_outage']} upper95 {fmt(rec['upper95_partial_outage'])} -> "
            f"{rec['pass_partial_outage']}")
    say('  (total_path alone does not show that Proposed is as fast as B1)')
    return pd.DataFrame(out)


# ----------------------------------------------------------------- HR-4 and descriptives
def _ratio_stats(vals):
    v = np.asarray(vals, float)
    if len(v) == 0:
        return float('nan'), float('nan'), float('nan')
    return float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def hr4(R, say):
    say('\n== HR-4 (descriptive): path/straight per executed command (relay, straight >= 3 m) and '
        'hidden_over_cap (straight <= cap < path_m)')
    U = R[R.usable & R.cond.isin(MAIN_CONDS)]
    out = []
    for scene, x in U.groupby('scene'):
        vals = [v for lst in x.ratios for v in lst]
        md, lo, hi = _ratio_stats(vals)
        out.append({'scene': scene, 'cond': '(all)', 'n_ratios': len(vals), 'median': md, 'p2_5': lo,
                    'p97_5': hi, 'n_matched': int(x.n_matched.fillna(0).sum()),
                    'hidden_over_cap': int(x.hidden_over_cap.fillna(0).sum())})
        for cond in MAIN_CONDS:
            y = x[x.cond == cond]
            v2 = [v for lst in y.ratios for v in lst]
            md2, lo2, hi2 = _ratio_stats(v2)
            out.append({'scene': scene, 'cond': cond, 'n_ratios': len(v2), 'median': md2, 'p2_5': lo2,
                        'p97_5': hi2, 'n_matched': int(y.n_matched.fillna(0).sum()),
                        'hidden_over_cap': int(y.hidden_over_cap.fillna(0).sum())})
    df = pd.DataFrame(out, columns=['scene', 'cond', 'n_ratios', 'median', 'p2_5', 'p97_5', 'n_matched',
                                    'hidden_over_cap'])
    df['hidden_share'] = [h / n if n else float('nan') for h, n in zip(df.hidden_over_cap, df.n_matched)]
    for r in df.itertuples(index=False):
        say(f'  {r.scene:16s} {r.cond:8s} path/straight median {fmt(r.median)} [2.5%, 97.5%] = '
            f'[{fmt(r.p2_5)}, {fmt(r.p97_5)}] over {r.n_ratios} commands | hidden_over_cap '
            f'{r.hidden_over_cap}/{r.n_matched} matched commands = {fmt(r.hidden_share, 3)}')
    return df


def ols(y, X):
    """Least squares coefficients and R^2 (descriptive), None if underdetermined."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    if len(y) <= X.shape[1] or np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    tss = float(((y - y.mean()) ** 2).sum())
    return beta, (1.0 - float((res ** 2).sum()) / tss) if tss > 0 else float('nan')


def descriptives(R, models, primary, say):
    say('\n== Descriptives (first attempt, complete blocks)')
    say('-- runs analysed / usable / not usable by attempt reason')
    for cond in ('B1', 'B1r') + LLM_CONDS:
        for m in ([''] if cond in ('B1', 'B1r') else models):
            x = R[(R.cond == cond) & (R.model == m)]
            if len(x) == 0:
                continue
            bad = x[~x.usable]
            reasons = bad.reason.fillna('no attempt').value_counts().to_dict()
            say(f"  {cond:8s} {m or '(all)':18s} runs {len(x)} usable {int(x.usable.sum())} complete "
                f"{int(x.complete.sum())} | not usable {len(bad)} {reasons if reasons else ''}")
            for r in bad[bad.metrics_error.fillna('') != ''].itertuples(index=False):
                say(f'    metrics error in {r.run_id}: {r.metrics_error}')
    say('-- B1 exposure per cell (True / False / missing)')
    b1 = R[R.cond == 'B1']
    ex = [r.exposure if r.usable else None for r in b1.itertuples(index=False)]
    say(f'  exposed {sum(1 for v in ex if v is True)}, not exposed {sum(1 for v in ex if v is False)}, '
        f'missing {sum(1 for v in ex if v is None)} of {len(ex)} B1 cells')
    say('-- executed range violations by type (H5-1b): (a) LLM pair out of range on the snapshot, '
        '(b) stale, (c) fallback; runs with >= 1 / total commands')
    for m in models:
        for cond in LLM_CONDS:
            u = R[(R.cond == cond) & (R.model == m) & R.usable]
            a, b, c = (u[k].fillna(0) for k in ('exec_viol_llm', 'exec_viol_stale', 'exec_viol_fallback'))
            say(f'  {cond:8s} {m:18s} runs {len(u)} | (a) {int((a > 0).sum())} runs / {int(a.sum())} | (b) '
                f'{int((b > 0).sum())} / {int(b.sum())} | (c) {int((c > 0).sum())} / {int(c.sum())} | (a)+(c) '
                f'{int(((a + c) > 0).sum())} runs')
    say('-- event timing: event before the first LLM answer (first PROPOSAL with status ok, parse_fail or '
        'shape_fail); assignments after the event')
    for m in models:
        for cond in LLM_CONDS:
            u = R[(R.cond == cond) & (R.model == m) & R.usable]
            v = [x for x in u.event_before_first_answer if x is not None]
            k = sum(1 for x in v if x)
            lo, hi = S.wilson(k, len(v))
            say(f'  {cond:8s} {m:18s} event before first answer {k}/{len(v)} Wilson95 [{fmt(lo, 3)}, '
                f'{fmt(hi, 3)}] (no answer arrived or no event: {len(u) - len(v)}) | n_post_event_assignments median '
                f'{fmt(u.n_post_event_assignments.median())}, runs with 0: '
                f'{int((u.n_post_event_assignments.fillna(0) == 0).sum())}')
    u = R[(R.cond == 'B1') & R.usable]
    say(f"  B1 (all)  n_post_event_assignments median {fmt(u.n_post_event_assignments.median())}, runs with 0: "
        f"{int((u.n_post_event_assignments.fillna(0) == 0).sum())}")
    say('-- makespan and decision lag (COMPLETE runs; lag = paper formula, union = merged overlapping '
        'intervals)')
    for cond, m in [('B1', '')] + [(c, m) for m in models for c in LLM_CONDS]:
        u = R[(R.cond == cond) & (R.model == m) & R.usable & R.complete]
        if len(u) == 0:
            continue
        say(f"  {cond:8s} {m or '(all)':18s} n {len(u)} | makespan median {fmt(u.makespan.median())} s | "
            f"decision lag median {fmt(u.lag.median())} s, union {fmt(u.lag_union.median())} s | makespan - "
            f"lag median {fmt((u.makespan - u.lag).median())} s, - union {fmt((u.makespan - u.lag_union).median())} s"
            f" | success {int(R[(R.cond == cond) & (R.model == m)].complete.sum())}/"
            f"{len(R[(R.cond == cond) & (R.model == m)])}")
    say('-- OLS (descriptive): makespan ~ 1 + Proposed + B2 + mean load1 (B1 and this model\'s runs, '
        'COMPLETE); call_latency_mean ~ 1 + B2 + mean load1 (this model\'s LLM runs)')
    for m in models:
        u = R[R.usable & R.complete & ((R.cond == 'B1') | ((R.model == m) & R.cond.isin(LLM_CONDS)))]
        u = u[u.makespan.notna() & u.load1_mean.notna()]
        X = np.c_[np.ones(len(u)), (u.cond == 'Proposed').astype(float), (u.cond == 'B2').astype(float),
                  u.load1_mean.astype(float)]
        f = ols(u.makespan, X)
        txt = 'not estimable' if f is None else (
            f'intercept {fmt(f[0][0])} s, Proposed {fmt(f[0][1])} s, B2 {fmt(f[0][2])} s, per unit load1 '
            f'{fmt(f[0][3])} s, R^2 {fmt(f[1], 3)}')
        v = R[R.usable & (R.model == m) & R.cond.isin(LLM_CONDS)]
        v = v[v.call_latency_mean.notna() & v.load1_mean.notna()]
        g = ols(v.call_latency_mean, np.c_[np.ones(len(v)), (v.cond == 'B2').astype(float),
                                           v.load1_mean.astype(float)])
        txt2 = 'not estimable' if g is None else (
            f'intercept {fmt(g[0][0])} s, B2 {fmt(g[0][1])} s, per unit load1 {fmt(g[0][2])} s, R^2 {fmt(g[1], 3)}')
        say(f'  {m:18s} makespan (n {len(u)}): {txt} | call latency (n {len(v)}): {txt2}')
    say('-- LLM calls, cost and providers (usable LLM runs)')
    for m in models:
        u = R[R.usable & (R.model == m) & R.cond.isin(LLM_CONDS)]
        prov = {}
        for s in u.served_providers:
            for k2, n2 in jmap(s).items():
                prov[k2] = prov.get(k2, 0) + n2
        say(f"  {m:18s} runs {len(u)} | calls {int(u.n_llm_calls.fillna(0).sum())} ok "
            f"{int(u.n_calls_ok.fillna(0).sum())} timeouts {int(u.n_timeouts.fillna(0).sum())} | tokens "
            f"{int(u.tokens_total.fillna(0).sum())} | cost USD {fmt(u.cost_total.fillna(0).sum())} | call latency "
            f"median of run means {fmt(u.call_latency_mean.median())} s | served providers {prov} (primary "
            f"{primary.get(m)})")
    say('-- relay join')
    u = R[R.usable]
    say(f'  ASSIGN rows {int(u.n_assign.fillna(0).sum())}, matched {int(u.n_matched.fillna(0).sum())}, unmatched '
        f'{int(u.n_unmatched.fillna(0).sum())} (in {int((u.n_unmatched.fillna(0) > 0).sum())} runs), superseded '
        f'in the same proposal {int(u.n_superseded.fillna(0).sum())}, largest '
        f'|t_ros - wall_clock| of a match {fmt(u.max_relay_lag_s.max())} s')


def cells_table(R, models):
    out = []
    groups = [('B1', '')] + [(c, m) for m in models for c in LLM_CONDS]
    for (scene, n), x in R[R.cond.isin(MAIN_CONDS)].groupby(['scene', 'n']):
        for cond, m in groups:
            y = x[(x.cond == cond) & (x.model == m)]
            u = y[y.usable]
            k, nn = int(u.viol.sum()), int(len(u))
            lo, hi = S.wilson(k, nn)
            pst = [tri(v) for v in u.path_viol]
            kp, n_pk = sum(v is True for v in pst), sum(v is not None for v in pst)
            plo, phi = S.wilson(kp, n_pk)
            out.append({'scene': scene, 'n_targets': n, 'model': m, 'cond': cond, 'n_runs': int(len(y)),
                        'n_usable': nn, 'n_complete': int(u.complete.sum()), 'k_range_viol': k,
                        'rate_range_viol': k / nn if nn else float('nan'), 'wilson_lo': lo, 'wilson_hi': hi,
                        'k_path_viol': kp, 'n_path_known': n_pk, 'path_wilson_lo': plo, 'path_wilson_hi': phi,
                        'median_total_path': float(u.total_path.median()) if nn else float('nan'),
                        'median_makespan': float(u[u.complete].makespan.median()) if nn else float('nan')})
    return pd.DataFrame(out)


def hr2_tables(R):
    b2 = R[(R.cond == 'B2') & R.usable]
    runs = pd.DataFrame({'cluster': b2.cluster, 'scene': b2.scene, 'seed': b2.seed, 'model': b2.model,
                         'n_targets': b2.n, 'b2_violation': b2.viol.astype(int),
                         'min_cap': b2.min_cap})    # lowest cap of the plan's event (cap sensitivity, hr2.R)
    props = []
    for r in R[R.cond.isin(LLM_CONDS) & R.usable].itertuples(index=False):
        for p in r.proposals:
            if p['opportunity'] and p['call_status'] == 'ok':      # ok calls only, as Stage 5
                props.append({'cluster': r.cluster, 'scene': r.scene, 'seed': r.seed, 'model': r.model,
                              'cond': r.cond, 'n_targets': r.n, 'run_id': r.run_id,
                              'has_range_problem': int(p['has_range_problem']),
                              'call_status': p['call_status']})
    cols = ['cluster', 'scene', 'seed', 'model', 'cond', 'n_targets', 'run_id', 'has_range_problem',
            'call_status']
    return runs, pd.DataFrame(props, columns=cols)


# ----------------------------------------------------------------- mTSP reference
MTSP_COLS = ['run_id', 'scene', 'seed', 'n', 'cond', 'model', 'total_path', 'mtsp_total_m', 'ratio',
             'excess_m', 'mtsp_status', 'n_unreachable_pairs']


def mtsp_compare(R, mtsp, models, say):
    """Descriptive (design doc sections 2 and 5): total_path of B1 and Proposed runs against the
    mTSP reference of the same plan (scene, seed, n) from mtsp_reference.py (no event; best
    solution found within its time limit). Runs used: usable, COMPLETE, total_path > 0 (as HR-3).
    Per run: ratio = total_path / mtsp_total_m and excess_m = total_path - mtsp_total_m.
    Returns (per-run frame, summary per scene x cond x model)."""
    ref = {}
    for r in mtsp.itertuples(index=False):
        ref[(str(r.scene), int(r.seed), int(r.n))] = r
    say('\n== mTSP reference (descriptive): total_path of B1 and Proposed vs the mTSP total of the same '
        'plan (relay A* distances, no range-limit event; best solution found within the time limit); '
        'runs usable and COMPLETE; ratio = total_path / mTSP')
    rows, summ = [], []
    E = R[R.cond.isin(('B1', 'Proposed'))]
    E = E[[flag(u) and flag(c) and num(t) > 0 for u, c, t in zip(E.usable, E.complete, E.total_path)]]
    no_ref = {}
    for r in E.itertuples(index=False):
        m = ref.get((str(r.scene), int(r.seed), int(r.n)))
        mt = num(m.mtsp_total_m) if m is not None else float('nan')
        k = (r.scene, r.cond, r.model if r.cond == 'Proposed' else '')
        if not mt > 0:
            no_ref[k] = no_ref.get(k, 0) + 1
            continue
        rows.append({'run_id': r.run_id, 'scene': r.scene, 'seed': int(r.seed), 'n': int(r.n), 'cond': r.cond,
                     'model': k[2], 'total_path': float(r.total_path), 'mtsp_total_m': mt,
                     'ratio': float(r.total_path) / mt, 'excess_m': float(r.total_path) - mt,
                     'mtsp_status': m.status, 'n_unreachable_pairs': int(num(m.n_unreachable_pairs, 0))})
    per_run = pd.DataFrame(rows, columns=MTSP_COLS)
    groups = [('B1', '')] + [('Proposed', m) for m in models]
    for scene in sorted(set(R.scene)):
        for cond, m in groups:
            x = per_run[(per_run.scene == scene) & (per_run.cond == cond) & (per_run.model == m)]
            md, lo, hi = _ratio_stats(list(x.ratio))
            rec = {'scene': scene, 'cond': cond, 'model': m, 'n_runs': int(len(x)),
                   'n_no_reference': no_ref.get((scene, cond, m), 0), 'ratio_median': md, 'ratio_p2_5': lo,
                   'ratio_p97_5': hi, 'excess_median_m': float(x.excess_m.median()) if len(x) else float('nan'),
                   'n_with_unreachable_pairs': int((x.n_unreachable_pairs > 0).sum())}
            summ.append(rec)
            say(f"  {scene:16s} {cond:8s} {m or '(all)':18s} runs {rec['n_runs']} (no reference {rec['n_no_reference']}) | "
                f"total_path / mTSP median {fmt(md)} [2.5%, 97.5%] = [{fmt(lo)}, {fmt(hi)}] | median excess "
                f"{fmt(rec['excess_median_m'], 5)} m | reference with unreachable pairs {rec['n_with_unreachable_pairs']}")
    return per_run, pd.DataFrame(summ)


RUN_COLS = ['mode', 'run_id', 'block', 'scene', 'seed', 'cluster', 'n', 'cond', 'model', 'attempt',
            'reason', 'usable', 'complete', 'terminal', 'executed_range_violations', 'exec_viol_llm',
            'exec_viol_stale', 'exec_viol_fallback', 'executed_path_violations', 'hidden_over_cap',
            'max_path_excess', 'n_assign', 'n_matched', 'n_unmatched', 'n_superseded', 'exposure', 'total_path', 'makespan',
            'lag', 'lag_union', 'n_post_event_assignments', 'event_before_first_answer', 'n_llm_calls',
            'n_calls_ok', 'n_proposals', 'n_timeouts', 'n_range_problem_proposals', 'served_providers',
            'call_latency_mean', 'tokens_total', 'cost_total', 'load1_mean', 'rundir', 'metrics_error',
            'n_llm_errors', 'in_stop_streak']


# ----------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', required=True, help="the driver's --out folder (attempts.csv, runs/)")
    ap.add_argument('--out', required=True)
    ap.add_argument('--run-order', default=None, help='frozen run_order.csv (default <runs>/run_order.csv)')
    ap.add_argument('--config', default=os.path.join(REPO_STAGE5, 'config', 'stage5.yaml'))
    ap.add_argument('--stage5-pkg', default=None, help='folder that holds the llm_orchestrator package')
    ap.add_argument('--mtsp', default=None, help='mtsp_reference.csv from mtsp_reference.py (mTSP comparison)')
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    base = os.path.expanduser(a.runs)
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    say = Report()
    ro_path = os.path.expanduser(a.run_order) if a.run_order else os.path.join(base, 'run_order.csv')
    att_path = os.path.join(base, 'attempts.csv')
    def shown(p):                    # written paths: relative to the runs folder or the repository, or ~
        return F.public_path(p, base, F.REPO_ROOT)

    for p in (ro_path, att_path, os.path.expanduser(a.config)):
        if not os.path.isfile(p):
            say(f'ERROR: {shown(p)} not found')
            say.write(os.path.join(out, 'results_stage6.txt'))
            return 2
    with open(os.path.expanduser(a.config)) as f:
        cfg = yaml.safe_load(f)
    primary = {k: v.get('primary_display') for k, v in (cfg.get('llm_profiles') or {}).items()}
    compute_run, note = load_compute_run(a.stage5_pkg)
    rows = C.read_run_order(ro_path)
    hist = attempts_by_run(att_path)
    known = {C.run_id_for(r) for r in rows}
    stray = sorted(set(hist) - known)
    done, missing = complete_blocks(rows, hist)
    all_blocks = sorted({r['block'] for r in rows})
    models = []
    for r in rows:
        if r['model'] and r['model'] not in models:
            models.append(r['model'])
    sufficient = len(done) >= MIN_BLOCKS

    say('Stage 6 analysis (design doc 2026-11-28-realmap-experiment-design.md, sections 2-6)')
    say(f'runs folder: {F.public_path(base)}')
    say(f'run order: {shown(ro_path)} ({len(rows)} rows); attempts.csv rows {sum(len(v) for v in hist.values())}; '
        f'metrics: {note}')
    say(f'complete blocks: {len(done)} of {len(all_blocks)} {done}')
    if missing:
        say('incomplete blocks (runs without a final attempt): '
            + ', '.join(f'block {b}: {k}' for b, k in sorted(missing.items())))
    if stray:
        say(f'attempts.csv run_ids not in the run order (ignored): {len(stray)}')
    say(f'models ({len(models)}): {", ".join(models)}')
    if not sufficient:
        say(f'INSUFFICIENT COMPLETE BLOCKS ({len(done)}/{MIN_BLOCKS}): no confirmatory output (HR-1) and no '
            f'tests (HR-3); descriptive output only (design doc 3.8)')

    sel = [r for r in rows if r['block'] in set(done)]
    b1r_rows = [r for r in sel if r['cond'] == 'B1r']
    say(f'B1r runs: {len(b1r_rows)} in the run order, '
        f'{sum(1 for r in b1r_rows if hist.get(C.run_id_for(r)))} with an attempt, '
        f'{sum(1 for r in b1r_rows if pick(hist.get(C.run_id_for(r), []), "final"))} with a final attempt '
        f'(complete blocks only; B1r does not affect block completeness)')
    cache = {}
    stops = stop_members(base)
    say(f'stops.csv: {len(stops)} attempt(s) recorded as data in a no-reply streak that stopped the campaign '
        f'(used only by the partial-outage sensitivity)')
    R1 = load_records(base, sel, hist, 'first', compute_run, cfg, cache, stops)
    RF = load_records(base, sel, hist, 'final', compute_run, cfg, cache, stops)
    say(f'analysed runs: {len(R1)} (first attempt usable {int(R1.usable.sum()) if len(R1) else 0}, '
        f'final attempt usable {int(RF.usable.sum()) if len(RF) else 0})')

    if len(R1):
        if sufficient:
            hr1(R1, RF, models, primary, say).to_csv(os.path.join(out, 'hr1.csv'), index=False)
        hr1b(R1, models, say, sufficient).to_csv(os.path.join(out, 'hr1b.csv'), index=False)
        if sufficient:
            hr3(R1, models, say).to_csv(os.path.join(out, 'hr3.csv'), index=False)
        hr4(R1, say).to_csv(os.path.join(out, 'hr4.csv'), index=False)
        descriptives(R1, models, primary, say)
        cells_table(R1, models).to_csv(os.path.join(out, 'cells.csv'), index=False)
        runs2, props = hr2_tables(R1)
        runs2.to_csv(os.path.join(out, 'hr2_runs.csv'), index=False)
        props.to_csv(os.path.join(out, 'hr2_proposals.csv'), index=False)
        say(f'\nHR-2 tables for hr2.R (complete blocks: {len(done)}; confirmatory threshold {MIN_BLOCKS}): '
            f'hr2_runs.csv {len(runs2)} usable B2 first attempts; hr2_proposals.csv {len(props)} PROPOSAL '
            f'rows with call status ok in an opportunity snapshot (Proposed and B2)')
        if a.mtsp:
            mp = os.path.expanduser(a.mtsp)
            if not os.path.isfile(mp):
                say(f'ERROR: {shown(mp)} not found')
                say.write(os.path.join(out, 'results_stage6.txt'))
                return 2
            per_run, summ = mtsp_compare(R1, pd.read_csv(mp), models, say)
            per_run.to_csv(os.path.join(out, 'mtsp_compare.csv'), index=False)
            summ.to_csv(os.path.join(out, 'mtsp_compare_summary.csv'), index=False)
        else:
            say('\nmTSP reference: skipped (no --mtsp given)')
        both = pd.concat([R1.assign(mode='first'), RF.assign(mode='final')], ignore_index=True)
        both.reindex(columns=RUN_COLS).to_csv(os.path.join(out, 'runs.csv'), index=False)
    else:
        say('no complete block: nothing to analyse')
    say.write(os.path.join(out, 'results_stage6.txt'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
