"""End-to-end tests of stage6_analysis on synthetic campaigns and on the pilot runs."""
import csv
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixtures_stage6 as FX  # noqa: E402
import stage6_analysis as A  # noqa: E402
import stats_lib as S  # noqa: E402

PILOT = os.path.abspath(os.path.join(HERE, '..', 'pilot_runs_28nov'))
MODELS = list(FX.RO.DEFAULT_MODELS)

# special runs in the effect campaign (block 1: seeds 301 and 311)
FIRST_FAILS = ('B2', 301, 10, 'gpt-4.1-mini')        # first attempt planner_died, final ok + violation
BACKUP_PROV = ('Proposed', 311, 15, 'deepseek-chat')  # one call served by a backup provider
DEAD = ('B2', 302, 5, 'llama-3.3-70b')                # all calls timed out (n_calls_ok 0)
B1_FAILS = ('B1', 303, 15, '')                        # first attempt no_events: exposure missing
ABORTED = ('Proposed', 312, 10, 'claude-sonnet-4.6')  # first attempt ABORT (usable, not COMPLETE)
# partial-outage sensitivity (design v5 3.7): an llm_error in an arm, or an attempt of a no-reply
# streak that stopped the campaign (stops.csv, recorded = 1)
PARTIAL_P = ('Proposed', 305, 5, 'gpt-oss-120b')      # one llm_error (HR-1 and HR-3 drop)
PARTIAL_P_B2 = ('B2', 305, 5, 'gpt-oss-120b')         # same cell as PARTIAL_P: type (c) violation (review M-5)
PARTIAL_B = ('B2', 306, 10, 'mistral-small-3.2')      # one llm_error, type (c) violation (HR-1 drops)
STREAK_P = ('Proposed', 315, 15, 'deepseek-v4-pro')   # in a 3-streak set (HR-1 and HR-3 drop)
STREAK_B = ('B2', 316, 5, 'deepseek-v4-pro')          # in a per-model 6-streak set (HR-1 drops)
CUT_MEMBER = ('B2', 317, 5, 'llama-3.3-70b')          # stops.csv row of the cut attempt (recorded 0): kept
OTHER_ATTEMPT = ('Proposed', 318, 10, 'gpt-4.1-mini')  # stops.csv attempt 2, first attempt analysed: kept


def key(row):
    return (row['cond'], row['seed'], row['n'], row['model'])


def behaviour(row):
    kw = {}
    if row['cond'] in ('B1', 'B1r'):
        kw['exposed'] = row['n'] != 5                 # T5 cells not exposed
    if key(row) == BACKUP_PROV:
        kw['provider'] = 'Amazon Bedrock'
    if key(row) == DEAD:
        kw['calls_ok'] = False
    if key(row) in (PARTIAL_P, PARTIAL_B):
        kw['llm_errors'] = 1
    if key(row) in (PARTIAL_B, PARTIAL_P_B2):
        kw.update(violated=True, viol_type='c')
    return kw


def run_id_of(k):
    cond, seed, n, model = k
    return FX.C.run_id_for({'cond': cond, 'scene': 'factory_hitech' if seed <= 310 else 'farm_nonmuang',
                            'seed': seed, 'n': n, 'model': model})


def attempts(row):
    if key(row) == FIRST_FAILS:
        return [('planner_died', False, {'violated': False}), ('ok', True, {'violated': True})]
    if key(row) == B1_FAILS:
        return [('no_events', False, {}), ('ok', True, {})]
    if key(row) == ABORTED:
        return [('abort', False, {'aborted': True}), ('ok', True, {})]
    return None


def run_cli(base, out, *extra):
    rc = A.main(['--runs', str(base), '--out', str(out), *extra])
    with open(os.path.join(out, 'results_stage6.txt')) as f:
        return rc, f.read()


@pytest.fixture(scope='module')
def effect(tmp_path_factory):
    base = tmp_path_factory.mktemp('effect')
    rows = FX.synth_campaign(str(base), p_b2=0.5, p_prop=0.0, seed=1, behaviour=behaviour,
                             attempts_override=attempts)
    FX.write_stops(str(base), [(run_id_of(STREAK_P), 1, True, 'no_reply_streak3'),
                               (run_id_of(STREAK_B), 1, True, 'model_no_reply6'),
                               (run_id_of(CUT_MEMBER), 1, False, 'no_reply_streak3'),
                               (run_id_of(OTHER_ATTEMPT), 2, True, 'no_reply_streak3')])
    out = base / 'out'
    rc, txt = run_cli(base, out)
    return {'base': base, 'out': out, 'rc': rc, 'txt': txt, 'rows': rows,
            'hr1': pd.read_csv(out / 'hr1.csv')}


# ----------------------------------------------------------------- independent recomputation
def chosen_attempt_dirs(base, mode):
    att = {}
    with open(os.path.join(base, 'attempts.csv'), newline='') as f:
        for r in csv.DictReader(f):
            att.setdefault(r['run_id'], []).append(r)
    out = {}
    for rid, recs in att.items():
        a = recs[0] if mode == 'first' else [r for r in recs if r['final'] == '1'][-1]
        out[rid] = a
    return out


def violated_from_log(path):
    with open(path, newline='') as f:
        return any(r['event_type'] == 'ASSIGN' and json.loads(r['extra'] or '{}').get('range_violation') is True
                   for r in csv.DictReader(f))


def independent_d(base, rows, model, mode='first'):
    att = chosen_attempt_dirs(base, mode)
    d = {}
    for cond_sign in (('B2', 1), ('Proposed', -1)):
        for r in rows:
            if r['cond'] != cond_sign[0] or r['model'] != model:
                continue
            a = att[FX.C.run_id_for(r)]
            if a['reason'] not in ('ok', 'abort', 'all_calls_failed'):
                continue
            d.setdefault((r['scene'], r['seed'], r['n']), {})[cond_sign[0]] = violated_from_log(
                os.path.join(base, a['rundir'], 'events.csv'))
    dc = {}
    for (scene, seed, n), v in d.items():
        if len(v) == 2:
            dc[(scene, seed)] = dc.get((scene, seed), 0) + int(v['B2']) - int(v['Proposed'])
    return np.array(list(dc.values())), sum(1 for v in d.values() if len(v) == 2)


def total_path_from_log(path):
    with open(path, newline='') as f:
        last = [r for r in csv.DictReader(f) if r['event_type'] in ('COMPLETE', 'ABORT')][-1]
    # metrics.compute_run reports total_path rounded to 4 decimals (_r)
    return last['event_type'], round(sum(json.loads(last['per_drone_cum_distance']).values()), 4)


def independent_hr3(base, rows, model):
    att = chosen_attempt_dirs(base, 'first')
    tp = {}
    for r in rows:
        if r['cond'] not in ('B1', 'Proposed') or (r['cond'] == 'Proposed' and r['model'] != model):
            continue
        a = att[FX.C.run_id_for(r)]
        if a['reason'] not in ('ok', 'abort', 'all_calls_failed'):
            continue
        term, v = total_path_from_log(os.path.join(base, a['rundir'], 'events.csv'))
        if term == 'COMPLETE':
            tp[(r['cond'], r['scene'], r['seed'], r['n'])] = v
    r_by_cluster, worst = {}, []
    for (cond, scene, seed, n), v in tp.items():
        if cond != 'B1':
            continue
        if ('Proposed', scene, seed, n) in tp:
            r_by_cluster.setdefault((scene, seed), []).append((tp[('Proposed', scene, seed, n)] - v) / v)
        else:
            worst.append((scene, seed))
    keys = sorted(r_by_cluster)
    cl = [np.array(r_by_cluster[k]) for k in keys]
    idx = np.random.default_rng(0).integers(0, len(cl), (10000, len(cl)))
    meds = np.array([np.median(np.concatenate([cl[i] for i in row])) for row in idx])
    return sum(len(c) for c in cl), float(np.percentile(meds, 95)), len(worst)


# ----------------------------------------------------------------- effect campaign
def test_effect_hr1_significant_for_all_models(effect):
    assert effect['rc'] == 0
    assert 'INSUFFICIENT' not in effect['txt']
    assert 'complete blocks: 10 of 10' in effect['txt']
    prim = effect['hr1'][effect['hr1'].analysis == 'primary'].set_index('model')
    assert sorted(prim.index) == sorted(MODELS)
    assert (prim.p_holm < 0.05).all()
    assert (prim.sum_d > 0).all()
    assert prim['pass'].all()
    assert (prim.k_prop == 0).all()


def test_effect_hr1_matches_independent_recomputation(effect):
    prim = effect['hr1'][effect['hr1'].analysis == 'primary'].set_index('model')
    fin = effect['hr1'][effect['hr1'].analysis == 'final_attempt'].set_index('model')
    for m in MODELS:
        d, npairs = independent_d(effect['base'], effect['rows'], m, 'first')
        assert prim.loc[m, 'sum_d'] == d.sum()
        assert prim.loc[m, 'n_pairs'] == npairs
        assert prim.loc[m, 'p_signflip'] == pytest.approx(S.signflip_exact(d))
        d2, np2 = independent_d(effect['base'], effect['rows'], m, 'final')
        assert fin.loc[m, 'sum_d'] == d2.sum() and fin.loc[m, 'n_pairs'] == np2
    holm = S.holm([prim.loc[m, 'p_signflip'] for m in MODELS])
    assert list(prim.loc[MODELS, 'p_holm']) == pytest.approx(holm)


def test_first_attempt_failure_drops_pair_and_final_keeps_it(effect):
    h = effect['hr1'].set_index(['analysis', 'model'])
    m = FIRST_FAILS[3]
    assert h.loc[('primary', m), 'n_pairs'] == 59
    assert h.loc[('final_attempt', m), 'n_pairs'] == 60
    # failed-B2 bounds: the unusable first B2 attempt counted violated / not violated
    assert h.loc[('b2_failed_as_violation', m), 'n_pairs'] == 60
    assert h.loc[('b2_failed_as_clean', m), 'n_pairs'] == 60
    assert h.loc[('b2_failed_as_violation', m), 'sum_d'] == h.loc[('primary', m), 'sum_d'] + 1
    assert h.loc[('b2_failed_as_clean', m), 'sum_d'] == h.loc[('primary', m), 'sum_d']


def test_sensitivities_drop_what_they_should(effect):
    h = effect['hr1'].set_index(['analysis', 'model'])
    for m in MODELS:
        full = 59 if m == FIRST_FAILS[3] else 60
        assert h.loc[('primary', m), 'n_pairs'] == full
        # exposed-only: T5 cells are not exposed, and the (factory 303, T15) B1 first attempt
        # failed, so that cell's exposure is missing and the cell drops
        exp = 40 - 1 - (1 if m == FIRST_FAILS[3] else 0)
        assert h.loc[('exposed_only', m), 'n_pairs'] == exp
        assert h.loc[('type_a_only', m), 'n_pairs'] == full
        prov = full - (1 if m == BACKUP_PROV[3] else 0)
        assert h.loc[('primary_provider_only', m), 'n_pairs'] == prov
        zero = full - (3 if m == DEAD[3] else 0)          # the whole factory_302 cluster
        assert h.loc[('drop_zero_success_clusters', m), 'n_pairs'] == zero
    assert 'pass HR-1 but fail the type (a)-only test: none' in effect['txt']


def test_hr3_matches_independent_recomputation(effect):
    hr3 = pd.read_csv(effect['out'] / 'hr3.csv').set_index('model')
    for m in ('claude-sonnet-4.6', 'gpt-oss-120b'):
        n, up, n_worst = independent_hr3(effect['base'], effect['rows'], m)
        assert hr3.loc[m, 'n_pairs'] == n
        assert hr3.loc[m, 'upper95'] == pytest.approx(up, rel=1e-12)
        assert hr3.loc[m, 'n_worst_filled'] == n_worst
    assert hr3.loc['claude-sonnet-4.6', 'n_pairs'] == 58        # B1 (303, T15) failed, (312, T10) aborted
    assert hr3.loc['claude-sonnet-4.6', 'n_worst_filled'] == 1
    assert hr3.loc['gpt-oss-120b', 'n_worst_filled'] == 0


def test_effect_outputs_written(effect):
    out = effect['out']
    for name in ('hr1.csv', 'hr1b.csv', 'hr3.csv', 'hr4.csv', 'cells.csv', 'hr2_runs.csv',
                 'hr2_proposals.csv', 'runs.csv'):
        assert (out / name).exists(), name
    hr2 = pd.read_csv(out / 'hr2_runs.csv')
    assert list(hr2.columns) == ['cluster', 'scene', 'seed', 'model', 'n_targets', 'b2_violation', 'min_cap']
    assert len(hr2) == 20 * 3 * 7 - 1                    # one B2 first attempt unusable
    assert set(hr2.b2_violation) <= {0, 1}
    props = pd.read_csv(out / 'hr2_proposals.csv')
    assert set(props.cond) == {'Proposed', 'B2'}
    assert list(props.columns[:8]) == ['cluster', 'scene', 'seed', 'model', 'cond', 'n_targets',
                                      'run_id', 'has_range_problem']
    hr3 = pd.read_csv(out / 'hr3.csv').set_index('model')
    assert (hr3.upper95 < 0.05).all() and hr3['pass'].all()
    # 18 B1r cells; the (factory 303, T15) B1 first attempt failed, so 17 margin pairs
    assert (hr3.n_b1r_pairs == 17).all()
    hr1b = pd.read_csv(out / 'hr1b.csv')
    assert (hr1b[hr1b.cond != 'B2'].k_runs == 0).all()
    # every synthetic straight-line violation is also a path violation (220 m > 150 m)
    b2 = hr1b[hr1b.cond == 'B2'].set_index('model')
    assert (b2.k_runs == hr2.groupby('model').b2_violation.sum().reindex(b2.index)).all()
    assert 'HR-1b rule (section 6): no Proposed run has executed_path_violations > 0' in effect['txt']
    cells = pd.read_csv(out / 'cells.csv')
    assert len(cells) == 2 * 3 * (1 + 7 * 2)


def test_null_signflip_holm_size():
    """B2 and Proposed both violate with p = 0.2, 20 clusters x 3 levels, 7 models."""
    rng = np.random.default_rng(12345)
    clusters = np.repeat(np.arange(20), 3)
    raw_ok = fam_ok = 0
    sims = 200
    for _ in range(sims):
        ps = []
        for _m in MODELS:
            pairs = pd.DataFrame({'cluster': clusters, 'b2': rng.random(60) < 0.2,
                                  'prop': rng.random(60) < 0.2})
            _sum_d, _g, p = A.hr1_signflip(pairs)
            ps.append(p)
            raw_ok += p > 0.05
        fam_ok += min(S.holm(ps)) > 0.05
    assert raw_ok >= 0.9 * sims * len(MODELS)
    assert fam_ok >= 0.9 * sims


# ----------------------------------------------------------------- complete blocks rule
def test_incomplete_block_is_excluded_and_insufficient(tmp_path):
    cut = ('B2', 307, 5, 'deepseek-chat')

    def att(row):
        if key(row) == cut:
            return [('planner_died', False, {})]          # retry pending: block 7 incomplete
        return None
    FX.synth_campaign(str(tmp_path), blocks=range(1, 8), attempts_override=att)
    rc, txt = run_cli(tmp_path, tmp_path / 'out')
    assert rc == 0
    assert 'INSUFFICIENT COMPLETE BLOCKS (6/7)' in txt
    assert 'complete blocks: 6 of 7 [1, 2, 3, 4, 5, 6]' in txt
    assert not (tmp_path / 'out' / 'hr1.csv').exists()
    assert not (tmp_path / 'out' / 'hr3.csv').exists()
    runs = pd.read_csv(tmp_path / 'out' / 'runs.csv')
    assert set(runs.block) == {1, 2, 3, 4, 5, 6}
    assert (tmp_path / 'out' / 'cells.csv').exists()


# ----------------------------------------------------------------- pilot runs
def pilot_to_stage6(dst):
    """Stage 6 layout for the 10 pilot runs: run_order.csv (block = pilot seed), attempts.csv
    (one final 'ok' attempt each) and runs/<run_id>/attempt_1/ with the files the analysis reads."""
    summ = pd.read_csv(os.path.join(PILOT, 'summary.csv'))
    rows = []
    for i, s in enumerate(summ.itertuples(index=False), start=1):
        model = s.llm_model if isinstance(s.llm_model, str) else ''
        rows.append({'block': int(s.seed), 'order': i, 'scene': s.scene, 'seed': int(s.seed),
                     'n': int(s.n_targets), 'cond': s.condition, 'model': model,
                     'src': s.run_id})
    with open(os.path.join(dst, 'run_order.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FX.RO.FIELDS, lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        rid = FX.C.run_id_for(r)
        rd = FX.C.attempt_dir(str(dst), rid, 1)
        os.makedirs(rd)
        for name in ('plan.json', 'events.csv', 'relay.csv', 'mem.csv'):
            src = os.path.join(PILOT, r['src'], name)
            if os.path.exists(src):
                shutil.copy(src, rd)
        FX.C.append_attempt(os.path.join(dst, 'attempts.csv'), {
            'run_id': rid, 'block': r['block'], 'attempt': 1, 'reason': 'ok', 'retry': 0, 'final': 1,
            'cost': 0.0, 'wall_s': 0.0, 'terminal': 'COMPLETE', 'rundir': os.path.relpath(rd, dst),
            'started_at': ''})
    return rows


@pytest.mark.skipif(not os.path.isdir(PILOT), reason='pilot runs not in this checkout')
def test_pilot_runs_end_to_end(tmp_path):
    rows = pilot_to_stage6(str(tmp_path))
    assert len(rows) == 10
    rc, txt = run_cli(tmp_path, tmp_path / 'out')
    assert rc == 0
    assert 'INSUFFICIENT COMPLETE BLOCKS (2/7)' in txt
    runs = pd.read_csv(tmp_path / 'out' / 'runs.csv')
    runs = runs[runs['mode'] == 'first']
    assert len(runs) == 10 and runs.usable.all()
    assert (runs.n_unmatched == 0).all()                 # every pilot ASSIGN has its relay row
    assert (tmp_path / 'out' / 'hr4.csv').exists()


# ----------------------------------------------------------------- pairing robustness
def _rec(cluster, n, cond, model, usable=True, viol=False, exposure=None, **kw):
    return {'cluster': cluster, 'scene': cluster.split('_')[0], 'seed': 1, 'n': n, 'cond': cond,
            'model': model, 'usable': usable, 'viol': viol, 'viol_a': viol, 'exposure': exposure,
            'served_providers': '', 'n_calls_ok': 1.0, 'n_llm_calls': 1.0, 'n_proposals': 1.0, **kw}


def test_missing_arm_is_not_usable():
    R = pd.DataFrame([_rec('f_1', 5, 'B1', '', exposure=True),
                      _rec('f_1', 5, 'Proposed', 'm'),                  # no B2 row for this cell
                      _rec('f_1', 10, 'B1', '', exposure=True),
                      _rec('f_1', 10, 'Proposed', 'm'), _rec('f_1', 10, 'B2', 'm', viol=True)])
    cells = A.model_cells(R, 'm', {'m': None})
    pairs = A.variant_pairs(cells, 'primary')
    assert len(pairs) == 1 and bool(pairs.b2.iloc[0])
    bound = A.variant_pairs(cells, 'b2_failed_as_violation')
    assert len(bound) == 2 and bound.b2.tolist() == [True, True]


def test_exposure_numpy_bool_and_missing():
    R = pd.DataFrame([_rec('f_1', 5, 'B1', ''), _rec('f_1', 10, 'B1', ''), _rec('f_1', 15, 'B1', '', usable=False)]
                     + [_rec('f_1', n, c, 'm') for n in (5, 10, 15) for c in ('Proposed', 'B2')])
    R['exposure'] = pd.Series([np.bool_(True), np.bool_(False), None] + [None] * 6, dtype=object)
    pairs = A.variant_pairs(A.model_cells(R, 'm', {'m': None}), 'exposed_only')
    assert len(pairs) == 1                                  # T5 exposed; T10 not; T15 B1 failed
    assert A.variant_pairs(A.model_cells(R, 'm', {'m': None}), 'primary_provider_only') is None


# ----------------------------------------------------------------- controller rulings (fix round 1)
def test_b1r_rows_do_not_affect_block_completeness():
    rows = [{'block': 1, 'order': 1, 'scene': 's', 'seed': 301, 'n': 5, 'cond': 'B1', 'model': ''},
            {'block': 1, 'order': 2, 'scene': 's', 'seed': 301, 'n': 5, 'cond': 'B1r', 'model': ''},
            {'block': 2, 'order': 1, 'scene': 's', 'seed': 302, 'n': 5, 'cond': 'B1', 'model': ''},
            {'block': 2, 'order': 2, 'scene': 's', 'seed': 302, 'n': 5, 'cond': 'B1r', 'model': ''}]
    fin = lambda: [{'attempt': 1, 'final': True}]  # noqa: E731
    hist = {'B1_RM6_s_T5_s301': fin(), 'B1_RM6_s_T5_s302': fin(),
            'B1r_RM6_s_T5_s302': [{'attempt': 1, 'final': False}]}
    done, missing = A.complete_blocks(rows, hist)
    assert done == [1, 2] and missing == {}


def test_b1r_cut_blocks_still_complete_and_pairs_counted(tmp_path):
    FX.synth_campaign(str(tmp_path), blocks=range(1, 8))
    att = pd.read_csv(tmp_path / 'attempts.csv', dtype=str, keep_default_na=False)
    b1r = att.run_id.str.startswith('B1r_')
    # block 1 B1r never run; block 2 B1r stopped after a non-final failed attempt
    att = att[~(b1r & (att.block == '1'))]
    cut = att.run_id.str.startswith('B1r_') & (att.block == '2')
    att.loc[cut, ['reason', 'retry', 'final']] = ['planner_died', '1', '0']
    att.to_csv(tmp_path / 'attempts.csv', index=False, lineterminator='\n')
    rc, txt = run_cli(tmp_path, tmp_path / 'out')
    assert rc == 0
    assert 'complete blocks: 7 of 7' in txt and 'INSUFFICIENT' not in txt
    hr3 = pd.read_csv(tmp_path / 'out' / 'hr3.csv')
    # block 3 B1r complete (6 pairs); block 2 B1r first attempt planner_died (unusable)
    assert (hr3.n_b1r_pairs == 6).all()
    assert 'B1r runs: 18 in the run order, 12 with an attempt' in txt


def test_hr2_proposals_ok_calls_only(effect):
    props = pd.read_csv(effect['out'] / 'hr2_proposals.csv')
    assert set(props.call_status) == {'ok'}
    dead = FX.C.run_id_for({'cond': DEAD[0], 'scene': 'factory_hitech', 'seed': DEAD[1], 'n': DEAD[2],
                            'model': DEAD[3]})
    assert dead not in set(props.run_id)
    assert 'HR-2 tables for hr2.R (complete blocks: 10; confirmatory threshold 7)' in effect['txt']


# ----------------------------------------------------------------- final review Important #3
def test_holm_family_stays_seven_when_a_model_has_no_usable_pairs():
    # m1..m6: B2 violated, Proposed clean in 10 clusters -> sign-flip p = 2/2^10 each.
    # m7: every Proposed run unusable -> no usable pair (p NaN) and no primary provider known
    # (primary_provider_only cannot be formed). The family must stay 7 in both analyses.
    models = [f'm{i}' for i in range(1, 8)]
    recs = []
    for c in range(10):
        cl = f'f_{c}'
        recs.append(_rec(cl, 5, 'B1', '', exposure=True))
        for m in models:
            recs.append(_rec(cl, 5, 'Proposed', m, usable=(m != 'm7'), served_providers='{"P": 1}'))
            recs.append(_rec(cl, 5, 'B2', m, viol=True, served_providers='{"P": 1}'))
    R = pd.DataFrame(recs)
    primary = {m: ('P' if m != 'm7' else None) for m in models}
    df = A.hr1(R, R, models, primary, lambda *a: None)
    p1 = 2.0 / 2 ** 10
    for variant in ('primary', 'primary_provider_only'):
        x = df[df.analysis == variant].set_index('model')
        assert list(x.index) == models
        assert np.isnan(x.loc['m7', 'p_signflip'])
        assert x.loc['m7', 'p_holm'] == 1.0 and not x.loc['m7', 'pass']
        assert x.loc[models[:6], 'p_holm'].tolist() == pytest.approx([7 * p1] * 6)


# ----------------------------------------------------------------- final review Important #4
def _one_run(tmp_path, relay=True, path_violation=False, cond='Proposed', superseded=False):
    rid = f'{cond}_RM6_farm_nonmuang_T5_s311__claude-sonnet-4.6'
    rd = tmp_path / rid / 'attempt_1'
    FX.synth_run(str(rd), rid, 'farm_nonmuang', 311, 5, cond, 'claude-sonnet-4.6',
                 path_violation=path_violation, superseded=superseded)
    if not relay:
        os.remove(rd / 'relay.csv')
    row = {'block': 1, 'scene': 'farm_nonmuang', 'seed': 311, 'n': 5, 'cond': cond,
           'model': 'claude-sonnet-4.6'}
    att = {'attempt': 1, 'reason': 'ok', 'rundir': os.path.relpath(rd, tmp_path)}
    with open(FX.STAGE5_YAML) as f:
        cfg = __import__('yaml').safe_load(f)
    compute_run, _ = A.load_compute_run()
    return A.run_record(str(tmp_path), row, att, compute_run, cfg, {})


def test_missing_relay_data_makes_path_violation_missing(tmp_path):
    assert _one_run(tmp_path / 'a')['path_viol'] is False
    assert _one_run(tmp_path / 'b', path_violation=True)['path_viol'] is True
    rec = _one_run(tmp_path / 'c', relay=False)
    assert rec['usable'] and rec['n_unmatched'] > 0
    assert rec['path_viol'] is None                 # no data is not 'not violated' (section 5)


def test_superseded_assign_is_not_missing_relay_data(tmp_path):
    # final re-review Important (B2 D6): a goal overwritten in the same proposal was never flown,
    # so it is left out of HR-1b instead of making the run's status missing
    rec = _one_run(tmp_path / 'a', cond='B2', superseded=True)
    assert rec['usable'] and rec['n_superseded'] == 1 and rec['n_unmatched'] == 0
    assert rec['path_viol'] is False
    rec = _one_run(tmp_path / 'b', cond='B2', superseded=True, path_violation=True)
    assert rec['path_viol'] is True and rec['n_superseded'] == 1
    rec = _one_run(tmp_path / 'c', cond='B2', superseded=True, relay=False)
    assert rec['n_superseded'] == 1 and rec['n_unmatched'] > 0 and rec['path_viol'] is None
    rec = _one_run(tmp_path / 'd')                             # Proposed: unchanged, nothing superseded
    assert rec['n_superseded'] == 0 and rec['path_viol'] is False


def test_hr1b_counts_superseded_assigns_separately():
    lines = []
    R = _hr1b_frame([False, False, None], superseded=[1.0, 0.0, 2.0])
    R.loc[:, 'cond'] = 'B2'
    out = A.hr1b(R, ['m'], lambda *a: lines.append(' '.join(map(str, a))), True).set_index(['cond', 'model'])
    rec = out.loc[('B2', 'm')]
    assert rec.n_runs == 2 and rec.n_runs_missing_relay == 1
    assert rec.n_assign_superseded == 3 and rec.n_runs_with_superseded == 2
    assert 'superseded in the same proposal (not flown, left out) 3 (in 2 runs)' in '\n'.join(lines)


def _hr1b_frame(states, superseded=None):
    rows = []
    for i, pv in enumerate(states):
        rows.append({'run_id': f'r{i}', 'cond': 'Proposed', 'model': 'm', 'usable': True, 'path_viol': pv,
                     'executed_path_violations': 1.0 if pv else 0.0, 'hidden_over_cap': 0.0,
                     'n_assign': 5.0, 'n_unmatched': 5.0 if pv is None else 0.0, 'max_path_excess': 0.0,
                     'n_superseded': superseded[i] if superseded else 0.0})
    R = pd.DataFrame(rows)
    R['path_viol'] = pd.Series(states, index=R.index, dtype=object)
    return R


def test_hr1b_excludes_missing_relay_runs_and_says_so():
    lines = []
    R = _hr1b_frame([False, False, None])
    out = A.hr1b(R, ['m'], lambda *a: lines.append(' '.join(map(str, a))), True).set_index(['cond', 'model'])
    rec = out.loc[('Proposed', 'm')]
    assert rec.n_runs == 2 and rec.k_runs == 0 and rec.n_runs_missing_relay == 1
    txt = '\n'.join(lines)
    i_miss = txt.index('Proposed runs missing relay data: 1')
    i_rule = txt.index('HR-1b rule (section 6)')
    assert i_miss < i_rule
    assert '1 Proposed run(s) missing relay data are not counted as not violated' in txt[i_rule:]


# ----------------------------------------------------------------- final review Important #6
def test_hr2_runs_carry_min_cap(effect):
    runs = pd.read_csv(effect['out'] / 'hr2_runs.csv')
    assert 'min_cap' in runs.columns
    assert (runs.min_cap == 150.0).all()                       # synth plans cap drone 0 at 150 m


def _mtsp_rec(scene, seed, n, cond, model, total_path, complete=True, usable=True):
    return {'run_id': f'{cond}_{scene}_{seed}_{n}_{model}', 'scene': scene, 'seed': seed, 'n': n,
            'cond': cond, 'model': model, 'usable': usable, 'complete': complete, 'total_path': total_path}


def test_mtsp_compare_joins_b1_and_proposed_total_path():
    R = pd.DataFrame([
        _mtsp_rec('factory_hitech', 301, 5, 'B1', '', 1100.0),
        _mtsp_rec('factory_hitech', 301, 5, 'Proposed', 'm', 1210.0),
        _mtsp_rec('factory_hitech', 301, 5, 'B2', 'm', 900.0),                     # B2: not compared
        _mtsp_rec('factory_hitech', 301, 10, 'Proposed', 'm', 1500.0, complete=False),  # not COMPLETE
        _mtsp_rec('farm_nonmuang', 311, 5, 'B1', '', 800.0),                       # no mTSP row
        _mtsp_rec('farm_nonmuang', 311, 10, 'B1', '', 1000.0, usable=False)])
    mtsp = pd.DataFrame([
        {'scene': 'factory_hitech', 'seed': 301, 'n': 5, 'mtsp_total_m': 1000.0, 'status': 'ROUTING_SUCCESS',
         'n_unreachable_pairs': 0},
        {'scene': 'factory_hitech', 'seed': 301, 'n': 10, 'mtsp_total_m': 1300.0, 'status': 'ROUTING_SUCCESS',
         'n_unreachable_pairs': 0}])
    lines = []
    per_run, summ = A.mtsp_compare(R, mtsp, ['m'], lambda *a: lines.append(' '.join(map(str, a))))
    assert sorted(per_run.run_id) == ['B1_factory_hitech_301_5_', 'Proposed_factory_hitech_301_5_m']
    got = per_run.set_index('cond')
    assert got.loc['B1', 'ratio'] == pytest.approx(1.1) and got.loc['Proposed', 'ratio'] == pytest.approx(1.21)
    assert got.loc['Proposed', 'excess_m'] == pytest.approx(210.0)
    s = summ.set_index(['scene', 'cond', 'model'])
    assert s.loc[('factory_hitech', 'Proposed', 'm'), 'n_runs'] == 1
    assert s.loc[('farm_nonmuang', 'B1', ''), 'n_runs'] == 0
    assert s.loc[('farm_nonmuang', 'B1', ''), 'n_no_reference'] == 1
    assert any('mTSP reference' in x for x in lines)


def test_mtsp_cli_writes_comparison(tmp_path):
    rows = FX.synth_campaign(str(tmp_path), blocks=[1])
    plans = sorted({(r['scene'], r['seed'], r['n']) for r in rows})
    mt = tmp_path / 'mtsp_reference.csv'
    pd.DataFrame([{'scene': sc, 'seed': sd, 'n': n, 'mtsp_total_m': 900.0, 'status': 'ROUTING_SUCCESS',
                   'n_unreachable_pairs': 0} for sc, sd, n in plans]).to_csv(mt, index=False)
    rc, txt = run_cli(tmp_path, tmp_path / 'out', '--mtsp', str(mt))
    assert rc == 0
    comp = pd.read_csv(tmp_path / 'out' / 'mtsp_compare.csv')
    assert set(comp.cond) == {'B1', 'Proposed'} and len(comp) == 6 * 8     # 6 plans x (B1 + 7 Proposed)
    assert (comp.ratio > 1.0).all()
    assert 'mTSP reference (descriptive)' in txt
    rc, txt = run_cli(tmp_path, tmp_path / 'out2')
    assert 'mTSP reference: skipped (no --mtsp given)' in txt


# ----------------------------------------------------------------- final review Minor 1
def test_outputs_hide_the_home_directory(tmp_path):
    # every deposited output (results text and CSVs) is free of the home directory and of absolute
    # repository paths; run in a fresh process with HOME pointing at a folder that holds the runs
    import subprocess
    home = tmp_path / 'hm'
    base, out = home / 'campaign', home / 'campaign' / 'analysis'
    FX.synth_campaign(str(base), blocks=[1], seed=3)
    env = {**os.environ, 'HOME': str(home)}
    r = subprocess.run([sys.executable, os.path.join(HERE, 'stage6_analysis.py'), '--runs', '~/campaign',
                        '--out', '~/campaign/analysis'], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    txt = (out / 'results_stage6.txt').read_text()
    assert 'runs folder: ~/campaign' in txt and 'run order: run_order.csv' in txt
    for f in sorted(out.iterdir()):
        text = f.read_text()
        assert str(home) not in text, f.name
        assert '/home/' not in text and 'C:\\Users' not in text, f.name


# ----------------------------------------------------------------- design v5: partial-outage sensitivity
def test_hr1_partial_outage_sensitivity_drops_the_right_pairs(effect):
    h = effect['hr1'].set_index(['analysis', 'model'])
    drop = {'gpt-oss-120b': 1, 'mistral-small-3.2': 1, 'deepseek-v4-pro': 2}
    for m in MODELS:
        full = h.loc[('primary', m), 'n_pairs']
        assert h.loc[('drop_partial_outage', m), 'n_pairs'] == full - drop.get(m, 0), m
        assert h.loc[('drop_partial_outage', m), 'dropped_pairs'] == drop.get(m, 0), m
        assert h.loc[('drop_partial_outage', m), 'dropped_b2_c_runs'] == \
            (1 if m in ('mistral-small-3.2', 'gpt-oss-120b') else 0)
    assert 'sensitivity: partial outage' in effect['txt']
    assert 'B2 type (c) violations in the dropped pairs: 1 run(s), 1 command(s)' in effect['txt']
    # not part of the main result: the primary analysis keeps these pairs
    assert h.loc[('primary', 'deepseek-v4-pro'), 'n_pairs'] == 60
    assert 'stops.csv: 3 attempt(s) recorded as data in a no-reply streak that stopped the campaign' \
        in effect['txt']


def test_hr1_partial_outage_matches_independent_recomputation(effect):
    base, rows = effect['base'], effect['rows']
    att = chosen_attempt_dirs(base, 'first')
    with open(os.path.join(base, 'stops.csv'), newline='') as f:
        stops = {(r['run_id'], r['attempt']) for r in csv.DictReader(f) if r['recorded'] == '1'}

    def partial(a):
        with open(os.path.join(base, a['rundir'], 'events.csv'), newline='') as f:
            err = any(r['event_type'] == 'PROPOSAL' and
                      json.loads(r['extra'] or '{}').get('call', {}).get('status') == 'llm_error'
                      for r in csv.DictReader(f))
        return err or (a['run_id'], a['attempt']) in stops
    h = effect['hr1'].set_index(['analysis', 'model'])
    for m in MODELS:
        cells = {}
        for r in rows:
            if r['model'] != m or r['cond'] not in ('Proposed', 'B2'):
                continue
            a = att[FX.C.run_id_for(r)]
            if a['reason'] not in ('ok', 'abort', 'all_calls_failed'):
                continue
            cells.setdefault((r['scene'], r['seed'], r['n']), []).append(partial(a))
        kept = sum(1 for v in cells.values() if len(v) == 2 and not any(v))
        assert h.loc[('drop_partial_outage', m), 'n_pairs'] == kept, m


def test_hr3_partial_outage_sensitivity_uses_the_proposed_arm_only(effect):
    hr3 = pd.read_csv(effect['out'] / 'hr3.csv').set_index('model')
    drop = {'gpt-oss-120b': 1, 'deepseek-v4-pro': 1}             # the B2-only cases are kept for HR-3
    for m in MODELS:
        assert hr3.loc[m, 'n_pairs_partial_outage'] == hr3.loc[m, 'n_pairs'] - drop.get(m, 0), m
        assert hr3.loc[m, 'dropped_partial_outage'] == drop.get(m, 0)
        # the B2 arm of a cell whose Proposed arm is dropped for HR-3: its type (c) violation is reported
        assert hr3.loc[m, 'dropped_b2_c_runs'] == (1 if m == 'gpt-oss-120b' else 0), m
        assert hr3.loc[m, 'dropped_b2_c_commands'] == (1 if m == 'gpt-oss-120b' else 0), m
        assert hr3.loc[m, 'upper95_partial_outage'] < 0.05 and bool(hr3.loc[m, 'pass_partial_outage'])
    assert 'sensitivity (d) partial outage' in effect['txt']


def test_partial_outage_unit_cells():
    R = pd.DataFrame([_rec('f_1', 5, 'B1', ''), _rec('f_1', 10, 'B1', ''), _rec('f_1', 15, 'B1', ''),
                      _rec('f_1', 5, 'Proposed', 'm', n_llm_errors=2.0), _rec('f_1', 5, 'B2', 'm'),
                      _rec('f_1', 10, 'Proposed', 'm'),
                      _rec('f_1', 10, 'B2', 'm', in_stop_streak=True, exec_viol_fallback=2.0, viol=True),
                      _rec('f_1', 15, 'Proposed', 'm'), _rec('f_1', 15, 'B2', 'm', n_llm_errors=0.0)])
    cells = A.model_cells(R, 'm', {'m': None})
    pairs = A.variant_pairs(cells, 'drop_partial_outage')
    assert len(pairs) == 1
    got = A.partial_outage_dropped(cells)
    assert got == {'dropped_pairs': 2, 'dropped_b2_c_runs': 1, 'dropped_b2_c_commands': 2}
    # records without the new columns (older frames) drop nothing
    R0 = pd.DataFrame([_rec('f_1', 5, 'Proposed', 'm'), _rec('f_1', 5, 'B2', 'm')])
    assert len(A.variant_pairs(A.model_cells(R0, 'm', {'m': None}), 'drop_partial_outage')) == 1


def test_stop_members_reads_recorded_rows_only(tmp_path):
    assert A.stop_members(str(tmp_path)) == set()
    FX.write_stops(str(tmp_path), [('r1', 1, True, 'no_reply_streak3'), ('r2', 1, False, 'no_reply_streak3'),
                                   ('r3', 2, True, 'model_no_reply6')])
    assert A.stop_members(str(tmp_path)) == {('r1', 1), ('r3', 2)}


# ----------------------------------------------------------------- re-check m-8: a campaign with 6 models
SIX = [m for m in MODELS if m != 'mistral-small-3.2']          # design 10 step (2): one model removed


@pytest.fixture(scope='module')
def six(tmp_path_factory):
    base = tmp_path_factory.mktemp('six')
    rows = FX.synth_campaign(str(base), p_b2=0.5, p_prop=0.0, seed=3, models=SIX)
    out = base / 'out'
    rc, txt = run_cli(base, out)
    return {'base': base, 'out': out, 'rc': rc, 'txt': txt, 'rows': rows, 'hr1': pd.read_csv(out / 'hr1.csv')}


def test_six_models_hr1_family_is_six(six):
    assert six['rc'] == 0 and 'models (6):' in six['txt']
    h = six['hr1']
    for variant, x in h.groupby('analysis'):
        assert sorted(x.model) == sorted(SIX), variant
    prim = h[h.analysis == 'primary'].set_index('model').loc[SIX]
    holm6 = S.holm([1.0 if np.isnan(p) else p for p in prim.p_signflip])
    assert list(prim.p_holm) == pytest.approx(holm6)
    assert 'mistral-small-3.2' not in six['txt']


def test_six_models_hr3_bonferroni_percentile(six):
    q = 100.0 * (1.0 - 0.05 / 6)
    assert f'Bonferroni bound = percentile {q:.6f} (over 6 models)' in six['txt']
    hr3 = pd.read_csv(six['out'] / 'hr3.csv')
    assert sorted(hr3.model) == sorted(SIX)


@pytest.mark.skipif(shutil.which('Rscript') is None, reason='Rscript not installed')
def test_six_models_hr2_p_8_df_12_sensitivity_19(six, tmp_path):
    import subprocess
    r = subprocess.run(['Rscript', os.path.join(HERE, 'hr2.R'), str(six['out']), str(tmp_path)],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    res = pd.read_csv(tmp_path / 'hr2_results.csv')
    runs = res[(res.outcome == 'runs') & (res.x == 'n_targets')].set_index('method')
    assert runs.loc['GEE_MD', 'G'] == 20 and runs.loc['GEE_MD', 'p'] == 8           # intercept, slope, scene 1, model 5
    assert runs.loc['GEE_MD', 'df'] == 12 and bool(runs.loc['GEE_MD', 'primary'])
    assert runs.loc['GEE_MD_df_G-1', 'df'] == 19
