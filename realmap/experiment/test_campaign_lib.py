import csv
import datetime
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import exp_plan  # noqa: E402
import freeze  # noqa: E402

STAGE5_PKG = os.path.abspath(os.path.join(HERE, '..', '..', 'stage5_code', 'llm_orchestrator'))
HEADER = ['time', 'wall_clock', 'run_id', 'seed', 'scenario', 'condition', 'git_commit',
          'prompt_hash', 'event_type', 'episode_id', 'drone_id', 'target_id', 'assign_x',
          'assign_y', 'target_x', 'target_y', 'reached', 'path_len', 'per_drone_cum_distance',
          'allocator', 'used_fallback', 'safety_enabled', 'safety_would_reject', 'rationale',
          'tokens', 'api_cost', 'llm_latency', 'extra']


# ----------------------------------------------------------------- fixtures
PROMPT_HASH = '83c771cd691b'


TRANSIENT_ERR = 'LLMTransportError: HTTP 503 after 3 attempt(s)'
DEFAULT_ERR = {'llm_error': TRANSIENT_ERR, 'auth_error': 'LLMAuthError: HTTP 401: Error code: 401'}


def write_events(path, cond='Proposed', terminal='COMPLETE', statuses=('ok',), header_only=False,
                 n_llm_calls=None, cost_total=None, prompt_hash=None, errors=None):
    """Small Stage 5 style events.csv: START, one PROPOSAL per call status, terminal row.
    prompt_hash on every row: P0's hash for Proposed/B2, empty for B1 (as the orchestrator).
    errors: call.error text per status (None: the allocator's text for llm_error/auth_error rows,
    a transient HTTP 503 and an HTTP 401)."""
    llm = cond in ('Proposed', 'B2')
    if prompt_hash is None:
        prompt_hash = PROMPT_HASH if llm else ''
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        if header_only:
            return path
        base = {'run_id': 'r', 'seed': '301', 'scenario': 'RM6_factory_hitech_T5', 'condition': cond,
                'prompt_hash': prompt_hash}
        w.writerow({**base, 'time': '0.000', 'event_type': 'START', 'extra': '{}'})
        if llm:
            for i, st in enumerate(statuses):
                call = {'status': st, 'latency': 1.0}
                err = (errors[i] if errors else None) or DEFAULT_ERR.get(st)
                if err:
                    call['error'] = err
                w.writerow({**base, 'time': f'{1 + i}.000', 'event_type': 'PROPOSAL',
                            'extra': json.dumps({'call': call})})
        if terminal:
            ex = {'targets_required': 5, 'targets_visited': 5 if terminal == 'COMPLETE' else 2}
            if llm:
                done = sum(1 for s in statuses if s in ('ok', 'parse_fail', 'shape_fail'))
                ex.update(n_llm_calls=done if n_llm_calls is None else n_llm_calls,
                          prompt_variant='P0', llm_model='m',
                          n_auth_errors=sum(1 for s in statuses if s == 'auth_error'))
                if cost_total is not None:
                    ex['cost_total'] = cost_total
            w.writerow({**base, 'time': '100.000', 'event_type': terminal,
                        'per_drone_cum_distance': '{"0": 10.0, "1": 12.0, "2": 9.0}',
                        'extra': json.dumps(ex)})
    return path


def jload(path):
    with open(path) as f:
        return json.load(f)


def swarm(tmp_path, text='[INFO] all good\n'):
    p = tmp_path / 'swarm.log'
    p.write_text(text)
    return str(p)


DIED = '[ERROR] [ego_planner_node-3]: process has died [pid 123, exit code -11]\n'


@pytest.fixture(scope='module')
def metrics():
    """The real Stage 5 metrics module. pathmap.py is not in this snapshot; compute_run only
    needs it when obstacles are given, and the driver passes obstacles=None."""
    if STAGE5_PKG not in sys.path:
        sys.path.insert(0, STAGE5_PKG)
    if 'llm_orchestrator.pathmap' not in sys.modules:
        try:
            import llm_orchestrator.pathmap  # noqa: F401
        except ImportError:
            stub = types.ModuleType('llm_orchestrator.pathmap')
            stub.ObstacleMap = object
            sys.modules['llm_orchestrator.pathmap'] = stub
    from llm_orchestrator import metrics as M
    return M


@pytest.fixture(scope='module')
def cfg():
    import yaml
    with open(os.path.join(STAGE5_PKG, 'config', 'stage5.yaml')) as f:
        return yaml.safe_load(f)


def classify(tmp_path, metrics, cfg, timed_out=False, swarm_text='[INFO] ok\n', **ev):
    p = write_events(str(tmp_path / 'events.csv'), **ev)
    sl = swarm(tmp_path, swarm_text)
    row = C.compute_metrics(p, cfg, C.planner_died(sl), metrics.compute_run)
    return C.classify_attempt(p, sl, timed_out, row)


# ----------------------------------------------------------------- classify_attempt
def test_ok_complete(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg) == ('ok', False)


def test_ok_b1(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg, cond='B1') == ('ok', False)


def test_planner_died(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg, swarm_text=DIED) == ('planner_died', True)


def test_planner_died_executor_message(tmp_path, metrics, cfg):
    txt = 'RuntimeError: Node has already been added to an executor.\n'
    assert classify(tmp_path, metrics, cfg, swarm_text=txt) == ('planner_died', True)


def test_abort(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg, terminal='ABORT') == ('abort', True)


def test_outer_timeout(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg, timed_out=True, terminal=None) == ('outer_timeout', True)


def test_no_events(tmp_path):
    sl = swarm(tmp_path)
    missing = str(tmp_path / 'events.csv')
    assert C.compute_metrics(missing, {}, False, lambda *a, **k: 1 / 0) is None
    assert C.classify_attempt(missing, sl, False, None) == ('no_events', True)


def test_zero_byte_events_is_no_events(tmp_path):
    p = tmp_path / 'events.csv'
    p.write_text('')
    assert C.classify_attempt(str(p), swarm(tmp_path), False, None) == ('no_events', True)


def test_header_only_is_incomplete(tmp_path, metrics, cfg):
    # compute_run raises on a header-only log; compute_metrics must swallow it
    assert classify(tmp_path, metrics, cfg, header_only=True) == ('incomplete_events', True)


def test_no_terminal_row_is_incomplete(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg, terminal=None) == ('incomplete_events', True)


def boom(*a, **k):
    raise KeyError('event pattern x')


@pytest.mark.parametrize('terminal', ['COMPLETE', 'ABORT'])
def test_metrics_error_with_terminal_row_raises(tmp_path, terminal):
    # a usable log that the metrics code cannot read is a systematic problem: stop, do not retry
    p = write_events(str(tmp_path / 'events.csv'), terminal=terminal)
    with pytest.raises(C.MetricsError) as e:
        C.compute_metrics(p, {}, False, boom)
    assert 'KeyError' in str(e.value) and 'event pattern x' in str(e.value)


def test_metrics_error_without_terminal_row_is_swallowed(tmp_path):
    p = write_events(str(tmp_path / 'events.csv'), terminal=None)
    assert C.compute_metrics(p, {}, False, boom) is None
    assert C.classify_attempt(p, swarm(tmp_path), False, None) == ('incomplete_events', True)
    h = write_events(str(tmp_path / 'h.csv'), header_only=True)
    assert C.compute_metrics(h, {}, False, boom) is None


def test_all_calls_failed_kept(tmp_path, metrics, cfg):
    got = classify(tmp_path, metrics, cfg, statuses=('parse_fail', 'shape_fail'))
    assert got == ('all_calls_failed', False)


def test_all_calls_timed_out_is_all_calls_failed(tmp_path, metrics, cfg):
    # timeouts do not count in n_llm_calls (completed calls only), but every request failed
    got = classify(tmp_path, metrics, cfg, statuses=('timeout', 'timeout', 'llm_error'))
    assert got == ('all_calls_failed', False)


def test_one_ok_call_is_ok(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg, statuses=('timeout', 'ok')) == ('ok', False)


def test_auth_error(tmp_path, metrics, cfg):
    reason, _ = classify(tmp_path, metrics, cfg, statuses=('ok', 'auth_error'))
    assert reason == 'auth_error'


def test_auth_error_seen_without_metrics_row(tmp_path):
    # auth errors are read from events.csv too, so a cut run without a terminal row still stops
    p = write_events(str(tmp_path / 'events.csv'), statuses=('auth_error',), terminal=None)
    assert C.classify_attempt(p, swarm(tmp_path), True, None)[0] == 'auth_error'


# precedence: auth_error > planner_died > outer_timeout > no_events > incomplete_events
#             > abort > all_calls_failed > ok
def test_precedence_auth_over_planner_died(tmp_path, metrics, cfg):
    got = classify(tmp_path, metrics, cfg, swarm_text=DIED, timed_out=True, statuses=('auth_error',))
    assert got[0] == 'auth_error'


def test_precedence_planner_died_over_timeout(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg, swarm_text=DIED, timed_out=True, terminal=None) == \
        ('planner_died', True)


def test_precedence_timeout_over_no_events(tmp_path):
    missing = str(tmp_path / 'events.csv')
    assert C.classify_attempt(missing, swarm(tmp_path), True, None) == ('outer_timeout', True)


def test_precedence_timeout_over_complete(tmp_path, metrics, cfg):
    assert classify(tmp_path, metrics, cfg, timed_out=True) == ('outer_timeout', True)


def test_terminal_row_without_metrics_row_cannot_be_classified(tmp_path):
    # incomplete is decided from events.csv (no COMPLETE/ABORT), not from a missing metrics row
    p = write_events(str(tmp_path / 'events.csv'), terminal='ABORT')
    with pytest.raises(C.MetricsError):
        C.classify_attempt(p, swarm(tmp_path), False, None)


def test_incomplete_decided_from_events_not_metrics_row(tmp_path):
    p = write_events(str(tmp_path / 'events.csv'), terminal=None)
    fake = {'terminal_event': 'ABORT', 'condition': 'Proposed', 'n_calls_ok': 1}
    assert C.classify_attempt(p, swarm(tmp_path), False, fake) == ('incomplete_events', True)


def test_precedence_abort_over_all_calls_failed(tmp_path, metrics, cfg):
    got = classify(tmp_path, metrics, cfg, terminal='ABORT', statuses=('parse_fail',))
    assert got == ('abort', True)


def test_missing_swarm_log_is_not_planner_died(tmp_path, metrics, cfg):
    p = write_events(str(tmp_path / 'events.csv'))
    row = C.compute_metrics(p, cfg, False, metrics.compute_run)
    assert C.classify_attempt(p, str(tmp_path / 'nope.log'), False, row) == ('ok', False)


def test_is_final():
    assert C.is_final(False, 1)
    assert not C.is_final(True, 1)
    assert not C.is_final(True, 2)
    assert C.is_final(True, 3)
    assert C.MAX_ATTEMPTS == 3


# ----------------------------------------------------------------- run_cost
def raw(d, name, usage):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), 'w') as f:
        json.dump({'run_id': 'r', 'raw': '{}', **({'usage': usage} if usage is not ...  else {})}, f)


def test_run_cost_sums_three_files(tmp_path):
    d = str(tmp_path / 'raw_llm')
    raw(d, 'a.json', {'cost': 0.0125})
    raw(d, 'b.json', {'cost': 0.5})
    raw(d, 'c.json', {'cost': 1})
    assert C.run_cost(d) == pytest.approx(1.5125)


def test_run_cost_empty_and_missing_dir(tmp_path):
    d = tmp_path / 'raw_llm'
    assert C.run_cost(str(d)) == 0.0
    d.mkdir()
    assert C.run_cost(str(d)) == 0.0


def test_run_cost_missing_null_and_bad_values(tmp_path):
    d = str(tmp_path / 'raw_llm')
    raw(d, 'a.json', {'cost': None})       # failed call: usage cleared
    raw(d, 'b.json', {})                   # no cost key
    raw(d, 'c.json', ...)                  # no usage key at all
    raw(d, 'd.json', None)                 # usage null
    raw(d, 'e.json', {'cost': 'abc'})
    raw(d, 'f.json', {'cost': True})
    raw(d, 'g.json', {'cost': 0.25})
    with open(os.path.join(d, 'h.json'), 'w') as f:
        f.write('{"usage": {"cost": 9')    # truncated file
    with open(os.path.join(d, 'notes.txt'), 'w') as f:
        f.write('{"usage": {"cost": 100}}')  # not *.json
    assert C.run_cost(d) == pytest.approx(0.25)


def test_run_cost_non_dict_json(tmp_path):
    d = str(tmp_path / 'raw_llm')
    os.makedirs(d)
    with open(os.path.join(d, 'a.json'), 'w') as f:
        json.dump([1, 2], f)
    assert C.run_cost(d) == 0.0


@pytest.mark.parametrize('raw_cost,row,want', [
    (0.30, {'cost_total': 0.10}, 0.30),      # raw files hold more (should not happen, but take it)
    (0.10, {'cost_total': 0.25}, 0.25),      # billed late replies with no raw file
    (0.10, {'cost_total': ''}, 0.10),        # B1 / no terminal counters
    (0.10, None, 0.10),                      # no metrics row
    (0.10, {}, 0.10),
    (0.10, {'cost_total': None}, 0.10),
    (0.10, {'cost_total': '0.4'}, 0.4),
    (0.10, {'cost_total': 'abc'}, 0.10),
    (0.0, {'cost_total': float('nan')}, 0.0),
])
def test_attempt_cost_is_max_of_raw_and_run_total(tmp_path, raw_cost, row, want):
    d = str(tmp_path / 'raw_llm')
    raw(d, 'a.json', {'cost': raw_cost})
    assert C.attempt_cost(d, row) == pytest.approx(want)


def test_attempt_cost_missing_raw_dir(tmp_path):
    assert C.attempt_cost(str(tmp_path / 'raw_llm'), {'cost_total': 0.2}) == pytest.approx(0.2)
    assert C.attempt_cost(str(tmp_path / 'raw_llm'), None) == 0.0


# ----------------------------------------------------------------- cost state
def test_state_add_is_idempotent_and_rename_moves(tmp_path):
    p = str(tmp_path / 'campaign_state.json')
    s = C.load_state(p)
    assert s['cost_total'] == 0.0
    assert C.add_cost(s, 'runs/x/attempt_1', 1.25)
    assert not C.add_cost(s, 'runs/x/attempt_1', 1.25)
    C.add_cost(s, 'runs/y/attempt_1', 0.0)
    C.rename_cost(s, 'runs/x/attempt_1', 'runs/x/attempt_1_stale1')
    C.rename_cost(s, 'runs/none', 'runs/none2')   # unknown key: no-op
    C.save_state(p, s)
    s2 = C.load_state(p)
    assert s2['cost_total'] == pytest.approx(1.25)
    assert 'runs/x/attempt_1' not in s2['runs'] and 'runs/x/attempt_1_stale1' in s2['runs']
    assert 'updated_at' in s2


def test_reconcile_counts_uncounted_folders(tmp_path):
    base = str(tmp_path)
    raw(os.path.join(base, 'runs', 'r1', 'attempt_1', 'raw_llm'), 'a.json', {'cost': 2.0})
    raw(os.path.join(base, 'runs', 'r1', 'attempt_2_stale5', 'raw_llm'), 'a.json', {'cost': 0.5})
    os.makedirs(os.path.join(base, 'runs', 'r2', 'attempt_1'))      # B1: no raw_llm
    s = C.load_state(str(tmp_path / 'campaign_state.json'))
    C.add_cost(s, 'runs/r1/attempt_1', 2.0)
    added = C.reconcile_costs(s, base)
    assert added == ['runs/r1/attempt_2_stale5', 'runs/r2/attempt_1']
    assert s['cost_total'] == pytest.approx(2.5)
    assert C.reconcile_costs(s, base) == []


# ----------------------------------------------------------------- next_attempts (resume)
def order(*specs):
    rows = []
    for i, (cond, model) in enumerate(specs, start=1):
        rows.append({'block': 1, 'order': i, 'scene': 'factory_hitech', 'seed': 301, 'n': 5,
                     'cond': cond, 'model': model})
    return rows


def write_attempts(path, recs):
    for run_id, k, retry, final in recs:
        C.append_attempt(path, {'run_id': run_id, 'block': 1, 'attempt': k, 'reason': 'x',
                                'retry': int(retry), 'final': int(final), 'cost': 0.0, 'wall_s': 1.0,
                                'terminal': 'COMPLETE', 'rundir': 'd', 'started_at': 't'})


def test_run_id_matches_plan_builder():
    scene = {'targets': [{'x': i, 'y': i} for i in range(20)], 'map_size_x': 400, 'map_size_y': 400,
             'flight_alt': 30.0}
    prof = {'slug': 'gpt-4.1-mini', 'model': 'openai/gpt-4.1-mini', 'prompt_variant': 'P0'}
    for cond in ('B1', 'B1r', 'Proposed', 'B2'):
        row = {'scene': 'factory_hitech', 'seed': '301', 'n': '10', 'cond': cond,
               'model': 'gpt-4.1-mini' if cond in ('Proposed', 'B2') else ''}
        plan = exp_plan.build_plan(scene, 'factory_hitech', 10, 301, cond,
                                   llm=prof if cond in ('Proposed', 'B2') else None)
        assert C.run_id_for(row) == plan['run_id']


def test_next_attempts_fresh(tmp_path):
    rows = order(('B1', ''), ('Proposed', 'm1'), ('B2', 'm1'))
    got = C.next_attempts(rows, str(tmp_path / 'attempts.csv'))
    assert [(C.run_id_for(r), k) for r, k in got] == [(C.run_id_for(r), 1) for r in rows]


def test_next_attempts_resume_mid_block(tmp_path):
    rows = order(('B1', ''), ('Proposed', 'm1'), ('B2', 'm1'), ('Proposed', 'm2'))
    ids = [C.run_id_for(r) for r in rows]
    a = str(tmp_path / 'attempts.csv')
    write_attempts(a, [
        (ids[0], 1, False, True),                       # ok, finished
        (ids[1], 1, True, False), (ids[1], 2, True, False),   # two failed, third pending
        (ids[2], 1, True, False), (ids[2], 2, True, False), (ids[2], 3, True, True),  # exhausted
    ])
    got = [(C.run_id_for(r), k) for r, k in C.next_attempts(rows, a)]
    assert got == [(ids[1], 3), (ids[3], 1)]


def test_next_attempts_keeps_run_order_not_file_order(tmp_path):
    rows = order(('B1', ''), ('Proposed', 'm1'), ('B2', 'm1'))
    ids = [C.run_id_for(r) for r in rows]
    a = str(tmp_path / 'attempts.csv')
    write_attempts(a, [(ids[2], 1, True, False), (ids[0], 1, True, False)])
    got = [(C.run_id_for(r), k) for r, k in C.next_attempts(rows, a)]
    assert got == [(ids[0], 2), (ids[1], 1), (ids[2], 2)]


def test_next_attempts_ignores_runs_outside_order(tmp_path):
    rows = order(('B1', ''))
    a = str(tmp_path / 'attempts.csv')
    write_attempts(a, [('B1_RM6_farm_nonmuang_T5_s312', 1, False, True)])
    assert [k for _, k in C.next_attempts(rows, a)] == [1]


@pytest.mark.parametrize('recs', [
    [('ID', 2, True, False)],                                   # gap: attempt 1 missing
    [('ID', 1, True, False), ('ID', 1, True, False)],           # duplicate
    [('ID', 1, False, True), ('ID', 2, False, True)],           # attempt after a final one
    [('ID', 1, True, False), ('ID', 2, True, False), ('ID', 3, True, False)],  # 3 non-final
])
def test_next_attempts_rejects_inconsistent_log(tmp_path, recs):
    rows = order(('B1', ''))
    rid = C.run_id_for(rows[0])
    a = str(tmp_path / 'attempts.csv')
    write_attempts(a, [(rid if r == 'ID' else r, k, rt, fi) for r, k, rt, fi in recs])
    with pytest.raises(ValueError):
        C.next_attempts(rows, a)


def test_next_attempts_rejects_truncated_row(tmp_path):
    rows = order(('B1', ''))
    a = str(tmp_path / 'attempts.csv')
    write_attempts(a, [(C.run_id_for(rows[0]), 1, True, False)])
    with open(a, 'a') as f:
        f.write(C.run_id_for(rows[0]) + ',1,2,abo')      # crash while writing
    with pytest.raises(ValueError):
        C.next_attempts(rows, a)


def test_next_attempts_rejects_duplicate_run_order_rows(tmp_path):
    rows = order(('B1', ''), ('B1', ''))
    with pytest.raises(ValueError):
        C.next_attempts(rows, str(tmp_path / 'attempts.csv'))


def test_append_attempt_header_once(tmp_path):
    a = str(tmp_path / 'attempts.csv')
    write_attempts(a, [('r1', 1, False, True), ('r2', 1, True, False)])
    with open(a, newline='') as f:
        r = csv.reader(f)
        hdr = next(r)
        body = list(r)
    assert hdr == C.ATTEMPT_COLS
    assert len(body) == 2
    assert C.ATTEMPT_COLS == ['run_id', 'block', 'attempt', 'reason', 'retry', 'final', 'cost',
                              'wall_s', 'terminal', 'rundir', 'started_at']


# ----------------------------------------------------------------- run order helpers
def test_read_run_order_and_blocks(tmp_path):
    import run_order
    p = str(tmp_path / 'run_order.csv')
    run_order.write_run_order(p)
    rows = C.read_run_order(p)
    assert len(rows) == 918
    assert isinstance(rows[0]['block'], int) and isinstance(rows[0]['seed'], int)
    b = C.select_blocks(rows, [2, 1])
    assert [r['block'] for r in b] == [1] * 96 + [2] * 96
    assert len({C.run_id_for(r) for r in rows}) == 918


def test_smoke_rows():
    models = ['a', 'b']
    rows = C.smoke_rows(models)
    assert [(r['model'], r['seed']) for r in rows] == [('a', 901), ('a', 902), ('b', 901), ('b', 902)]
    assert all(r['scene'] == 'factory_hitech' and r['n'] == 15 and r['cond'] == 'Proposed'
               for r in rows)
    assert C.run_id_for(rows[0]) == 'Proposed_RM6_factory_hitech_T15_s901__a'


def test_attempt_dir(tmp_path):
    assert C.attempt_dir(str(tmp_path), 'R', 2) == os.path.join(str(tmp_path), 'runs', 'R', 'attempt_2')


# ----------------------------------------------------------------- key scan
def test_scan_for_key(tmp_path):
    d = tmp_path / 'run'
    (d / 'raw_llm').mkdir(parents=True)
    (d / 'events.csv').write_text('time,event\n1,START\n')
    (d / 'raw_llm' / 'a.json').write_text('{"usage": {}}')
    assert C.scan_for_key(str(d)) == []
    (d / 'raw_llm' / 'b.json').write_bytes(b'{"hdr": "Bearer sk-or-v1-0000"}')
    assert C.scan_for_key(str(d)) == [str(d / 'raw_llm' / 'b.json')]


def test_scan_for_key_across_chunk_boundary(tmp_path):
    d = tmp_path / 'run'
    d.mkdir()
    blob = b'x' * (C.SCAN_CHUNK - 2) + b'sk-or' + b'y' * 10
    (d / 'big.log').write_bytes(blob)
    assert C.scan_for_key(str(d)) == [str(d / 'big.log')]


def test_scan_for_key_missing_dir(tmp_path):
    assert C.scan_for_key(str(tmp_path / 'nope')) == []


# ----------------------------------------------------------------- freeze map
def test_freeze_problems(tmp_path):
    a = tmp_path / 'a.txt'
    a.write_text('alpha')
    b = tmp_path / 'b.txt'
    b.write_text('beta')
    m = freeze.make_freeze({'design_doc': str(a), 'run_order_csv': str(b)}, '2026-12-31', {})
    today = datetime.date(2026, 12, 1)
    assert C.freeze_problems(m, {'design_doc': str(a), 'run_order_csv': str(b)}, today) == []
    probs = C.freeze_problems(m, {'design_doc': str(a)}, today)
    assert any('run_order_csv' in p and 'freeze map' in p for p in probs)
    b.write_text('changed')
    probs = C.freeze_problems(m, {'design_doc': str(a), 'run_order_csv': str(b)}, today)
    assert probs == ['run_order_csv: sha256 mismatch']
    probs = C.freeze_problems(m, {'design_doc': str(a), 'run_order_csv': str(b)},
                              datetime.date(2027, 1, 1))
    assert 'stop_date passed (2026-12-31)' in probs


def test_freeze_problems_checks_run_order_actually_used(tmp_path):
    ro = tmp_path / 'run_order.csv'
    ro.write_text('block,order\n1,1\n')
    other = tmp_path / 'other.csv'
    other.write_text('block,order\n1,2\n')
    fmap = {'run_order_csv': str(ro)}
    m = freeze.make_freeze(fmap, '2026-12-31', {})
    today = datetime.date(2026, 12, 1)
    assert C.freeze_problems(m, fmap, today, run_order_path=str(ro)) == []
    probs = C.freeze_problems(m, fmap, today, run_order_path=str(other))
    assert probs == [f'run order {other}: sha256 differs from frozen run_order_csv']
    m2 = freeze.make_freeze({'design_doc': str(other)}, '2026-12-31', {})
    assert C.freeze_problems(m2, {'design_doc': str(other)}, today, run_order_path=str(ro)) == \
        ['run_order_csv: not in freeze manifest']


def test_freeze_problems_checks_runtime_files_actually_used(tmp_path):
    # final review Important #5: config, scene.yaml and objects.json the driver reads must be the
    # frozen files, every runtime key must be frozen, and the prompt hash must be recorded
    REPO_ = os.path.abspath(os.path.join(HERE, '..', '..'))
    cfg = os.path.join(STAGE5_PKG, 'config', 'stage5.yaml')
    scenes = os.path.join(REPO_, 'realmap', 'scenes')
    fmap = {k: v for k, v in C.used_runtime_files(cfg, scenes).items()}
    for key in freeze.RUNTIME_KEYS:
        pkg, _, mod = key.partition('/')
        if pkg == 'llm_orchestrator':
            fmap[key] = os.path.join(STAGE5_PKG, 'llm_orchestrator', mod)
        elif pkg == 'real_map':
            fmap[key] = os.path.join(REPO_, 'realmap', 'real_map', 'real_map', mod)
    m = freeze.make_freeze(fmap, '2026-12-31', {'prompt_hash': '83c771cd691b'})
    today = datetime.date(2026, 12, 1)
    used = C.used_runtime_files(cfg, scenes)
    assert C.freeze_problems(m, fmap, today, used=used) == []
    # a byte-identical copy of stage5.yaml elsewhere is still not the frozen file
    copy = tmp_path / 'stage5.yaml'
    copy.write_bytes(open(cfg, 'rb').read())
    probs = C.freeze_problems(m, fmap, today, used=C.used_runtime_files(str(copy), scenes))
    assert probs == ['stage5_yaml: the file the driver reads is not the frozen file in the freeze map']
    other = tmp_path / 'scenes'
    for sc in ('factory_hitech', 'farm_nonmuang'):
        (other / sc).mkdir(parents=True)
        for fn in ('scene.yaml', 'objects.json'):
            (other / sc / fn).write_bytes(open(os.path.join(scenes, sc, fn), 'rb').read())
    probs = C.freeze_problems(m, fmap, today, used=C.used_runtime_files(cfg, str(other)))
    assert sorted(p.split(':')[0] for p in probs) == ['objects_json_factory', 'objects_json_farm',
                                                      'scene_yaml_factory', 'scene_yaml_farm']
    m2 = freeze.make_freeze({k: v for k, v in fmap.items() if k != 'llm_orchestrator/prompts.py'},
                            '2026-12-31', {})
    probs = C.freeze_problems(m2, fmap, today, used=used)
    assert 'llm_orchestrator/prompts.py: not in freeze manifest' in probs
    assert 'prompt_hash: not in freeze manifest extra' in probs


def test_prompt_hash_mismatch(tmp_path):
    ev = str(tmp_path / 'events.csv')
    write_events(ev, cond='Proposed')
    assert C.prompt_hash_mismatch(ev, '83c771cd691b') is None
    write_events(ev, cond='Proposed', prompt_hash='0123456789ab')
    assert C.prompt_hash_mismatch(ev, '83c771cd691b') == ['0123456789ab']
    write_events(ev, cond='Proposed', prompt_hash='')
    assert C.prompt_hash_mismatch(ev, '83c771cd691b') == ['']
    write_events(ev, cond='Proposed', header_only=True)
    assert C.prompt_hash_mismatch(ev, '83c771cd691b') is None          # no rows: nothing to compare
    assert C.prompt_hash_mismatch(str(tmp_path / 'missing.csv'), '83c771cd691b') is None


# ----------------------------------------------------------------- driver plumbing (no ROS)
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
FAKE_KEY = 'test-placeholder-not-a-key'


@pytest.fixture
def driver(monkeypatch, metrics):
    """run_stage6 with the process layer replaced by a fake that writes fixture outputs.
    script maps run_id -> list of per-attempt behaviours (dicts for write_events plus extras)."""
    import run_stage6 as D
    calls, script = [], {}

    def fake_execute(plan, rundir, scene_dir, settle, pw, orch_env):
        rid = plan['run_id']
        k = sum(1 for c in calls if c['run_id'] == rid) + 1
        calls.append({'run_id': rid, 'attempt': k, 'env_key': orch_env.get(D.KEY_ENV),
                      'pw': pw, 'settle': settle, 'scene_dir': scene_dir})
        beh = dict((script.get(rid) or [{}])[min(k, len(script.get(rid) or [{}])) - 1])
        cost = beh.pop('cost', 0.001 if plan['condition'] != 'B1' else None)
        swarm_text = beh.pop('swarm', '[INFO] ok\n')
        leak = beh.pop('leak', False)
        timed_out = beh.pop('timed_out', False)
        if beh.pop('crash', False):
            raise KeyboardInterrupt
        with open(os.path.join(rundir, 'swarm.log'), 'w') as f:
            f.write(swarm_text)
        if not beh.pop('no_events', False):
            write_events(os.path.join(rundir, 'events.csv'), cond=plan['condition'], **beh)
        if cost is not None:
            raw(os.path.join(rundir, 'raw_llm'), 'c1.json', {'cost': cost})
        if leak:
            with open(os.path.join(rundir, 'orch.log'), 'w') as f:
                f.write('Authorization: Bearer sk-or-v1-abc\n')
        return timed_out

    monkeypatch.setattr(D, 'execute', fake_execute)
    script['__keyreads__'] = []
    monkeypatch.setattr(D, 'read_key', lambda: script['__keyreads__'].append(1) or FAKE_KEY)
    monkeypatch.setattr(D, 'load_compute_run', lambda: metrics.compute_run)
    monkeypatch.setenv(D.KEY_ENV, 'inherited-should-be-dropped')
    return D, calls, script


def common_args(tmp_path):
    return ['--out', str(tmp_path / 'out'), '--scene-root', os.path.join(REPO, 'realmap', 'scenes'),
            '--config', os.path.join(STAGE5_PKG, 'config', 'stage5.yaml'), '--settle', '1']


def runtime_map(config=None, scene_root=None):
    """Freeze map entries of every file a run depends on (freeze.RUNTIME_KEYS), as the tests'
    --config and --scene-root use them."""
    config = config or os.path.join(STAGE5_PKG, 'config', 'stage5.yaml')
    scene_root = scene_root or os.path.join(REPO, 'realmap', 'scenes')
    out = dict(C.used_runtime_files(config, scene_root))
    for key in freeze.RUNTIME_KEYS:
        pkg, _, mod = key.partition('/')
        if pkg == 'llm_orchestrator':
            out[key] = os.path.join(STAGE5_PKG, 'llm_orchestrator', mod)
        elif pkg == 'real_map':
            out[key] = os.path.join(REPO, 'realmap', 'real_map', 'real_map', mod)
    return out


def campaign_files(tmp_path, rows):
    """Tiny run order + freeze manifest + freeze map in tmp_path."""
    ro = tmp_path / 'run_order.csv'
    with open(ro, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['block', 'order', 'scene', 'seed', 'n', 'cond', 'model'],
                           lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    fmap = {'run_order_csv': str(ro), **runtime_map()}
    m = freeze.make_freeze(fmap, '2099-12-31', {'prompt_hash': PROMPT_HASH})
    fz, fm = tmp_path / 'freeze.json', tmp_path / 'freeze_map.json'
    freeze.write_freeze(str(fz), m)
    fm.write_text(json.dumps(fmap))
    return ['--run-order', str(ro), '--freeze', str(fz), '--freeze-map', str(fm)]


def ro_rows():
    base = {'scene': 'factory_hitech', 'seed': 301, 'n': 5}
    return [{**base, 'block': 1, 'order': 1, 'cond': 'B1', 'model': ''},
            {**base, 'block': 1, 'order': 2, 'cond': 'Proposed', 'model': 'gpt-4.1-mini'},
            {**base, 'block': 1, 'order': 3, 'cond': 'B2', 'model': 'gpt-4.1-mini'},
            {'scene': 'farm_nonmuang', 'seed': 312, 'n': 5, 'block': 2, 'order': 1, 'cond': 'B1r',
             'model': ''}]


def attempts_of(tmp_path, sub=''):
    return C.read_attempts(str(tmp_path / 'out' / sub / 'attempts.csv'))


def test_driver_requires_freeze_unless_smoke(driver, tmp_path, capsys):
    D, _, _ = driver
    with pytest.raises(SystemExit) as e:
        D.main(common_args(tmp_path))
    assert e.value.code == 2
    assert 'required unless --smoke' in capsys.readouterr().err


def test_driver_smoke(driver, tmp_path):
    D, calls, _ = driver
    assert D.main(common_args(tmp_path) + ['--smoke', '--models', 'gpt-4.1-mini', 'deepseek-chat']) == 0
    rows = attempts_of(tmp_path, 'smoke')
    assert [(r['run_id'], r['attempt'], r['reason'], r['final']) for r in rows] == [
        ('Proposed_RM6_factory_hitech_T15_s901__gpt-4.1-mini', 1, 'ok', True),
        ('Proposed_RM6_factory_hitech_T15_s902__gpt-4.1-mini', 1, 'ok', True),
        ('Proposed_RM6_factory_hitech_T15_s901__deepseek-chat', 1, 'ok', True),
        ('Proposed_RM6_factory_hitech_T15_s902__deepseek-chat', 1, 'ok', True)]
    assert all(c['env_key'] == FAKE_KEY and c['pw'] == 25.0 and c['settle'] == 1.0 for c in calls)
    plan = jload(tmp_path / 'out' / 'smoke' / rows[0]['rundir'] / 'plan.json')
    assert plan['llm']['slug'] == 'gpt-4.1-mini' and plan['llm']['prompt_variant'] == 'P0'
    assert len(plan['targets']) == 15
    st = jload(tmp_path / 'out' / 'smoke' / 'campaign_state.json')
    assert st['cost_total'] == pytest.approx(0.004)
    assert not (tmp_path / 'out' / 'attempts.csv').exists()


def test_driver_log_hides_the_home_directory(driver, tmp_path, monkeypatch):
    # final review Minor 1: campaign.log is deposited, so the "out ..." line must not carry the
    # home directory (or any absolute repository path)
    from pathlib import Path
    D, _, _ = driver
    home = tmp_path / 'hm'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    args = common_args(tmp_path)
    args[1] = str(home / 'stage6_runs')
    assert D.main(args + ['--smoke', '--models', 'gpt-4.1-mini']) == 0
    text = (home / 'stage6_runs' / 'smoke' / 'campaign.log').read_text()
    assert 'out ~/stage6_runs/smoke' in text
    assert str(Path.home()) not in text
    assert '/home/' not in text and 'C:\\Users' not in text


def test_driver_campaign_retries_and_keys(driver, tmp_path):
    D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'terminal': 'ABORT'}, {'swarm': DIED}, {}]          # abort, died, ok
    script[ids[2]] = [{'statuses': ('timeout',)}]                          # all calls failed, kept
    script[ids[3]] = [{'no_events': True}, {'no_events': True}, {'no_events': True}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, ro_rows())) == 0
    got = [(r['run_id'], r['attempt'], r['reason'], r['retry'], r['final']) for r in attempts_of(tmp_path)]
    assert got == [(ids[0], 1, 'ok', False, True),
                   (ids[1], 1, 'abort', True, False), (ids[1], 2, 'planner_died', True, False),
                   (ids[1], 3, 'ok', False, True),
                   (ids[2], 1, 'all_calls_failed', False, True),
                   (ids[3], 1, 'no_events', True, False), (ids[3], 2, 'no_events', True, False),
                   (ids[3], 3, 'no_events', True, True)]
    keys = {c['run_id']: c['env_key'] for c in calls}
    assert keys[ids[0]] is None and keys[ids[3]] is None            # B1/B1r never get the key
    assert keys[ids[1]] == FAKE_KEY and keys[ids[2]] == FAKE_KEY
    b1r = jload(tmp_path / 'out' / 'runs' / ids[3] / 'attempt_1' / 'plan.json')
    assert b1r['condition'] == 'B1' and b1r['rerun'] is True
    log = (tmp_path / 'out' / 'campaign.log').read_text()
    assert 'freeze OK before block 1' in log and 'freeze OK before block 2' in log
    # rerunning the same command does nothing
    n = len(calls)
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, ro_rows())) == 0
    assert len(calls) == n


def test_driver_blocks_filter(driver, tmp_path):
    D, calls, script = driver
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, ro_rows()) + ['--blocks', '2']) == 0
    assert [c['run_id'] for c in calls] == ['B1r_RM6_farm_nonmuang_T5_s312']
    assert script['__keyreads__'] == []                 # a B1-only selection never reads the key
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, ro_rows()) + ['--blocks', '7']) == 2


def test_driver_resume_after_crash(driver, tmp_path):
    D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'terminal': 'ABORT'}, {'crash': True}]
    args = common_args(tmp_path) + campaign_files(tmp_path, ro_rows())
    assert D.main(args) == 130
    assert [(r['run_id'], r['attempt']) for r in attempts_of(tmp_path)] == [(ids[0], 1), (ids[1], 1)]
    script[ids[1]] = [{'terminal': 'ABORT'}, {}]
    assert D.main(args) == 0
    got = [(r['run_id'], r['attempt'], r['reason']) for r in attempts_of(tmp_path)]
    assert got[:3] == [(ids[0], 1, 'ok'), (ids[1], 1, 'abort'), (ids[1], 2, 'ok')]
    assert len(got) == 5
    folders = sorted(os.listdir(tmp_path / 'out' / 'runs' / ids[1]))
    assert folders[:2] == ['attempt_1', 'attempt_2'] and folders[2].startswith('attempt_2_stale')


def test_driver_auth_error_not_counted(driver, tmp_path):
    D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'terminal': 'ABORT'}, {'statuses': ('ok', 'auth_error'), 'cost': 0.5}, {}]
    args = common_args(tmp_path) + campaign_files(tmp_path, ro_rows())
    assert D.main(args) == 5
    assert [(r['run_id'], r['attempt']) for r in attempts_of(tmp_path)] == [(ids[0], 1), (ids[1], 1)]
    cut = [f for f in os.listdir(tmp_path / 'out' / 'runs' / ids[1]) if 'authcut' in f]
    assert len(cut) == 1 and cut[0].startswith('attempt_2_authcut')
    st = C.load_state(str(tmp_path / 'out' / 'campaign_state.json'))
    assert st['cost_total'] == pytest.approx(0.001 + 0.5)            # the cut run's spend still counts
    assert D.main(args) == 0                                          # after topping up
    got = [(r['run_id'], r['attempt'], r['reason']) for r in attempts_of(tmp_path)]
    assert got[1:3] == [(ids[1], 1, 'abort'), (ids[1], 2, 'ok')]


def test_driver_cost_cap(driver, tmp_path):
    D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'cost': 20.0}]
    script[ids[2]] = [{'cost': 15.0}]
    args = common_args(tmp_path) + campaign_files(tmp_path, ro_rows())
    assert D.main(args) == 3
    assert [r['run_id'] for r in attempts_of(tmp_path)] == ids[:3]
    assert D.main(args) == 3                     # checked before the next run too
    assert len(calls) == 3


def test_driver_key_leak_stops(driver, tmp_path):
    D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'leak': True}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, ro_rows())) == 4
    assert len(calls) == 2
    log = (tmp_path / 'out' / 'campaign.log').read_text()
    assert 'orch.log' in log and 'sk-or-v1' not in log


def test_driver_freeze_failure_runs_nothing(driver, tmp_path):
    D, calls, _ = driver
    args = common_args(tmp_path) + campaign_files(tmp_path, ro_rows())
    with open(tmp_path / 'run_order.csv', 'a') as f:
        f.write('1,4,factory_hitech,301,10,B1,\n')
    assert D.main(args) == 6
    assert calls == []
    assert 'sha256' in (tmp_path / 'out' / 'campaign.log').read_text()


def test_driver_unknown_model_fails_before_running(driver, tmp_path):
    D, calls, _ = driver
    assert D.main(common_args(tmp_path) + ['--smoke', '--models', 'no-such-model']) == 2
    assert calls == []


def test_driver_cost_uses_run_total_when_raw_files_miss_calls(driver, tmp_path):
    D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'cost': 0.001, 'cost_total': 0.05}]     # late billed replies: no raw file
    script[ids[2]] = [{'cost': 0.2, 'cost_total': 0.1}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, ro_rows())) == 0
    cost = {r['run_id']: float(r['cost']) for r in attempts_of(tmp_path)}
    assert cost[ids[1]] == pytest.approx(0.05) and cost[ids[2]] == pytest.approx(0.2)
    st = C.load_state(str(tmp_path / 'out' / 'campaign_state.json'))
    assert st['cost_total'] == pytest.approx(0.25)


def test_driver_metrics_error_stops(driver, tmp_path, monkeypatch):
    D, calls, _ = driver
    monkeypatch.setattr(D, 'load_compute_run', lambda: boom)
    ids = [C.run_id_for(r) for r in ro_rows()]
    args = common_args(tmp_path) + campaign_files(tmp_path, ro_rows())
    assert D.main(args) == 7
    assert len(calls) == 1
    assert attempts_of(tmp_path) == []
    log = (tmp_path / 'out' / 'campaign.log').read_text()
    assert 'KeyError' in log and 'event pattern x' in log
    folders = os.listdir(tmp_path / 'out' / 'runs' / ids[0])
    assert len(folders) == 1 and folders[0].startswith('attempt_1_metricserr')


# ----------------------------------------------------------------- final review Important #5
def test_driver_config_or_scene_copy_fails_freeze(driver, tmp_path):
    D, calls, _ = driver
    files = campaign_files(tmp_path, ro_rows())
    copy = tmp_path / 'stage5_copy.yaml'
    copy.write_bytes(open(os.path.join(STAGE5_PKG, 'config', 'stage5.yaml'), 'rb').read())
    args = common_args(tmp_path)
    args[args.index('--config') + 1] = str(copy)
    assert D.main(args + files) == 6
    assert calls == []
    assert 'stage5_yaml: the file the driver reads is not the frozen file' in \
        (tmp_path / 'out' / 'campaign.log').read_text()
    scenes = tmp_path / 'scenes_copy'
    for sc in ('factory_hitech', 'farm_nonmuang'):
        (scenes / sc).mkdir(parents=True)
        for fn in ('scene.yaml', 'objects.json'):
            (scenes / sc / fn).write_bytes(open(os.path.join(REPO, 'realmap', 'scenes', sc, fn), 'rb').read())
    args = common_args(tmp_path)
    args[args.index('--scene-root') + 1] = str(scenes)
    assert D.main(args + files) == 6
    assert calls == []


def test_driver_prompt_hash_mismatch_stops(driver, tmp_path):
    D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'prompt_hash': '0123456789ab'}, {}]
    args = common_args(tmp_path) + campaign_files(tmp_path, ro_rows())
    assert D.main(args) == 6
    assert [(r['run_id'], r['attempt']) for r in attempts_of(tmp_path)] == [(ids[0], 1)]
    cut = os.listdir(tmp_path / 'out' / 'runs' / ids[1])
    assert len(cut) == 1 and cut[0].startswith('attempt_1_hashcut')
    log = (tmp_path / 'out' / 'campaign.log').read_text()
    assert 'prompt_hash' in log and '0123456789ab' in log
    assert D.main(args) == 0                                  # cause fixed: the run is redone as attempt 1
    got = [(r['run_id'], r['attempt'], r['reason']) for r in attempts_of(tmp_path)]
    assert got[1] == (ids[1], 1, 'ok')
