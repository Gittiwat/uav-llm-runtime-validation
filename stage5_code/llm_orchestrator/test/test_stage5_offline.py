"""Offline checks for the Stage 5 changes (no ROS, no network, no API key).

Run from the package root (the folder with setup.py):
    python3 test/test_stage5_offline.py
Every check prints PASS or raises AssertionError.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'test'))

import yaml  # noqa: E402

from llm_orchestrator import prompts as PR  # noqa: E402
from llm_orchestrator import scenario as SC  # noqa: E402
from llm_orchestrator.allocator_llm import SYSTEM_PROMPT, LLMAllocator  # noqa: E402
from llm_orchestrator.llm_client import LLMClient  # noqa: E402

CFG = os.path.join(ROOT, 'config')


def ok(name):
    print('PASS', name)


def test_prompts():
    assert PR.prompt_hash(SYSTEM_PROMPT) == '83c771cd691b', 'P0 hash changed'
    PR.check_examples()
    hashes = {PR.prompt_hash(v) for v in PR.VARIANTS.values()}
    assert len(hashes) == 5 and '83c771cd691b' not in hashes
    drones = [{'id': 0, 'x': -20.0, 'y': -9.0, 'max_range': 12.3},
              {'id': 1, 'x': -20.0, 'y': -7.0}]
    targets = [{'id': 3, 'x': 1.5, 'y': 2.25, 'priority': 1, 'deadline': 33.0},
               {'id': 4, 'x': -11.0, 'y': -6.0, 'priority': 0, 'deadline': None}]
    fb = {'x_min': -15.0, 'x_max': 15.0, 'y_min': -15.0, 'y_max': 15.0}
    a = LLMAllocator('m', 'u', None, 50.0, fb)
    p0 = a._build_user_prompt(drones, targets)
    for v in ('P1', 'P2', 'P3', 'P4'):
        assert PR.build_user_prompt(v, drones, targets, fb, 50.0) == p0, v
    p5 = PR.build_user_prompt('P5', drones, targets, fb, 50.0)
    st = json.loads(p5.split('\n')[1])
    assert len(st['distances_m']) == 4 and st['distances_m'][0]['distance'] == round(((-20 - 1.5) ** 2 + (-9 - 2.25) ** 2) ** 0.5, 2)
    ok('prompts: P0 hash unchanged, P3 examples verified, P1-P4 user prompt == P0, P5 table')


class _Resp:
    def __init__(self, data):
        self._d = data
        self.status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


def test_client_request_body():
    import llm_orchestrator.llm_client as LC
    sent = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append(json)
        return _Resp({'id': 'gen-1', 'model': 'x/served', 'provider': 'ProvA',
                      'choices': [{'finish_reason': 'stop',
                                   'message': {'content': '```json\n{"assignments": []}\n```'}}],
                      'usage': {'prompt_tokens': 10, 'completion_tokens': 5,
                                'total_tokens': 15, 'cost': 1e-5,
                                'completion_tokens_details': {'reasoning_tokens': 0}}})
    LC.requests.post = fake_post
    # Stage 4 default request (requests transport)
    c = LLMClient('https://openrouter.ai/api/v1', 'k', 'deepseek/deepseek-chat')
    c._client = None
    data, info = c.complete_json('S', 'U', 25.0)
    stage4_body = {'model': 'deepseek/deepseek-chat',
                   'messages': [{'role': 'system', 'content': 'S'},
                                {'role': 'user', 'content': 'U'}],
                   'response_format': {'type': 'json_object'},
                   'temperature': 0.0, 'usage': {'include': True}}
    assert sent[-1] == stage4_body, sent[-1]
    assert info['served_provider'] == 'ProvA' and info['served_model'] == 'x/served'
    assert info['reasoning_tokens'] == 0 and info['total_tokens'] == 15
    # Stage 5 profile adds provider + reasoning, nothing else
    c = LLMClient('https://openrouter.ai/api/v1', 'k', 'openai/gpt-oss-120b',
                  provider={'require_parameters': True},
                  reasoning={'effort': 'low'})
    c._client = None
    c.complete_json('S', 'U', 25.0)
    extra = {k: v for k, v in sent[-1].items() if k not in stage4_body}
    assert extra == {'provider': {'require_parameters': True},
                     'reasoning': {'effort': 'low'}}, extra
    assert sent[-1]['temperature'] == 0.0
    # parse failure carries usage
    LC.requests.post = lambda *a, **k: _Resp(
        {'choices': [{'message': {'content': 'sorry, no'}}],
         'usage': {'total_tokens': 7}})
    try:
        c.complete_json('S', 'U', 25.0)
        raise AssertionError('expected LLMParseError')
    except LC.LLMParseError as e:
        assert e.info['total_tokens'] == 7 and e.info['raw'] == 'sorry, no'
    # A1: transient 429 is retried inside the deadline, attempts are logged
    seq = [429, 200]

    class _R429(_Resp):
        def __init__(self, code):
            super().__init__({'choices': [{'finish_reason': 'stop',
                                           'message': {'content': '{"assignments": []}'}}],
                              'usage': {'total_tokens': 3}})
            self.status_code = code
    LC.requests.post = lambda *a, **k: _R429(seq.pop(0))
    real_sleep = LC.time.sleep
    LC.time.sleep = lambda s: None
    data, info = c.complete_json('S', 'U', 25.0)
    assert info['attempts'] == 2, info
    # A1: 402 -> LLMAuthError (campaign must stop)
    LC.requests.post = lambda *a, **k: _R429(402)
    try:
        c.complete_json('S', 'U', 25.0)
        raise AssertionError('expected LLMAuthError')
    except LC.LLMAuthError:
        pass
    # A1: a reply after the wall-clock deadline is a timeout
    import time as _t
    real_mono = _t.monotonic
    clock = {'t': 0.0}
    LC.time.monotonic = lambda: clock['t']

    def slow_post(*a, **k):
        clock['t'] += 30.0
        return _R429(200)
    LC.requests.post = slow_post
    try:
        c.complete_json('S', 'U', 25.0)
        raise AssertionError('expected LLMTimeout')
    except LC.LLMTimeout as e:
        assert 'late' in str(e)
    LC.time.monotonic = real_mono
    LC.time.sleep = real_sleep
    # A1: max_tokens is sent when set; temperature None is omitted
    c2 = LLMClient('https://openrouter.ai/api/v1', 'k', 'm', temperature=None, max_tokens=99)
    c2._client = None
    LC.requests.post = fake_post
    c2.complete_json('S', 'U', 25.0)
    assert sent[-1]['max_tokens'] == 99 and 'temperature' not in sent[-1]
    if LC._HAVE_OPENAI:
        c3 = LLMClient('https://openrouter.ai/api/v1', 'k', 'm')
        assert c3._client.max_retries == 0, c3._client.max_retries
    ok('client: default body == Stage 4 body; profile adds only provider/reasoning; '
       'served model/provider and reasoning tokens read; parse error keeps usage; '
       'A1 transient retry inside deadline, 402 -> auth error, late reply -> timeout, '
       'max_tokens sent, SDK max_retries=0' + ('' if LC._HAVE_OPENAI else ' (openai SDK not installed here, SDK check skipped)'))


def test_allocator_statuses():
    from sim_harness import make_fake_client
    import llm_orchestrator.allocator_llm as AL
    from llm_orchestrator.llm_client import LLMParseError
    drones = [{'id': 0, 'x': 0.0, 'y': 0.0}, {'id': 1, 'x': 1.0, 'y': 0.0}]
    targets = [{'id': 0, 'x': 3.0, 'y': 0.0}, {'id': 1, 'x': 0.0, 'y': 3.0}]
    cycle = ['ok', 'parse', 'shape', 'timeout', 'error', 'auth']
    for safety in (True, False):
        AL.LLMClient = make_fake_client(cycle, LLMParseError)
        a = AL.LLMAllocator('m', 'u', 'key', 50.0, None, safety_enabled=safety,
                            prompt_variant='P2')
        seen = []
        for _ in cycle:
            res = a.allocate(drones, targets)
            seen.append((a.last_call['status'], bool(a.last_meta['used_fallback']), len(res)))
        assert [s[0] for s in seen] == ['ok', 'parse_fail', 'shape_fail', 'timeout',
                                        'llm_error', 'auth_error'], seen
        assert [s[1] for s in seen] == [False, True, True, True, True, True], seen
        assert a.n_auth_errors == 1
        assert a.last_snapshot['drones'][0]['id'] == 0
        assert all(s[2] == 2 for s in seen), seen     # every path still assigns
        assert (a.n_llm_calls, a.n_parse_fail, a.n_shape_fail, a.n_timeouts,
                a.n_llm_errors) == (3, 1, 1, 1, 1)
        assert a.tokens_total == 3 * 340              # ok + parse + shape billed
        assert a.prompt_hash == PR.prompt_hash(PR.VARIANTS['P2'])
    ok('allocator: statuses ok/parse/shape/timeout/error/auth counted, all fall back as in Stage 4, snapshot kept')


def test_plans_and_config():
    c3 = SC.load_config(os.path.join(CFG, 'stage3.yaml'))
    c4 = SC.load_config(os.path.join(CFG, 'stage4.yaml'))
    c5 = SC.load_config(os.path.join(CFG, 'stage5.yaml'))
    n = 0
    for cond in ('B1', 'Proposed', 'B2'):
        for seed in range(1, 21):
            for sc in ('S0', 'S1', 'S2', 'S3'):
                assert SC.build_run_plan(seed, sc, cond, c3) == SC.build_run_plan(seed, sc, cond, c5)
                n += 1
        for seed in range(1, 71):
            assert SC.build_run_plan(seed, 'S4', cond, c4) == SC.build_run_plan(seed, 'S4', cond, c5)
            n += 1
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import run_campaign as RC
    prof = RC.load_llm_profile(c5, 'gpt-oss-120b', 'P5')
    assert prof['model'] == 'openai/gpt-oss-120b' and prof['reasoning'] == {'effort': 'low'}
    assert RC.run_tag('B1', 'S4', 3, prof) == 'B1_S4_seed3'
    assert RC.run_tag('B2', 'S4', 3, prof) == 'B2_S4_seed3__gpt-oss-120b__P5'
    assert RC.run_tag('B2', 'S4', 3, None) == 'B2_S4_seed3'
    for slug, p in c5['llm_profiles'].items():
        assert p['temperature'] == 0.0 and p['provider']['require_parameters'] is True, slug
        assert p['max_tokens'] >= 2048, slug
    for slug, p in c5['llm_profiles_reasoning'].items():
        assert p['temperature'] is None and p['reasoning']['effort'] != 'none', slug
    assert set(c5['replay']['main_profiles']) <= set(c5['llm_profiles'])
    c4b = dict(c4)
    c5b = {k: v for k, v in c5.items() if k not in ('llm_profiles', 'llm_profiles_reasoning', 'replay')}
    assert c4b == c5b, 'stage5.yaml differs from stage4.yaml outside the LLM/replay blocks'
    ok(f'plans: {n} plans identical (S0-S3 vs Stage 3 seeds 1-20, S4 vs Stage 4 seeds 1-70); '
       'profiles and run ids')


def test_fake_missions():
    """Full offline missions on the new code: every prompt variant and the
    failure cycle; metrics must count statuses from PROPOSAL rows."""
    from llm_orchestrator import metrics as M
    c5 = SC.load_config(os.path.join(CFG, 'stage5.yaml'))
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    for variant, cycle in [(v, '') for v in PR.ALL_VARIANTS] + [('P0', 'parse,error,timeout,shape,ok')]:
        for cond in ('Proposed', 'B2'):
            plan = SC.build_run_plan(2, 'S4', cond, c5, run_id=f'x_{variant}')
            plan['llm'] = {'model': 'fake/model', 'prompt_variant': variant,
                           'temperature': 0.0, 'provider': None, 'reasoning': None,
                           'slug': 'fake'}
            d = os.path.join(tmp, f'{cond}_{variant}_{bool(cycle)}')
            os.makedirs(d)
            pp = os.path.join(d, 'plan.json')
            json.dump(plan, open(pp, 'w'))
            ev = os.path.join(d, 'events.csv')
            subprocess.run([sys.executable, os.path.join(ROOT, 'test', 'sim_harness.py'),
                            ROOT, pp, ev, 'greedy', cycle], check=True, capture_output=True)
            row = M.compute_run(ev, None, c5)
            rows = list(csv.DictReader(open(ev)))
            hashes = {r['prompt_hash'] for r in rows}
            want = '83c771cd691b' if variant == 'P0' else PR.prompt_hash(PR.VARIANTS[variant])
            assert hashes == {want}, (variant, hashes)
            assert row['prompt_variant'] == variant and row['llm_model'] == 'fake/model'
            assert row['success'] == 1, (variant, cond)
            n_status = sum(row[k] for k in ('n_calls_ok', 'n_parse_fail', 'n_shape_fail',
                                             'n_timeouts', 'n_llm_errors'))
            assert n_status == row['n_proposals'], row
            if cycle:
                assert row['n_parse_fail'] >= 1 and row['n_llm_errors'] >= 1, row
            raws = os.listdir(os.path.join(d, 'raw_llm'))
            r0 = json.load(open(os.path.join(d, 'raw_llm', raws[0])))
            assert r0['prompt_variant'] == variant and r0['prompt_hash'] == want
            if variant == 'P5':
                assert 'distances_m' in r0['prompt']
    ok('missions: P0-P5 x Proposed/B2 and failure cycle complete; prompt_hash per variant; '
       'status counts sum to PROPOSAL rows; raw logs carry variant/hash')


def test_violation_decomposition():
    """A1: executed range violations split into (a) LLM error, (b) async
    staleness, (c) stale fallback. Fake LLM + simulated latency (40 ticks = 8 s):
    a cap-ignoring LLM gives only (a); a cap-respecting LLM with latency gives
    only (b); timeouts that force fallback give only (c); Proposed gives 0."""
    from llm_orchestrator import metrics as M
    c5 = SC.load_config(os.path.join(CFG, 'stage5.yaml'))
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    cases = [('B2', 'greedy', 0, ''), ('B2', 'capaware', 40, ''),
             ('B2', 'capaware', 40, 'slowfail,ok'), ('Proposed', 'greedy', 40, '')]
    res = {}
    for cond, mode, lat, cyc in cases:
        agg = {'exec_viol_llm': 0, 'exec_viol_stale': 0, 'exec_viol_fallback': 0,
               'executed_range_violations': 0}
        for seed in range(1, 11):
            plan = SC.build_run_plan(seed, 'S4', cond, c5, run_id='x')
            plan['llm'] = {'model': 'f/m', 'prompt_variant': 'P0', 'temperature': 0.0,
                           'provider': None, 'reasoning': None, 'max_tokens': None,
                           'slug': 'f'}
            d = os.path.join(tmp, f'{cond}_{mode}_{lat}_{bool(cyc)}_{seed}')
            os.makedirs(d)
            json.dump(plan, open(os.path.join(d, 'plan.json'), 'w'))
            ev = os.path.join(d, 'events.csv')
            subprocess.run([sys.executable, os.path.join(ROOT, 'test', 'sim_harness.py'),
                            ROOT, os.path.join(d, 'plan.json'), ev, mode, cyc],
                           check=True, capture_output=True, timeout=300,
                           env=dict(os.environ, FAKE_LAT_TICKS=str(lat)))
            row = M.compute_run(ev, None, c5)
            for k in agg:
                agg[k] += int(row[k] or 0)
            assert row['exec_viol_llm'] + row['exec_viol_stale'] + row['exec_viol_fallback'] \
                == row['executed_range_violations'], row
        res[(cond, mode, lat, cyc)] = agg
    g = res[('B2', 'greedy', 0, '')]
    s_ = res[('B2', 'capaware', 40, '')]
    f = res[('B2', 'capaware', 40, 'slowfail,ok')]
    p = res[('Proposed', 'greedy', 40, '')]
    assert g['exec_viol_llm'] > 0 and g['exec_viol_stale'] == g['exec_viol_fallback'] == 0, g
    assert s_['exec_viol_stale'] > 0 and s_['exec_viol_llm'] == s_['exec_viol_fallback'] == 0, s_
    assert f['exec_viol_fallback'] > 0 and f['exec_viol_llm'] == 0, f
    assert p['executed_range_violations'] == 0, p
    ok(f'decomposition: cap-ignoring LLM -> (a) only {g}; cap-aware LLM + 8 s latency -> '
       f'(b) only {s_}; timeouts -> (c) {f}; Proposed -> 0')


def test_double_assigned_drone():
    """D6: in B2 (no validator) a proposal that names one drone for two targets
    must not orphan the first target. The overwritten episode is closed
    (EPISODE_END, preempted) and the target is re-planned, so the run completes;
    before D6 every such run waited for the 420 s watchdog."""
    import csv as _csv
    c5 = SC.load_config(os.path.join(CFG, 'stage5.yaml'))
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    n_pre = 0
    for seed in (1, 2, 3):
        plan = SC.build_run_plan(seed, 'S4', 'B2', c5, run_id='x')
        plan['llm'] = {'model': 'f/m', 'prompt_variant': 'P0', 'temperature': 0.0,
                       'provider': None, 'reasoning': None, 'max_tokens': None, 'slug': 'f'}
        d = os.path.join(tmp, f'dup{seed}')
        os.makedirs(d)
        json.dump(plan, open(os.path.join(d, 'plan.json'), 'w'))
        ev = os.path.join(d, 'events.csv')
        subprocess.run([sys.executable, os.path.join(ROOT, 'test', 'sim_harness.py'),
                        ROOT, os.path.join(d, 'plan.json'), ev, 'dupdrone', ''],
                       check=True, capture_output=True, timeout=300)
        rows = list(_csv.DictReader(open(ev)))
        term = [r['event_type'] for r in rows if r['event_type'] in ('COMPLETE', 'ABORT')]
        assert term[-1] == 'COMPLETE', (seed, term)
        n_pre += sum(1 for r in rows if r['event_type'] == 'EPISODE_END'
                     and 'preempted' in (r['extra'] or ''))
    assert n_pre >= 3, n_pre
    ok(f'double-assigned drone (B2): 3/3 runs complete, {n_pre} preempted episodes closed (D6)')


def test_metrics_on_stage4_logs():
    """Recompute metrics for real Stage 4 logs: Stage 4 columns must equal the
    Stage 4 run_summary, Stage 5 columns must be blank."""
    from llm_orchestrator import metrics as M
    root = os.environ.get('STAGE4_RUNS')
    if not root or not os.path.isdir(root):
        print('SKIP metrics regression (set STAGE4_RUNS to runs_s4_full)')
        return
    c4 = SC.load_config(os.path.join(CFG, 'stage4.yaml'))
    summ = {r['run_id']: r for r in csv.DictReader(open(os.path.join(root, 'run_summary.csv')))}
    att = list(csv.DictReader(open(os.path.join(root, 'attempts_log.csv'))))
    final = {}
    for a in att:
        final[(a['scenario'], a['seed'], a['condition'])] = a['rundir']
    skip = {'spl', 'ell_fallback_count', 'attempt_used', 'n_attempts',
            'success_first_attempt', 'success_with_retry', 'retry_reasons',
            'planner_crash_flag'}
    n = 0
    for (sc, seed, cond), rd in final.items():
        ev = os.path.join(root, os.path.basename(rd), 'events.csv')
        row = M.compute_run(ev, None, c4)
        ref = summ[row['run_id']]
        for k, v in ref.items():
            if k in skip or k not in row:
                continue
            assert str(row[k]) == v, (row['run_id'], k, row[k], v)
        for k in ('llm_model', 'prompt_variant', 'n_calls_ok', 'n_parse_fail'):
            assert row[k] == '', (k, row[k])
        n += 1
    ok(f'metrics: {n} Stage 4 runs reproduce run_summary (SPL excluded, needs obstacles); '
       'Stage 5 columns blank')


if __name__ == '__main__':
    test_prompts()
    test_client_request_body()
    test_allocator_statuses()
    test_plans_and_config()
    test_fake_missions()
    test_violation_decomposition()
    test_double_assigned_drone()
    test_metrics_on_stage4_logs()
    print('ALL OFFLINE CHECKS PASSED')
