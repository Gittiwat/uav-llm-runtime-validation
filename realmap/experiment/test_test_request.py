"""test_request.py (design v5 section 3.8): the out-of-campaign test request. No network: the
allocator (or the client inside the real Stage 5 allocator) is a fake."""
import json
import os
import sys
import types

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import exp_plan  # noqa: E402
import test_request as T  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
STAGE5_PKG = os.path.join(REPO, 'stage5_code', 'llm_orchestrator')
CONFIG = os.path.join(STAGE5_PKG, 'config', 'stage5.yaml')
SCENES = os.path.join(REPO, 'realmap', 'scenes')
FAKE_KEY = 'test-placeholder-not-a-key'
M1, M2 = 'gpt-4.1-mini', 'deepseek-chat'


class FakeAlloc:
    """Mimics what test_request reads from LLMAllocator: allocate(), last_call, cost_total."""

    def __init__(self, script, seen):
        self.script, self.seen = list(script), seen
        self.cost_total = 0.0
        self.last_call = {}
        self.prompt_hash = '83c771cd691b'

    def allocate(self, drones, targets):
        self.seen.append((len(drones), len(targets)))
        st, lat, cost = self.script.pop(0)
        self.last_call = {'status': st, 'latency': lat, 'served_provider': 'OpenAI'}
        if st == 'llm_error':
            self.last_call['error'] = f'LLMTransportError: HTTP 503: body with {FAKE_KEY} after 3 attempt(s)'
        self.cost_total += cost
        return []


def backend(scripts, seen=None, drained=None):
    seen = [] if seen is None else seen
    keys = []

    def make(profile, plan, api_key):
        keys.append(api_key)
        return FakeAlloc(scripts[profile['slug']], seen)
    drains = list(drained or [])

    def drain():
        return drains.pop(0) if drains else ([], 0)
    return {'make_allocator': make, 'drain': drain, 'read_key': lambda: FAKE_KEY, 'keys': keys,
            'seen': seen, 'sleep': lambda s: None}


def args(tmp_path, *models):
    return ['--models', *models, '--out', str(tmp_path / 'out'), '--config', CONFIG, '--scene-root', SCENES]


def state(tmp_path):
    return C.load_state(str(tmp_path / 'out' / 'campaign_state.json'))


def log(tmp_path):
    return (tmp_path / 'out' / 'campaign.log').read_text()


def test_two_replies_in_a_row_pass(tmp_path, capsys):
    b = backend({M1: [('ok', 3.0, 0.01), ('parse_fail', 4.0, 0.02)],
                 M2: [('shape_fail', 5.0, 0.0), ('ok', 24.9, 0.0)]})
    assert T.main(args(tmp_path, M1, M2), backend=b) == 0
    assert b['seen'] == [(3, 15)] * 4
    st = state(tmp_path)
    assert st['cost_total'] == pytest.approx(0.03)
    assert all(k.startswith('test_request/') for k in st['runs'])
    text = log(tmp_path)
    assert f'test_request {M1} request 1/2: ok' in text and f'test_request {M1}: PASS' in text
    assert f'test_request {M2}: PASS' in text
    assert not (tmp_path / 'out' / 'attempts.csv').exists() and not (tmp_path / 'out' / 'runs').exists()


@pytest.mark.parametrize('script,n_sent', [
    ([('timeout', 25.0, 0.0)], 1),                         # no reply: fail at once
    ([('llm_error', 1.0, 0.0)], 1),
    ([('ok', 2.0, 0.0), ('timeout', 25.0, 0.0)], 2),        # reply, then none: not 2 in a row
    ([('ok', 25.5, 0.0)], 1),                               # a reply after 25 s does not count
])
def test_model_without_two_replies_in_a_row_fails(tmp_path, script, n_sent):
    b = backend({M1: script, M2: [('ok', 1.0, 0.0), ('ok', 1.0, 0.0)]})
    assert T.main(args(tmp_path, M1, M2), backend=b) == 1
    assert len(b['seen']) == n_sent + 2                     # the other model is still checked
    text = log(tmp_path)
    assert f'test_request {M1}: FAIL' in text and f'test_request {M2}: PASS' in text


def test_single_model_exit_code_is_that_models_result(tmp_path):
    assert T.main(args(tmp_path, M1), backend=backend({M1: [('ok', 1.0, 0.0)] * 2})) == 0
    assert T.main(args(tmp_path, M1), backend=backend({M1: [('timeout', 25.0, 0.0)]})) == 1


def test_cost_cap_checked_before_each_request(tmp_path):
    os.makedirs(tmp_path / 'out')
    st = {'cost_total': 0.0, 'updated_at': '', 'runs': {'runs/x/attempt_1': 34.99}}
    C.save_state(str(tmp_path / 'out' / 'campaign_state.json'), st)
    b = backend({M1: [('ok', 1.0, 0.02), ('ok', 1.0, 0.02)]})
    assert T.main(args(tmp_path, M1), backend=b) == T.EXIT_COST == 3
    assert len(b['seen']) == 1                              # the second request is not sent
    assert state(tmp_path)['cost_total'] == pytest.approx(35.01)
    b2 = backend({M1: [('ok', 1.0, 0.0)] * 2})
    assert T.main(args(tmp_path, M1), backend=b2) == 3 and b2['seen'] == []


def test_auth_error_stops(tmp_path):
    b = backend({M1: [('auth_error', 1.0, 0.0)], M2: [('ok', 1.0, 0.0)] * 2})
    assert T.main(args(tmp_path, M1, M2), backend=b) == T.EXIT_AUTH == 5
    assert len(b['seen']) == 1


def test_late_costs_of_abandoned_requests_are_added(tmp_path):
    b = backend({M1: [('timeout', 25.0, 0.0)]},
                drained=[([], 1), ([{'cost': 0.004, 'model': 'x'}], 0)])
    assert T.main(args(tmp_path, M1), backend=b) == 1
    assert state(tmp_path)['cost_total'] == pytest.approx(0.004)
    assert 'late cost' in log(tmp_path)


def test_key_is_never_printed_or_written(tmp_path, capsys):
    b = backend({M1: [('llm_error', 1.0, 0.0)]})
    T.main(args(tmp_path, M1), backend=b)
    assert b['keys'] == [FAKE_KEY]                          # given to the client only
    assert FAKE_KEY not in capsys.readouterr().out
    assert FAKE_KEY not in log(tmp_path)
    assert FAKE_KEY not in (tmp_path / 'out' / 'campaign_state.json').read_text()
    assert 'HTTP 503' in log(tmp_path) or '503' in log(tmp_path)


def test_unknown_model_is_a_usage_error(tmp_path):
    assert T.main(args(tmp_path, 'no-such-model'), backend=backend({})) == 2


def test_start_state_is_the_smoke_start_state():
    with open(os.path.join(SCENES, 'factory_hitech', 'scene.yaml')) as f:
        scene = yaml.safe_load(f)
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    plan = T.request_plan(scene, cfg, M1)
    smoke = exp_plan.build_plan(scene, C.SMOKE_SCENE, C.SMOKE_N, C.SMOKE_SEEDS[0], C.SMOKE_COND,
                                llm=T.D.load_llm_profile(cfg, M1))
    assert plan == smoke and plan['run_id'] == f'Proposed_RM6_factory_hitech_T15_s901__{M1}'
    idle, avail = T.start_state(plan, scene)
    assert idle == [{'id': i, 'x': float(s['x']), 'y': float(s['y']), 'max_range': 666.7}
                    for i, s in enumerate(scene['starts'][:3])]
    assert avail == [{'id': t['id'], 'x': t['x'], 'y': t['y'], 'priority': 0, 'deadline': None}
                     for t in smoke['targets']]
    assert len(avail) == 15


# ----------------------------------------------------------------- the real Stage 5 allocator, fake client
@pytest.fixture
def real_alloc(monkeypatch):
    """LLMAllocator from this repository's Stage 5 snapshot. allocator_base, allocator_hungarian
    and safety are not in the snapshot; minimal stand-ins are put in their place (the prompt and
    call-status code under test is allocator_llm's own)."""
    if STAGE5_PKG not in sys.path:
        monkeypatch.syspath_prepend(STAGE5_PKG)
    base = types.ModuleType('llm_orchestrator.allocator_base')
    base.AllocatorBase = object
    hung = types.ModuleType('llm_orchestrator.allocator_hungarian')

    class H:
        def __init__(self, *a, **k):
            pass

        def allocate(self, drones, targets):
            return []
    hung.HungarianAllocator = H
    safety = types.ModuleType('llm_orchestrator.safety')
    safety.validate_assignments = lambda *a, **k: (True, [])
    for name, mod in (('allocator_base', base), ('allocator_hungarian', hung), ('safety', safety)):
        if f'llm_orchestrator.{name}' not in sys.modules:
            monkeypatch.setitem(sys.modules, f'llm_orchestrator.{name}', mod)
    import importlib

    def forget():                     # a fresh import each time: drop the module and the package attribute
        sys.modules.pop('llm_orchestrator.allocator_llm', None)
        pkg = sys.modules.get('llm_orchestrator')
        if pkg is not None and hasattr(pkg, 'allocator_llm'):
            delattr(pkg, 'allocator_llm')
    forget()
    allocator_llm = importlib.import_module('llm_orchestrator.allocator_llm')
    llm_client = importlib.import_module('llm_orchestrator.llm_client')
    yield allocator_llm, llm_client
    forget()


def test_real_allocator_builds_the_orchestrator_prompt_and_statuses(tmp_path, real_alloc):
    AL, LC = real_alloc
    sent = []

    class Client:
        transport = 'fake'

        def __init__(self, outcomes):
            self.outcomes = list(outcomes)

        def complete_json(self, system, user, timeout):
            sent.append((system, user, timeout))
            o = self.outcomes.pop(0)
            if isinstance(o, Exception):
                raise o
            return o, {'cost': 0.001, 'total_tokens': 10, 'served_provider': 'OpenAI'}

    def make(profile, plan, api_key):
        a = T.make_allocator(profile, plan, None)            # real LLMAllocator, no client
        assert isinstance(a, AL.LLMAllocator)
        a.client = Client(outcomes[profile['slug']])
        return a
    outcomes = {M1: [{'assignments': [{'drone_id': 0, 'target_id': 0}], 'rationale': ''},
                     LC.LLMParseError('unparseable json: x', {'cost': 0.002, 'raw': 'x'})],
                M2: [LC.LLMTransportError('HTTP 503 after 3 attempt(s)')]}
    b = {'make_allocator': make, 'drain': lambda: ([], 0), 'read_key': lambda: FAKE_KEY, 'sleep': lambda s: None}
    assert T.main(args(tmp_path, M1, M2), backend=b) == 1
    system, user, timeout = sent[0]
    assert system == AL.SYSTEM_PROMPT and timeout == C.LLM_TIMEOUT_S == 25.0
    assert AL.PR.prompt_hash(system) == '83c771cd691b'
    state_json = json.loads(user.split('\n')[1])
    assert len(state_json['drones']) == 3 and len(state_json['targets']) == 15
    assert all(d['max_range'] == 666.7 and d['idle'] for d in state_json['drones'])
    assert state_json['max_range'] == 666.7
    text = log(tmp_path)
    assert f'test_request {M1} request 1/2: ok' in text and f'test_request {M1} request 2/2: parse_fail' in text
    assert f'test_request {M1}: PASS' in text
    assert f'test_request {M2} request 1/2: llm_error' in text and f'test_request {M2}: FAIL' in text
    assert 'prompt_hash 83c771cd691b' in text
    assert 'transport fake' in text            # review M-4: shows 'openai-sdk' or 'requests' on the VM
    assert state(tmp_path)['cost_total'] == pytest.approx(0.003)
