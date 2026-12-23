"""Design v5 LLM-outage rule (sections 3.7, 3.8, 10): error classification, cut decisions, the
three in-memory counters, cut_attempts.csv / stops.csv, and the driver paths (no ROS, no network)."""
import csv
import os
import signal
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
from test_campaign_lib import (FAKE_KEY, attempts_of, campaign_files, cfg, common_args,  # noqa: E402,F401
                               driver, jload, metrics, write_events)

# ----------------------------------------------------------------- error strings
# Every form the Stage 5 client and allocator can write into PROPOSAL extra.call.error
# (allocator_llm.py: f'{type(exc).__name__}: {exc}'[:300]; llm_client.py messages).
ERROR_TABLE = [
    # transient after the retries inside the deadline: LLMTransportError(f'{_Transient} after N attempt(s)')
    ("LLMTransportError: connection: Connection error. after 3 attempt(s)", 'transient', ['conn']),
    ("LLMTransportError: connection: HTTPSConnectionPool(host='openrouter.ai', port=443): Max retries "
     "exceeded with url: /api/v1/chat/completions after 1 attempt(s)", 'transient', ['conn']),
    ("LLMTransportError: HTTP 408: Error code: 408 - {'error': {'message': 'timeout'}} after 3 attempt(s)",
     'transient', [408]),
    ("LLMTransportError: HTTP 409: Error code: 409 - {} after 2 attempt(s)", 'transient', [409]),
    ("LLMTransportError: HTTP 429: Error code: 429 - {'error': {'message': 'Rate limit exceeded'}} after 3 "
     "attempt(s)", 'transient', [429]),
    ("LLMTransportError: HTTP 429 after 3 attempt(s)", 'transient', [429]),          # requests transport
    ("LLMTransportError: HTTP 500 after 3 attempt(s)", 'transient', [500]),
    ("LLMTransportError: HTTP 502: Error code: 502 - {'error': {'message': 'Bad gateway'}} after 2 attempt(s)",
     'transient', [502]),
    ("LLMTransportError: HTTP 503 after 1 attempt(s)", 'transient', [503]),
    ("LLMTransportError: HTTP 504: Error code: 504 - gateway timeout after 3 attempt(s)", 'transient', [504]),
    ("LLMTransportError: provider error in HTTP 200 body: None after 3 attempt(s)", 'transient', [200]),
    ("LLMTransportError: provider error in HTTP 200 body: {'message': 'Upstream error', 'code': 502} after 3 "
     "attempt(s)", 'transient', [200]),
    # other 5xx: not retried by the client (not in TRANSIENT_STATUS) but transient by the design (5xx)
    ("LLMTransportError: HTTP 520: Error code: 520 - unknown", 'transient', [520]),
    ("HTTPError: 501 Server Error: Not Implemented for url: https://openrouter.ai/api/v1/chat/completions",
     'transient', [501]),
    # a long SDK body cut at 300 characters: the suffix is gone, the prefix still decides
    ("LLMTransportError: HTTP 503: Error code: 503 - " + 'x' * 400, 'transient', [503]),
    # other HTTP 4xx (not 401/402/403/408/409/429): stop at once
    ("LLMTransportError: HTTP 400: Error code: 400 - {'error': {'message': 'Provider returned error'}}",
     'http4xx', [400]),
    ("LLMTransportError: HTTP 404: Error code: 404 - {'error': {'message': 'No endpoints found'}}",
     'http4xx', [404]),
    ("LLMTransportError: HTTP 413: Error code: 413 - payload too large", 'http4xx', [413]),
    ("LLMTransportError: HTTP 422: Error code: 422 - unprocessable", 'http4xx', [422]),
    ("HTTPError: 400 Client Error: Bad Request for url: https://openrouter.ai/api/v1/chat/completions",
     'http4xx', [400]),
    ("HTTPError: 404 Client Error: Not Found for url: https://openrouter.ai/api/v1/chat/completions",
     'http4xx', [404]),
    # unclassifiable: stop at once
    ("LLMTransportError: HTTP None: Error code: None - weird", 'unknown', []),
    ("LLMTransportError: HTTP 302: Error code: 302 - redirect", 'unknown', [302]),
    ("LLMTransportError: HTTP 401: Error code: 401 - should have been LLMAuthError", 'unknown', [401]),
    ("KeyError: 'message'", 'unknown', []),
    # requests transport only (review M-4): a non-JSON HTTP 200 body (r.json() in _send; content that is
    # not JSON becomes LLMParseError, not llm_error) and a body broken off mid-read (connection failure)
    ("JSONDecodeError: Expecting value: line 1 column 1 (char 0)", 'transient', [200]),
    ("RuntimeError: neither 'openai' nor 'requests' is available", 'unknown', []),
    ("ChunkedEncodingError: ('Connection broken: IncompleteRead(0 bytes read)', IncompleteRead(0 bytes read))",
     'transient', ['conn']),
    ("APIResponseValidationError: Data returned by API invalid for expected schema.", 'unknown', []),
    ("", 'unknown', []),
    (None, 'unknown', []),
]


@pytest.mark.parametrize('text,kind,codes', ERROR_TABLE)
def test_llm_error_kind_table(text, kind, codes):
    assert C.llm_error_kind(text) == (kind, codes)


# ----------------------------------------------------------------- attempt-level decisions
E400 = "LLMTransportError: HTTP 400: Error code: 400 - {'error': {'message': 'bad request'}}"
EUNK = "KeyError: 'message'"
ECONN = "LLMTransportError: connection: Connection error. after 3 attempt(s)"


def attempt(tmp_path, metrics, cfg, cond='Proposed', **ev):
    p = write_events(str(tmp_path / 'events.csv'), cond=cond, **ev)
    row = C.compute_metrics(p, cfg, False, metrics.compute_run)
    return p, row


@pytest.mark.parametrize('ev,want', [
    ({'statuses': ('llm_error', 'llm_error')}, 'outage'),
    ({'statuses': ('llm_error', 'llm_error'), 'terminal': 'ABORT'}, 'outage'),          # outage > abort
    ({'statuses': ('llm_error', 'timeout'), 'errors': (ECONN, None)}, 'outage'),        # timeouts may mix in
    ({'statuses': ('llm_error',), 'errors': ("LLMTransportError: provider error in HTTP 200 body: None "
                                              "after 3 attempt(s)",)}, 'outage'),
    ({'statuses': ('ok', 'llm_error')}, None),                                         # a reply: not an outage
    ({'statuses': ('parse_fail', 'llm_error')}, None),                                 # parse_fail is a reply
    ({'statuses': ('llm_error',), 'errors': (E400,)}, 'http4xx'),
    ({'statuses': ('ok', 'llm_error'), 'errors': (None, E400)}, 'http4xx'),            # even with a reply
    ({'statuses': ('llm_error', 'llm_error'), 'errors': (None, E400)}, 'http4xx'),     # 4xx > outage
    ({'statuses': ('llm_error',), 'errors': (EUNK,)}, 'unclassified'),
    ({'statuses': ('ok', 'llm_error'), 'errors': (None, EUNK)}, 'unclassified'),
    ({'statuses': ('llm_error', 'llm_error'), 'errors': (EUNK, E400)}, 'http4xx'),     # 4xx named first
    ({'statuses': ('parse_fail', 'shape_fail')}, None),                                # parse_fail-only: not cut
    ({'statuses': ('timeout', 'timeout')}, None),                                      # all-timeout: not cut
    ({'statuses': ()}, None),
])
def test_llm_cut_reason(tmp_path, metrics, cfg, ev, want):
    p, row = attempt(tmp_path, metrics, cfg, **ev)
    assert C.llm_cut_reason('Proposed', row, p) == want
    assert C.llm_cut_reason('B2', row, p) == want


def test_llm_cut_reason_needs_a_metrics_row_and_an_llm_condition(tmp_path, metrics, cfg):
    p, row = attempt(tmp_path, metrics, cfg, statuses=('llm_error',), errors=(E400,))
    assert C.llm_cut_reason('Proposed', None, p) is None          # LLM rows checked only with a metrics row
    assert C.llm_cut_reason('B1', row, p) is None
    assert C.llm_cut_reason('B1r', row, p) is None


@pytest.mark.parametrize('cond,ev,want', [
    ('Proposed', {'statuses': ('timeout', 'timeout')}, 'no_reply'),
    ('B2', {'statuses': ('timeout',), 'terminal': 'ABORT'}, 'no_reply'),
    ('Proposed', {'statuses': ('parse_fail',)}, 'reply'),
    ('Proposed', {'statuses': ('shape_fail', 'timeout')}, 'reply'),
    ('B2', {'statuses': ('timeout', 'ok')}, 'reply'),
    ('Proposed', {'statuses': ()}, None),                     # no LLM request
    ('B1', {'statuses': ()}, None),
])
def test_reply_state(tmp_path, metrics, cfg, cond, ev, want):
    _, row = attempt(tmp_path, metrics, cfg, cond='B1' if cond == 'B1' else cond, **ev)
    assert C.reply_state(cond, row) == want


def test_reply_state_without_metrics_row_is_none():
    assert C.reply_state('Proposed', None) is None


def test_llm_calls_counts_and_codes(tmp_path):
    p = write_events(str(tmp_path / 'events.csv'), terminal=None,
                     statuses=('ok', 'timeout', 'llm_error', 'llm_error', 'llm_error', 'auth_error'),
                     errors=(None, None, ECONN, "LLMTransportError: HTTP 429 after 3 attempt(s)", E400, None))
    got = C.llm_calls(p)
    assert got['n_proposals'] == 6 and got['n_llm_errors'] == 3 and got['n_timeouts'] == 1
    assert got['n_replies'] == 1 and got['n_auth_errors'] == 1
    assert got['kinds'] == {'transient': 2, 'http4xx': 1}
    assert got['http_codes'] == '400;401;429;conn'
    assert C.llm_calls(str(tmp_path / 'missing.csv'))['n_proposals'] == 0


# ----------------------------------------------------------------- in-memory counters
def mem(rid, k=1):
    return {'run_id': rid, 'attempt': k}


def test_guard_cross_model_streak_and_resets():
    g = C.OutageGuard()
    assert g.outage_cuts == 0 and g.streak == [] and g.model_streak == {}
    assert not g.would_stop_streak('no_reply')
    assert g.on_recorded('Proposed', 'm1', 'no_reply', mem('a')) is None
    assert g.on_recorded('B1', '', None, mem('b1')) is None                # B1 does not change it
    assert g.on_recorded('B2', 'm1', None, mem('nometrics')) is None       # no metrics row: no change
    assert g.on_recorded('B2', 'm1', 'no_reply', mem('b')) is None
    assert [m['run_id'] for m in g.streak] == ['a', 'b']
    assert g.would_stop_streak('no_reply')
    assert not g.would_stop_streak('reply') and not g.would_stop_streak(None)
    g.on_recorded('Proposed', 'm2', 'reply', mem('c'))
    assert g.streak == [] and not g.would_stop_streak('no_reply')


def test_guard_per_model_streak_reaches_six_after_recording():
    g = C.OutageGuard()
    for i in range(5):
        assert g.on_recorded('Proposed', 'm1', 'no_reply', mem(f'x{i}')) is None
        g.on_recorded('B2', 'm2', 'reply', mem(f'y{i}'))                     # m2 replies: cross resets
        assert g.model_streak['m2'] == []
    assert len(g.model_streak['m1']) == 5 and len(g.streak) == 0
    got = g.on_recorded('B2', 'm1', 'no_reply', mem('x5'))
    assert [m['run_id'] for m in got] == [f'x{i}' for i in range(6)]


def test_guard_per_model_reset_only_by_that_models_reply():
    g = C.OutageGuard()
    g.on_recorded('Proposed', 'm1', 'no_reply', mem('a'))
    g.on_recorded('Proposed', 'm1', 'reply', mem('b'))
    assert g.model_streak['m1'] == []
    g.on_recorded('Proposed', 'm1', 'no_reply', mem('c'))
    g.on_recorded('Proposed', 'm2', 'reply', mem('d'))
    assert [m['run_id'] for m in g.model_streak['m1']] == ['c']


def test_guard_pause_streak():
    g = C.OutageGuard()
    for i in range(1, 7):
        assert g.on_outage_cut() == i and g.pause_allowed()
    assert g.on_outage_cut() == 7 and not g.pause_allowed()             # 7th: stop without pausing
    g2 = C.OutageGuard()
    for _ in range(4):
        g2.on_outage_cut()
    g2.on_recorded('B1', '', None, mem('b1'))                           # B1: no reset
    g2.on_recorded('Proposed', 'm1', 'no_reply', mem('t'))              # recorded, no reply: no reset
    assert g2.outage_cuts == 4
    g2.on_recorded('B2', 'm1', 'reply', mem('r'))                       # reply: reset
    assert g2.outage_cuts == 0


# ----------------------------------------------------------------- driver paths (fake process layer)
import run_stage6 as D  # noqa: E402

M1, M2 = 'gpt-4.1-mini', 'deepseek-chat'
OUTAGE = {'statuses': ('llm_error', 'llm_error')}            # two transient HTTP 503 errors, no reply
TIMEOUTS = {'statuses': ('timeout', 'timeout')}               # no reply, no transport error
E400_BEH = {'statuses': ('ok', 'llm_error'), 'errors': (None, E400)}


@pytest.fixture
def paused(monkeypatch):
    """The pause is recorded, not slept."""
    got = []
    monkeypatch.setattr(D, 'pause', lambda s: got.append(s))
    return got


def rid(row):
    return C.run_id_for(row)


def base_rows():
    """P m1, B2 m1, B1, P m2, B2 m2 in block 1."""
    b = {'scene': 'factory_hitech', 'seed': 301, 'n': 5, 'block': 1}
    return [{**b, 'order': 1, 'cond': 'Proposed', 'model': M1}, {**b, 'order': 2, 'cond': 'B2', 'model': M1},
            {**b, 'order': 3, 'cond': 'B1', 'model': '', 'n': 10},
            {**b, 'order': 4, 'cond': 'Proposed', 'model': M2}, {**b, 'order': 5, 'cond': 'B2', 'model': M2}]


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def out(tmp_path, *p):
    return str(tmp_path.joinpath('out', *p))


def folders(tmp_path, run_id):
    return sorted(os.listdir(out(tmp_path, 'runs', run_id)))


def recorded(tmp_path):
    return [(r['run_id'], r['attempt'], r['reason']) for r in attempts_of(tmp_path)]


def test_driver_outage_cut_not_recorded_and_rerun_with_same_attempt(driver, tmp_path, paused):
    _D, calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [OUTAGE, {}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 0
    got = recorded(tmp_path)
    assert got[0] == (rid(rows[0]), 1, 'ok') and len(got) == 5
    assert [c['run_id'] for c in calls][:2] == [rid(rows[0])] * 2          # rerun before any other run
    f = folders(tmp_path, rid(rows[0]))
    assert f[0] == 'attempt_1' and f[1].startswith('attempt_1_outagecut') and len(f) == 2
    assert paused == [600.0]
    cuts = read_csv(out(tmp_path, 'cut_attempts.csv'))
    assert list(cuts[0]) == C.CUT_COLS and len(cuts) == 1
    c = cuts[0]
    assert {k: c[k] for k in ('run_id', 'block', 'cond', 'model', 'attempt', 'reason', 'n_proposals',
                              'n_llm_errors', 'n_timeouts', 'http_codes', 'wait_index', 'cost')} == {
        'run_id': rid(rows[0]), 'block': '1', 'cond': 'Proposed', 'model': M1, 'attempt': '1',
        'reason': 'outage', 'n_proposals': '2', 'n_llm_errors': '2', 'n_timeouts': '0', 'http_codes': '503',
        'wait_index': '1', 'cost': '0.001'}
    assert c['cut_dir'] == f'runs/{rid(rows[0])}/{f[1]}'
    assert c['started_at'] and c['ended_at'] >= c['started_at']
    log = open(out(tmp_path, 'campaign.log')).read()
    assert 'outage rule: pause 600 s' in log and 'outage cut 1 in a row' in log


def test_driver_outage_with_abort_is_cut_not_recorded_as_abort(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[1])] = [{**OUTAGE, 'terminal': 'ABORT'}, {}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 0
    assert (rid(rows[1]), 1, 'ok') in recorded(tmp_path)
    assert not any(r[0] == rid(rows[1]) and r[2] == 'abort' for r in recorded(tmp_path))
    assert paused == [600.0]


@pytest.mark.parametrize('beh,reason,tag,codes', [
    (E400_BEH, 'http4xx', 'http4xxcut', '400'),
    ({'statuses': ('llm_error',), 'errors': (E400,)}, 'http4xx', 'http4xxcut', '400'),
    ({'statuses': ('llm_error', 'llm_error'), 'errors': (None, EUNK)}, 'unclassified', 'unclasscut', '503'),
])
def test_driver_other_4xx_or_unclassifiable_stops_at_once(driver, tmp_path, paused, beh, reason, tag, codes):
    _D, calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [beh, {}]
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    assert D.main(args) == D.EXIT_HTTP4XX == 11
    assert paused == [] and len(calls) == 1 and recorded(tmp_path) == []
    f = folders(tmp_path, rid(rows[0]))
    assert len(f) == 1 and f[0].startswith(f'attempt_1_{tag}')
    c = read_csv(out(tmp_path, 'cut_attempts.csv'))
    assert [(x['reason'], x['http_codes'], x['wait_index']) for x in c] == [(reason, codes, '')]
    assert D.main(args) == 0                                     # cause fixed: rerun as attempt 1
    assert recorded(tmp_path)[0] == (rid(rows[0]), 1, 'ok')


def test_driver_parse_fail_only_run_is_recorded_not_cut(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [{'statuses': ('parse_fail', 'shape_fail')}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 0
    assert recorded(tmp_path)[0] == (rid(rows[0]), 1, 'all_calls_failed')
    assert read_csv(out(tmp_path, 'cut_attempts.csv')) == [] and paused == []


def test_driver_no_reply_streak_of_three_stops_and_restart_starts_at_zero(driver, tmp_path, paused):
    _D, calls, script = driver
    rows = base_rows()
    for r in (rows[0], rows[1], rows[3], rows[4]):
        script[rid(r)] = [TIMEOUTS]                    # all-timeout runs: recorded, counted, not cut
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    assert D.main(args) == D.EXIT_STREAK == 9
    assert recorded(tmp_path) == [(rid(rows[0]), 1, 'all_calls_failed'), (rid(rows[1]), 1, 'all_calls_failed'),
                                  (rid(rows[2]), 1, 'ok')]                  # the B1 run did not reset it
    f = folders(tmp_path, rid(rows[3]))
    assert len(f) == 1 and f[0].startswith('attempt_1_streakcut')
    cut = read_csv(out(tmp_path, 'cut_attempts.csv'))
    assert [(x['run_id'], x['reason'], x['n_timeouts']) for x in cut] == [(rid(rows[3]), 'no_reply_streak', '2')]
    st = read_csv(out(tmp_path, 'stops.csv'))
    assert list(st[0]) == C.STOP_COLS
    assert [(x['rule'], x['run_id'], x['attempt'], x['recorded'], x['model']) for x in st] == [
        ('no_reply_streak3', rid(rows[0]), '1', '1', M1), ('no_reply_streak3', rid(rows[1]), '1', '1', M1),
        ('no_reply_streak3', rid(rows[3]), '1', '0', M2)]
    assert st[0]['dir'] == f'runs/{rid(rows[0])}/attempt_1' and st[2]['dir'] == cut[0]['cut_dir']
    assert paused == []
    # restart: every counter starts at 0, so the cut run is recorded now (streak 1, then 2)
    assert D.main(args) == 0
    assert recorded(tmp_path)[3:] == [(rid(rows[3]), 1, 'all_calls_failed'), (rid(rows[4]), 1, 'all_calls_failed')]


def test_driver_streak_ignores_no_metrics_attempts_and_cut_attempts(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [TIMEOUTS]                                  # 1
    script[rid(rows[1])] = [{'no_events': True}, TIMEOUTS]             # no metrics row (unchanged), 2
    script[rid(rows[3])] = [OUTAGE, TIMEOUTS]                          # outage cut (unchanged), then 3 -> stop
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 9
    assert recorded(tmp_path) == [(rid(rows[0]), 1, 'all_calls_failed'), (rid(rows[1]), 1, 'no_events'),
                                  (rid(rows[1]), 2, 'all_calls_failed'), (rid(rows[2]), 1, 'ok')]
    f = folders(tmp_path, rid(rows[3]))
    assert len(f) == 2 and f[0].startswith('attempt_1_outagecut') and f[1].startswith('attempt_1_streakcut')
    st = read_csv(out(tmp_path, 'stops.csv'))
    assert [(x['run_id'], x['attempt'], x['recorded']) for x in st] == [
        (rid(rows[0]), '1', '1'), (rid(rows[1]), '2', '1'), (rid(rows[3]), '1', '0')]
    assert paused == [600.0]


def model_rows():
    """m1 and m2 alternate: 6 runs each in block 1."""
    rows = []
    for seed in (301, 302, 303):
        for cond in ('Proposed', 'B2'):
            for m in (M1, M2):
                rows.append({'scene': 'factory_hitech', 'seed': seed, 'n': 5, 'block': 1,
                             'order': len(rows) + 1, 'cond': cond, 'model': m})
    return rows


def test_driver_per_model_streak_of_six_stops_after_recording(driver, tmp_path, paused):
    _D, calls, script = driver
    rows = model_rows()
    for r in rows:
        if r['model'] == M1:
            script[rid(r)] = [TIMEOUTS]
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    assert D.main(args) == D.EXIT_MODEL_STREAK == 10
    got = recorded(tmp_path)
    assert len(got) == 11 and got[-1] == (rid(rows[10]), 1, 'all_calls_failed')     # the 6th is recorded
    st = read_csv(out(tmp_path, 'stops.csv'))
    m1 = [rid(r) for r in rows if r['model'] == M1]
    assert [(x['rule'], x['run_id'], x['recorded']) for x in st] == [('model_no_reply6', r, '1') for r in m1]
    assert read_csv(out(tmp_path, 'cut_attempts.csv')) == []
    assert D.main(args) == 0                                     # not rerun because of this rule
    assert len(recorded(tmp_path)) == 12


def test_driver_seventh_consecutive_outage_cut_stops_without_pausing(driver, tmp_path, paused):
    _D, calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [OUTAGE] * 7
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == D.EXIT_PAUSE_CAP == 8
    assert paused == [600.0] * 6 and len(calls) == 7 and recorded(tmp_path) == []
    cut = read_csv(out(tmp_path, 'cut_attempts.csv'))
    assert [x['wait_index'] for x in cut] == [str(i) for i in range(1, 8)]
    assert all(x['reason'] == 'outage' and x['attempt'] == '1' for x in cut)
    assert len(folders(tmp_path, rid(rows[0]))) == 7
    log = open(out(tmp_path, 'campaign.log')).read()
    assert 'outage cut 7 in a row' in log and 'STOP (8)' in log


def test_driver_reply_resets_the_pause_streak(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [OUTAGE] * 3 + [{}]
    script[rid(rows[1])] = [OUTAGE] * 6 + [{}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 0
    assert len(paused) == 9
    assert [x['wait_index'] for x in read_csv(out(tmp_path, 'cut_attempts.csv'))] == \
        ['1', '2', '3', '1', '2', '3', '4', '5', '6']


def test_driver_recorded_attempt_without_reply_does_not_reset_the_pause_streak(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [OUTAGE] * 4 + [TIMEOUTS]
    script[rid(rows[1])] = [OUTAGE] * 3
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 8
    assert len(paused) == 6 and recorded(tmp_path) == [(rid(rows[0]), 1, 'all_calls_failed')]


def test_driver_cut_cost_counted_once_across_reconcile(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [{**OUTAGE, 'cost': 0.25}, {**E400_BEH, 'cost': 0.5}, {}]
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    assert D.main(args) == 11
    st = C.load_state(out(tmp_path, 'campaign_state.json'))
    assert st['cost_total'] == pytest.approx(0.75)
    assert sorted(st['runs']) == sorted(f'runs/{rid(rows[0])}/{f}' for f in folders(tmp_path, rid(rows[0])))
    assert C.reconcile_costs(st, out(tmp_path)) == []                        # nothing counted twice
    assert D.main(args) == 0
    st = C.load_state(out(tmp_path, 'campaign_state.json'))
    assert st['cost_total'] == pytest.approx(0.75 + 4 * 0.001)
    assert 'not in campaign_state.json' not in open(out(tmp_path, 'campaign.log')).read()


def test_driver_cut_cost_checked_against_the_cap_before_pausing(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [{**OUTAGE, 'cost': 40.0}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == D.EXIT_COST
    assert paused == [] and len(read_csv(out(tmp_path, 'cut_attempts.csv'))) == 1


@pytest.mark.parametrize('kind', ['outage', 'http4xx', 'streak'])
def test_driver_cut_folders_are_scanned_for_the_key(driver, tmp_path, paused, kind):
    _D, _calls, script = driver
    rows = base_rows()
    if kind == 'streak':
        script[rid(rows[0])] = [TIMEOUTS]
        script[rid(rows[1])] = [TIMEOUTS]
        script[rid(rows[3])] = [{**TIMEOUTS, 'leak': True}]
        target = rows[3]
    else:
        script[rid(rows[0])] = [{**(OUTAGE if kind == 'outage' else E400_BEH), 'leak': True}]
        target = rows[0]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == D.EXIT_KEY
    assert paused == []
    f = folders(tmp_path, rid(target))
    assert len(f) == 1 and 'cut' in f[0]
    log = open(out(tmp_path, 'campaign.log')).read()
    assert f'{f[0]}/orch.log' in log and 'sk-or-v1' not in log


def test_driver_auth_and_hash_cuts_append_cut_rows(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [{'statuses': ('ok', 'auth_error'), 'cost': 0.5}, {'prompt_hash': '0123456789ab'}, {}]
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    assert D.main(args) == D.EXIT_AUTH
    assert D.main(args) == D.EXIT_FREEZE
    cut = read_csv(out(tmp_path, 'cut_attempts.csv'))
    assert [(x['reason'], x['http_codes'], x['attempt'], x['cost']) for x in cut] == [
        ('auth_error', '401', '1', '0.5'), ('prompt_hash', '', '1', '0.001')]
    assert cut[0]['cut_dir'].startswith(f'runs/{rid(rows[0])}/attempt_1_authcut')
    assert cut[1]['cut_dir'].startswith(f'runs/{rid(rows[0])}/attempt_1_hashcut')


@pytest.mark.parametrize('sig', [signal.SIGINT, signal.SIGTERM])
def test_driver_ctrl_c_or_sigterm_during_the_pause_exits_130(driver, tmp_path, monkeypatch, sig):
    _D, calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [OUTAGE, {}]
    slept = []
    real_sleep = D.time.sleep

    def fake_sleep(s):
        slept.append(s)
        os.kill(os.getpid(), sig)
    monkeypatch.setattr(D.time, 'sleep', fake_sleep)
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    assert D.main(args) == D.EXIT_INT == 130
    assert slept and slept[0] <= 600.0 and len(calls) == 1
    assert 'Ctrl+C/SIGTERM' in open(out(tmp_path, 'campaign.log')).read()
    monkeypatch.setattr(D.time, 'sleep', real_sleep)
    monkeypatch.setattr(D, 'pause', lambda s: None)
    assert D.main(args) == 0                                     # the cut run is rerun as attempt 1
    assert recorded(tmp_path)[0] == (rid(rows[0]), 1, 'ok')


def test_pause_sleeps_the_whole_wait_in_short_steps(monkeypatch):
    t = [0.0]
    steps = []
    monkeypatch.setattr(D.time, 'monotonic', lambda: t[0])

    def fake_sleep(s):
        steps.append(s)
        t[0] += s
    monkeypatch.setattr(D.time, 'sleep', fake_sleep)
    D.pause(600.0)
    assert sum(steps) == pytest.approx(600.0) and max(steps) <= 1.0


def test_wait_constant_and_rule_values():
    assert C.OUTAGE_WAIT_S == 600.0 and C.MAX_OUTAGE_PAUSES == 6
    assert C.NO_REPLY_STREAK_STOP == 3 and C.MODEL_NO_REPLY_STOP == 6
    assert (D.EXIT_PAUSE_CAP, D.EXIT_STREAK, D.EXIT_MODEL_STREAK, D.EXIT_HTTP4XX) == (8, 9, 10, 11)
    doc = ' '.join(D.__doc__.split())
    for phrase in ('8 outage pause cap', '9 no-reply streak of 3', '10 per-model no-reply streak of 6',
                   '11 another HTTP 4xx', '130 stopped by Ctrl+C or SIGTERM'):
        assert phrase in doc


def test_driver_logs_the_wait_actually_used(driver, tmp_path, paused, monkeypatch):
    _D, _calls, script = driver
    monkeypatch.setattr(C, 'OUTAGE_WAIT_S', 0.5)                # tests only
    rows = base_rows()
    script[rid(rows[0])] = [OUTAGE, {}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 0
    assert paused == [0.5]
    assert 'outage rule: pause 0.5 s' in open(out(tmp_path, 'campaign.log')).read()


# ----------------------------------------------------------------- smoke
def test_smoke_continues_other_models_after_a_pause_cap_stop(driver, tmp_path, paused):
    _D, calls, script = driver
    s901 = lambda m: f'Proposed_RM6_factory_hitech_T15_s901__{m}'  # noqa: E731
    s902 = lambda m: f'Proposed_RM6_factory_hitech_T15_s902__{m}'  # noqa: E731
    script[s901(M1)] = [OUTAGE] * 7
    rc = D.main(common_args(tmp_path) + ['--smoke', '--models', M1, M2])
    assert rc == D.EXIT_PAUSE_CAP
    assert len(paused) == 6
    assert [c['run_id'] for c in calls] == [s901(M1)] * 7 + [s901(M2), s902(M2)]   # M1's s902 skipped
    rows = C.read_attempts(out(tmp_path, 'smoke', 'attempts.csv'))
    assert [(r['run_id'], r['reason']) for r in rows] == [(s901(M2), 'ok'), (s902(M2), 'ok')]
    cut = read_csv(out(tmp_path, 'smoke', 'cut_attempts.csv'))
    assert len(cut) == 7 and cut[-1]['wait_index'] == '7' and cut[-1]['model'] == M1
    log = open(out(tmp_path, 'smoke', 'campaign.log')).read()
    assert f'smoke: {M1} stopped by the outage pause cap' in log


def test_smoke_other_rules_still_stop(driver, tmp_path, paused):
    _D, calls, script = driver
    script[f'Proposed_RM6_factory_hitech_T15_s901__{M1}'] = [E400_BEH]
    assert D.main(common_args(tmp_path) + ['--smoke', '--models', M1, M2]) == D.EXIT_HTTP4XX
    assert len(calls) == 1


# ----------------------------------------------------------------- the VM runs Python 3.10 (ROS 2 Humble)
def _old_python():
    import shutil
    for exe in ('python3.10', 'python3.11'):
        p = shutil.which(exe)
        if p:
            return p
    return None


@pytest.mark.skipif(_old_python() is None, reason='no python3.10/3.11 on this machine')
@pytest.mark.parametrize('name', ['run_stage6.py', 'campaign_lib.py', 'smoke_check.py', 'test_request.py'])
def test_driver_files_compile_on_python_before_3_12(name, tmp_path):
    # nested f-strings with the same quote type (PEP 701) are a SyntaxError before Python 3.12
    import subprocess
    src = os.path.join(HERE, name)
    if not os.path.exists(src):
        pytest.fail(f'{name} missing')
    r = subprocess.run([_old_python(), '-c', 'import sys; compile(open(sys.argv[1]).read(), sys.argv[1], "exec")',
                        src], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize('kind', ['prompt_hash', 'metrics_error', 'auth_error', 'http4xx', 'streak'])
def test_driver_every_cut_kind_checks_the_cost_cap(driver, tmp_path, paused, monkeypatch, kind):
    _D, _calls, script = driver
    rows = base_rows()
    big = {'cost': 40.0}
    if kind == 'prompt_hash':
        script[rid(rows[0])] = [{**big, 'prompt_hash': '0123456789ab'}]
    elif kind == 'metrics_error':
        from test_campaign_lib import boom
        monkeypatch.setattr(D, 'load_compute_run', lambda: boom)
        script[rid(rows[0])] = [big]
        rows = rows[:1]
    elif kind == 'auth_error':
        script[rid(rows[0])] = [{**big, 'statuses': ('auth_error',)}]
    elif kind == 'http4xx':
        script[rid(rows[0])] = [{**E400_BEH, **big}]
    else:
        script[rid(rows[0])] = [TIMEOUTS]
        script[rid(rows[1])] = [TIMEOUTS]
        script[rid(rows[3])] = [{**TIMEOUTS, **big}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == D.EXIT_COST
    assert len(read_csv(out(tmp_path, 'cut_attempts.csv'))) == 1


def test_smoke_check_on_the_driver_output_fails_the_capped_model(driver, tmp_path, paused, metrics, capsys):
    import smoke_check as SC
    from test_campaign_lib import STAGE5_PKG
    _D, _calls, script = driver
    script[f'Proposed_RM6_factory_hitech_T15_s901__{M1}'] = [OUTAGE] * 7
    assert D.main(common_args(tmp_path) + ['--smoke', '--models', M1, M2]) == D.EXIT_PAUSE_CAP
    smoke = out(tmp_path, 'smoke')
    assert SC.main([smoke, '--config', os.path.join(STAGE5_PKG, 'config', 'stage5.yaml')],
                   compute_run=metrics.compute_run) == 1
    rows = {r['slug']: r for r in read_csv(os.path.join(smoke, 'smoke_check.csv'))}
    m1 = rows[M1]
    assert m1['result'] == 'FAIL' and m1['pause_cap'] == '1' and m1['cut_attempts'] == '7'
    assert m1['cut_calls'] == '14' and m1['transport_errors'] == '14' and m1['transport_pct'] == '100.0'
    assert '7 stopped by the outage pause cap' in m1['failed_rules']
    assert rows[M2]['pause_cap'] == '0' and rows[M2]['cut_calls'] == '0'


def test_smoke_next_model_after_a_cap_skip_gets_its_own_pause_budget(driver, tmp_path, paused, metrics):
    # review fix I-1: in the campaign the cap stops the driver and a restart sets every counter to 0;
    # smoke moves on instead, so the next model must start from 0 as well (design 10: 3.7 as in the campaign)
    import smoke_check as SC
    from test_campaign_lib import STAGE5_PKG
    _D, calls, script = driver
    s901 = lambda m: f'Proposed_RM6_factory_hitech_T15_s901__{m}'  # noqa: E731
    script[s901(M1)] = [OUTAGE] * 7
    script[s901(M2)] = [OUTAGE, {}]
    assert D.main(common_args(tmp_path) + ['--smoke', '--models', M1, M2]) == D.EXIT_PAUSE_CAP
    assert len(paused) == 7                                         # 6 for M1, 1 for M2
    rows = C.read_attempts(out(tmp_path, 'smoke', 'attempts.csv'))
    assert [(r['run_id'], r['attempt'], r['reason']) for r in rows][0] == (s901(M2), 1, 'ok')
    cut = read_csv(out(tmp_path, 'smoke', 'cut_attempts.csv'))
    assert [(x['model'], x['wait_index']) for x in cut][-2:] == [(M1, '7'), (M2, '1')]
    smoke = out(tmp_path, 'smoke')
    SC.main([smoke, '--config', os.path.join(STAGE5_PKG, 'config', 'stage5.yaml')], compute_run=metrics.compute_run)
    got = {r['slug']: r for r in read_csv(os.path.join(smoke, 'smoke_check.csv'))}
    assert got[M1]['pause_cap'] == '1' and got[M2]['pause_cap'] == '0'
    assert '7 stopped' not in got[M2]['failed_rules']


@pytest.mark.parametrize('extra,code', [({'leak': True}, D.EXIT_KEY), ({'cost': 40.0}, D.EXIT_COST)])
def test_driver_per_model_six_set_is_written_even_when_the_6th_also_stops_for_key_or_cost(
        driver, tmp_path, paused, extra, code):
    # review M-3: the 6-set must reach stops.csv before the key and cost checks can stop the run
    _D, _calls, script = driver
    rows = model_rows()
    m1 = [r for r in rows if r['model'] == M1]
    for r in m1:
        script[rid(r)] = [TIMEOUTS]
    script[rid(m1[5])] = [{**TIMEOUTS, **extra}]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == code
    st = read_csv(out(tmp_path, 'stops.csv'))
    assert [(x['rule'], x['run_id'], x['recorded']) for x in st] == [('model_no_reply6', rid(r), '1') for r in m1]


def test_smoke_cap_stop_message_says_to_rerun_in_a_fresh_out_folder(driver, tmp_path, paused):
    # review M-6: rerunning in the same folder keeps the cap rows, so smoke_check would fail the model again
    _D, _calls, script = driver
    script[f'Proposed_RM6_factory_hitech_T15_s901__{M1}'] = [OUTAGE] * 7
    assert D.main(common_args(tmp_path) + ['--smoke', '--models', M1, M2]) == D.EXIT_PAUSE_CAP
    stop = [l for l in open(out(tmp_path, 'smoke', 'campaign.log')) if 'STOP (8)' in l]
    assert len(stop) == 1 and 'in a fresh --out folder' in stop[0]


def crash_after_rename(monkeypatch, tag):
    """os.rename that dies (as a SIGKILL would) right after the first rename to a folder with tag."""
    real = os.rename
    done = []

    def fake(src, dst):
        real(src, dst)
        if tag in os.path.basename(str(dst)) and not done:
            done.append(dst)
            raise KeyboardInterrupt
    monkeypatch.setattr(os, 'rename', fake)
    return real


@pytest.mark.parametrize('tag', ['outagecut', 'stale'])
def test_driver_crash_between_folder_rename_and_state_counts_cost_once(driver, tmp_path, paused, monkeypatch, tag):
    # review M-1: the folder is renamed before its cost key; a crash in between must not count it twice
    _D, _calls, script = driver
    rows = base_rows()
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    if tag == 'stale':
        script[rid(rows[0])] = [{'crash': True}, {}]                       # leaves attempt_1 unrecorded
        assert D.main(args) == 130
        os.makedirs(out(tmp_path, 'runs', rid(rows[0]), 'attempt_1', 'raw_llm'), exist_ok=True)
        with open(out(tmp_path, 'runs', rid(rows[0]), 'attempt_1', 'raw_llm', 'c.json'), 'w') as f:
            f.write('{"usage": {"cost": 0.25}}')
    else:
        script[rid(rows[0])] = [{**OUTAGE, 'cost': 0.25}, {}]
    real = crash_after_rename(monkeypatch, tag)
    assert D.main(args) == 130
    monkeypatch.setattr(os, 'rename', real)
    assert D.main(args) == 0
    st = C.load_state(out(tmp_path, 'campaign_state.json'))
    n_llm = sum(1 for r in rows if r['cond'] != 'B1')
    assert st['cost_total'] == pytest.approx(0.25 + n_llm * 0.001)
    assert not any('_gone' in k for k in st['runs'])
    assert 'pending_move' not in st


def test_finish_pending_move_both_branches(tmp_path):
    base = str(tmp_path)
    os.makedirs(os.path.join(base, 'runs', 'r', 'attempt_1_outagecut5'))
    st = {'cost_total': 0.0, 'updated_at': '', 'runs': {'runs/r/attempt_1': 0.3}}
    C.begin_move(st, 'runs/r/attempt_1', 'runs/r/attempt_1_outagecut5')
    C.save_state(os.path.join(base, 's.json'), st)
    st = C.load_state(os.path.join(base, 's.json'))
    assert C.finish_pending_move(st, base)['new'] == 'runs/r/attempt_1_outagecut5'
    assert st['runs'] == {'runs/r/attempt_1_outagecut5': 0.3} and 'pending_move' not in st
    assert C.reconcile_costs(st, base) == []
    # the crash came before the rename: the key stays with the folder
    os.makedirs(os.path.join(base, 'runs', 'q', 'attempt_1'))
    st2 = {'cost_total': 0.0, 'updated_at': '', 'runs': {'runs/q/attempt_1': 0.1}}
    C.begin_move(st2, 'runs/q/attempt_1', 'runs/q/attempt_1_stale9')
    C.finish_pending_move(st2, base)
    assert st2['runs'] == {'runs/q/attempt_1': 0.1}
    assert C.finish_pending_move(st2, base) is None


def test_driver_recovers_a_cut_row_lost_in_a_crash(driver, tmp_path, paused, monkeypatch):
    # review M-2: the cut folder is kept but its cut_attempts.csv row was not written before the crash
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[1])] = [{**OUTAGE, 'cost': 0.25}, {}]
    real = C.append_cut
    state = {'n': 0}

    def dying(path, row):
        state['n'] += 1
        raise KeyboardInterrupt
    monkeypatch.setattr(C, 'append_cut', dying)
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    assert D.main(args) == 130 and state['n'] == 1
    monkeypatch.setattr(C, 'append_cut', real)
    assert D.main(args) == 0
    cut = read_csv(out(tmp_path, 'cut_attempts.csv'))
    assert len(cut) == 1
    c = cut[0]
    f = [x for x in folders(tmp_path, rid(rows[1])) if 'outagecut' in x]
    assert {k: c[k] for k in ('run_id', 'block', 'cond', 'model', 'attempt', 'reason', 'n_proposals',
                              'n_llm_errors', 'n_timeouts', 'http_codes', 'wait_index', 'cost', 'cut_dir')} == {
        'run_id': rid(rows[1]), 'block': '1', 'cond': 'B2', 'model': M1, 'attempt': '1', 'reason': 'outage',
        'n_proposals': '2', 'n_llm_errors': '2', 'n_timeouts': '0', 'http_codes': '503', 'wait_index': '',
        'cost': '0.25', 'cut_dir': f'runs/{rid(rows[1])}/{f[0]}'}
    assert 'recovered the cut_attempts.csv row' in open(out(tmp_path, 'campaign.log')).read()
    assert D.main(args) == 0                                    # idempotent: no second row
    assert len(read_csv(out(tmp_path, 'cut_attempts.csv'))) == 1



# ----------------------------------------------------------------- review M-4: contract with the Stage 5 code
import re  # noqa: E402

from test_test_request import real_alloc  # noqa: E402,F401

STAGE5_SRC = os.path.abspath(os.path.join(HERE, '..', '..', 'stage5_code', 'llm_orchestrator', 'llm_orchestrator'))


def _raise_sites():
    src = open(os.path.join(STAGE5_SRC, 'llm_client.py')).read()
    return re.findall(r"raise (_Transient|LLMTransportError)\(f?(['\"])(.*?)\2(, is_timeout=True)?\)", src)


def test_every_transport_raise_site_of_llm_client_is_known_and_classified():
    # a new or changed message template in llm_client.py fails here, not as an exit-11 stop on the VM
    sites = {(cls, tmpl, bool(to)) for cls, _q, tmpl, to in _raise_sites()}
    assert sites == {
        ('_Transient', 'connection: {exc}', False),
        ('_Transient', 'HTTP {code}: {exc}', False),
        ('_Transient', 'provider error in HTTP 200 body: {self._get(resp, "error")}', False),
        ('_Transient', 'hard deadline {remaining:.1f}s', True),                 # timeout, not llm_error
        ('_Transient', 'HTTP {code}', False),
        ('_Transient', "provider error in HTTP 200 body: {data.get('error')}", False),
        ('LLMTransportError', 'HTTP {code}: {exc}', False),
        ('LLMTransportError', '{exc} after {attempts} attempt(s)', False),     # the wrapper of every _Transient
    }
    sys.path.insert(0, os.path.dirname(STAGE5_SRC))
    from llm_orchestrator import llm_client as LC

    def render(tmpl, code):
        return re.sub(r'\{[^}]*\}', lambda m: str(code) if m.group(0) == '{code}' else 'x', tmpl)
    for cls, tmpl, to in sites:
        if to or tmpl.startswith('{exc}'):
            continue
        if cls == '_Transient':        # reaches call.error through the wrapper after the retries
            codes = sorted(LC.TRANSIENT_STATUS) if '{code}' in tmpl else [None]
            for code in codes:
                text = 'LLMTransportError: ' + render(tmpl, code) + ' after 3 attempt(s)'
                assert C.llm_error_kind(text)[0] == 'transient', text
        else:                          # raised directly for every non-auth, non-transient status
            for code, kind in ((400, 'http4xx'), (404, 'http4xx'), (413, 'http4xx'), (501, 'transient'),
                               (520, 'transient'), (None, 'unknown')):
                text = 'LLMTransportError: ' + render(tmpl, code)
                assert C.llm_error_kind(text)[0] == kind, text
    alloc_src = open(os.path.join(STAGE5_SRC, 'allocator_llm.py')).read()
    assert alloc_src.count("error=f'{type(exc).__name__}: {exc}'[:300]") == 2     # auth_error and llm_error


def _response(code, body, reason='Reason'):
    import requests
    r = requests.models.Response()
    r.status_code, r._content, r.reason = code, body, reason
    r.url = 'https://openrouter.ai/api/v1/chat/completions'
    return r


@pytest.mark.parametrize('name,want', [
    ('connection', ('transient', ['conn'])),
    ('chunked', ('transient', ['conn'])),
    ('http503', ('transient', [503])),
    ('http501', ('transient', [501])),
    ('http400', ('http4xx', [400])),
    ('http404', ('http4xx', [404])),
    ('no_choices', ('transient', [200])),
    ('finish_error', ('transient', [200])),
    ('non_json_200', ('transient', [200])),
    ('choice_without_message', ('unknown', [])),
])
def test_call_error_through_the_real_client_and_allocator(real_alloc, monkeypatch, name, want):
    import requests
    AL, LC = real_alloc
    if not hasattr(LC, 'requests'):
        pytest.skip('requests transport not available')
    outcomes = {
        'connection': requests.ConnectionError('Max retries exceeded'),
        'chunked': requests.exceptions.ChunkedEncodingError('Connection broken: IncompleteRead(0 bytes read)'),
        'http503': _response(503, b'{}'),
        'http501': _response(501, b'{}', 'Not Implemented'),
        'http400': _response(400, b'{"error": {"message": "bad"}}', 'Bad Request'),
        'http404': _response(404, b'{}', 'Not Found'),
        'no_choices': _response(200, b'{"error": {"message": "upstream", "code": 502}}'),
        'finish_error': _response(200, b'{"choices": [{"finish_reason": "error", "message": {"content": ""}}]}'),
        'non_json_200': _response(200, b'<html>gateway</html>'),
        'choice_without_message': _response(200, b'{"choices": [{"finish_reason": "stop"}]}'),
    }

    def post(*a, **k):
        o = outcomes[name]
        if isinstance(o, Exception):
            raise o
        return o
    monkeypatch.setattr(LC, '_HAVE_OPENAI', False)
    monkeypatch.setattr(LC.requests, 'post', post)
    a = AL.LLMAllocator(model='m', base_url='https://openrouter.ai/api/v1', api_key='test-placeholder',
                        max_range=666.7, timeout=25.0)
    a.client._client = None                    # the requests transport, as without the openai SDK
    a.client.transient_retries = 0             # no backoff sleeps in the test
    a.allocate([{'id': 0, 'x': 0.0, 'y': 0.0}], [{'id': 0, 'x': 1.0, 'y': 0.0, 'priority': 0, 'deadline': None}])
    assert a.last_call['status'] == 'llm_error', a.last_call
    assert C.llm_error_kind(a.last_call['error']) == want, a.last_call['error']


# ----------------------------------------------------------------- final pre-smoke review M-7
def stop_line(tmp_path, code, sub=()):
    lines = [l for l in open(out(tmp_path, *sub, 'campaign.log')) if f'STOP ({code})' in l]
    assert len(lines) == 1
    return lines[0]


def test_streak_stop_prints_the_full_test_request_command(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    for r in (rows[0], rows[1], rows[3]):
        script[rid(r)] = [TIMEOUTS]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 9
    line = stop_line(tmp_path, 9)
    assert expected_head(tmp_path, [M1, M2]) in line
    assert '--config ' in line and '--scene-root ' in line


def test_per_model_and_pause_cap_stops_print_the_command_for_that_model(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = model_rows()
    for r in rows:
        if r['model'] == M1:
            script[rid(r)] = [TIMEOUTS]
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    assert D.main(args) == 10
    assert expected_head(tmp_path, [M1]) in stop_line(tmp_path, 10)


def test_pause_cap_stop_prints_the_command(driver, tmp_path, paused):
    _D, _calls, script = driver
    rows = base_rows()
    script[rid(rows[0])] = [OUTAGE] * 7
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 8
    assert expected_head(tmp_path, [M1]) in stop_line(tmp_path, 8)


def test_test_request_command_uses_public_paths(driver, tmp_path, paused, monkeypatch):
    _D, _calls, script = driver
    home = tmp_path / 'hm'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    rows = base_rows()
    script[rid(rows[0])] = [OUTAGE] * 7
    args = common_args(tmp_path) + campaign_files(tmp_path, rows)
    args[args.index('--out') + 1] = str(home / 'stage6_runs')
    assert D.main(args) == 8
    line = [l for l in open(home / 'stage6_runs' / 'campaign.log') if 'STOP (8)' in l][0]
    assert '--out ~/stage6_runs' in line and str(home) not in line


# ----------------------------------------------------------------- the STOP line when tmp_path lies under HOME
def expected_head(tmp_path, models, with_freeze=True):
    """The start of the test_request.py command the STOP line must carry, with the paths written by the
    driver's own freeze.public_path (repository-relative, '~/...' under HOME, else unchanged)."""
    pub = D.freeze.public_path
    head = f"python3 test_request.py --models {' '.join(models)} --out {pub(out(tmp_path))}"
    return head + (f" --freeze {pub(str(tmp_path / 'freeze.json'))}" if with_freeze else '')


def test_stop_line_command_when_tmp_path_is_under_home(driver, tmp_path, paused, monkeypatch):
    # on some machines pytest's tmp_path lives under $HOME, so the driver writes the paths as ~/...
    _D, _calls, script = driver
    monkeypatch.setenv('HOME', str(tmp_path.parent))
    rows = base_rows()
    for r in (rows[0], rows[1], rows[3]):
        script[rid(r)] = [TIMEOUTS]
    assert D.main(common_args(tmp_path) + campaign_files(tmp_path, rows)) == 9
    line = stop_line(tmp_path, 9)
    assert f'--out ~/{tmp_path.name}/out' in line and str(tmp_path) not in line
    assert expected_head(tmp_path, [M1, M2]) in line
