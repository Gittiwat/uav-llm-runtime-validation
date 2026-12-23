"""Offline check of scripts/replay_stage5.py (no network, no key, no cost).

1. Produce Stage-5-format B1 runs with the fake simulator (run_campaign +
   sim_harness), 2. build the frozen state set, 3. run every replay arm with a
   fake LLM (cap-ignoring first answer, cap-respecting repair answer),
   4. check job counts, judging, repair rows, resume and the auth stop.

Run from the package root:  python3 test/test_replay_offline.py
"""
import csv
import json
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'test'))

import test_campaign_offline as TC  # noqa: E402  (patches run_campaign for the fake sim)
import replay_stage5 as RP  # noqa: E402
from sim_harness import capaware, greedy  # noqa: E402
import yaml  # noqa: E402

CALLS = []


class FakeClient:
    AUTH = False
    FAIL = set()
    ALLFAIL = False
    CURRENT_KEY = None

    def __init__(self, base_url, key, model, **kw):
        self.model, self.kw = model, kw

    def complete_messages(self, messages, timeout):
        CALLS.append((self.model, len(messages)))
        if FakeClient.AUTH:
            raise RP.LLMAuthError('HTTP 402')
        if FakeClient.ALLFAIL:
            raise RuntimeError('HTTP 502 (fake outage)')
        if (self.model, messages[0]['content'], messages[1]['content']) in FakeClient.FAIL \
                and len(messages) == 2:
            raise RuntimeError('HTTP 502 (fake)')
        state = json.loads(messages[1]['content'].split('\n')[1])
        repair = len(messages) > 2
        pairs = (capaware if repair else greedy)(state)
        info = {'raw': json.dumps({'assignments': pairs}), 'total_tokens': 100,
                'prompt_tokens': 90, 'completion_tokens': 10, 'cost': 1e-5,
                'reasoning_tokens': 0, 'served_provider': 'Fake', 'served_model': self.model,
                'finish_reason': 'stop', 'attempts': 1}
        return {'assignments': pairs}, info


def main():
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    cfgp = os.path.join(ROOT, 'config', 'stage5.yaml')
    cfg = yaml.safe_load(open(cfgp))
    key = os.path.join(tmp, 'key')
    open(key, 'w').write('fake')
    TC.RC.KEY_FILE = key
    b1 = os.path.join(tmp, 'A_B1')
    TC.campaign(['--config', cfgp, '--requery-guard', '--resume', '--runs-dir', b1,
                 '--conditions', 'B1', '--scenarios', 'S4', '--seeds', '1,2,3,4,5,6'])
    # small proc range for the test
    cfg['replay']['proc_seeds'] = [101, 103]
    cfg_t = os.path.join(tmp, 'cfg.yaml')
    yaml.safe_dump(cfg, open(cfg_t, 'w'))
    states_p = os.path.join(tmp, 'replay', 'states.json')
    sys.argv = ['x', 'build', '--config', cfg_t, '--b1-runs', b1, '--out', states_p]
    RP.main()
    states = json.load(open(states_p))
    b1s = [s for s in states if s['source'] == 'b1log']
    pr = [s for s in states if s['source'] == 'proc']
    assert len(pr) == 6 and len(b1s) >= 1, (len(pr), len(b1s))
    for s in states:     # every b1log state has a capped drone; optimum is feasible
        assert any('max_range' in d for d in s['drones']) or s['source'] == 'proc'
        assert s['n_opt'] <= min(len(s['drones']), len(s['targets']))
    # determinism of the build
    sys.argv = ['x', 'build', '--config', cfg_t, '--b1-runs', b1,
                '--out', states_p + '.2']
    RP.main()
    assert open(states_p).read() == open(states_p + '.2').read()
    assert not os.path.exists(states_p + '.tmp')
    # D4: a B1 run without events.csv, or ending before the range event, is skipped
    import shutil
    b1x = os.path.join(tmp, 'A_B1_broken')
    shutil.copytree(b1, b1x)
    att = list(csv.DictReader(open(os.path.join(b1x, 'attempts_log.csv'))))
    rd = {int(a['seed']): os.path.basename(a['rundir'].rstrip('/')) for a in att}
    os.remove(os.path.join(b1x, rd[1], 'events.csv'))
    evp = os.path.join(b1x, rd[2], 'events.csv')
    ev_rows = [l for l in open(evp) if ',EVENT_INJECT,' not in l]
    open(evp, 'w').writelines(ev_rows)
    sys.argv = ['x', 'build', '--config', cfg_t, '--b1-runs', b1x, '--out', states_p + '.3']
    RP.main()
    s3 = json.load(open(states_p + '.3'))
    assert [x for x in s3 if x['source'] == 'b1log'] == [x for x in b1s if x['seed'] not in (1, 2)]
    ids = [x['state_id'] for x in states]
    assert len(ids) == len(set(ids))

    RP.LLMClient = FakeClient
    RP.KEY_FILE = key
    out = os.path.join(tmp, 'replay')
    sys.argv = ['x', 'run', '--config', cfg_t, '--states', states_p, '--out', out]
    RP.main()
    rows = list(csv.DictReader(open(os.path.join(out, 'replay_calls.csv'))))
    n = len(states)
    n_main = 7 * 6 * n
    n_reas = len(cfg['llm_profiles_reasoning']) * n
    n_retest = 7 * len(b1s)
    arms = {}
    for r in rows:
        arms[r['arm']] = arms.get(r['arm'], 0) + 1
    assert arms['main'] == n_main and arms['reasoning'] == n_reas, arms
    assert arms.get('retest', 0) == n_retest, arms
    inval = [r for r in rows if r['arm'] == 'main' and r['variant'] == 'P0' and r['valid'] == '0']
    assert arms.get('repair', 0) == len(inval) > 0, (arms, len(inval))
    rep = [r for r in rows if r['arm'] == 'repair']
    assert all(r['valid'] == '1' for r in rep), 'cap-aware repair answers must validate'
    # judge agrees with an independent recount on the opportunity flag
    for r in rows:
        if r['status'] == 'ok' and r['range_breach_pairs'] not in ('', '0'):
            assert r['opportunity'] == '1', r
    keys = [r['key'] for r in rows]
    assert len(keys) == len(set(keys)), 'duplicate keys'
    # resume: nothing new is called
    before = len(CALLS)
    RP.main()
    assert len(CALLS) == before, 'resume re-called finished jobs'
    # A1: refuses to overwrite a frozen state set
    sys.argv = ['x', 'build', '--config', cfg_t, '--b1-runs', b1, '--out', states_p]
    try:
        RP.main()
        raise AssertionError('expected refusal')
    except SystemExit as e:
        assert 'frozen' in str(e)
    # A1: b1log states all contain a drone capped below the global max_range
    for s in b1s:
        assert any(d.get('max_range', 50.0) < s['max_range'] for d in s['drones']), s
    for s in pr:   # proc drones carry max_range like the orchestrator prompts
        assert all('max_range' in d for d in s['drones'])
    # A1: transport errors are retried on the next run, then the analysis keeps the last row
    sysp, usr = RP.prompts_for('P2', states[0], RP.LLMAllocator('x', 'u', None, 50.0, None))
    FakeClient.FAIL = {('openai/gpt-4.1-mini', sysp, usr)}
    out3 = os.path.join(tmp, 'replay3')
    sys.argv = ['x', 'run', '--config', cfg_t, '--states', states_p, '--out', out3]
    RP.main()
    rows3 = list(csv.DictReader(open(os.path.join(out3, 'replay_calls.csv'))))
    k = 'main|gpt-4.1-mini|P2|' + states[0]['state_id'] + '|0'
    assert [r['status'] for r in rows3 if r['key'] == k] == ['llm_error']
    FakeClient.FAIL = set()
    RP.main()
    rows3 = list(csv.DictReader(open(os.path.join(out3, 'replay_calls.csv'))))
    assert [r['status'] for r in rows3 if r['key'] == k] == ['llm_error', 'ok']
    # A1: a states file with another sha is refused for an existing results file
    alt = states_p + '.alt'
    json.dump(states[:-1], open(alt, 'w'))
    sys.argv = ['x', 'run', '--config', cfg_t, '--states', alt, '--out', out3]
    try:
        RP.main()
        raise AssertionError('expected sha refusal')
    except SystemExit as e:
        assert 'Refusing to mix' in str(e)
    def stopped():      # D4: a stopped replay exits with code 2
        try:
            RP.main()
            raise AssertionError('expected exit 2')
        except SystemExit as e:
            assert e.code == 2, e
    # A1: stop after N consecutive non-ok replies
    FakeClient.ALLFAIL = True
    out4 = os.path.join(tmp, 'replay4')
    sys.argv = ['x', 'run', '--config', cfg_t, '--states', states_p, '--out', out4]
    stopped()
    rows4 = list(csv.DictReader(open(os.path.join(out4, 'replay_calls.csv'))))
    assert 20 <= len(rows4) < 20 + 2 * cfg['replay']['workers'], len(rows4)
    FakeClient.ALLFAIL = False
    # A1: cost cap
    cfg['replay']['max_cost_usd'] = 0.0005
    yaml.safe_dump(cfg, open(cfg_t, 'w'))
    out5 = os.path.join(tmp, 'replay5')
    sys.argv = ['x', 'run', '--config', cfg_t, '--states', states_p, '--out', out5]
    stopped()
    rows5 = list(csv.DictReader(open(os.path.join(out5, 'replay_calls.csv'))))
    assert 50 <= len(rows5) < 50 + 3 * cfg['replay']['workers'], len(rows5)
    cfg['replay']['max_cost_usd'] = 32
    yaml.safe_dump(cfg, open(cfg_t, 'w'))
    # auth error stops the run
    FakeClient.AUTH = True
    out2 = os.path.join(tmp, 'replay2')
    sys.argv = ['x', 'run', '--config', cfg_t, '--states', states_p, '--out', out2]
    stopped()
    assert len(list(csv.DictReader(open(os.path.join(out2, 'replay_calls.csv'))))) == 0
    FakeClient.AUTH = False
    print(f'PASS replay: {n} states ({len(b1s)} b1log, {len(pr)} proc), deterministic build; '
          f'arms {arms}; repair rows = invalid main/P0 replies; resume and auth stop OK; '
          f'D4 broken B1 runs skipped, unique ids, exit 2 on stop')


if __name__ == '__main__':
    main()
