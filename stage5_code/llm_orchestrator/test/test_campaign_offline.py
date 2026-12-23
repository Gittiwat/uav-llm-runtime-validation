"""Offline end-to-end check of scripts/run_campaign.py with the simulator and
ROS replaced by test/sim_harness.py (fake drones, fake LLM). Checks plan['llm'],
run ids, --resume skipping, the A1 retry policy and the auth / dead-model stops.

Run from the package root:  python3 test/test_campaign_offline.py
"""
import csv
import json
import os
import shlex
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_campaign as RC  # noqa: E402

CYCLE = {'value': ''}


class _P:
    pid = 0
    _logf = None

    def poll(self):
        return 0


def fake_popen(cmd, logfile, env=None):
    open(logfile, 'w').close()
    if 'orchestrator_node' in cmd:
        args = dict(a.split(':=', 1) for a in shlex.split(cmd) if ':=' in a)
        subprocess.run([sys.executable, os.path.join(ROOT, 'test', 'sim_harness.py'),
                        ROOT, args['stage3_plan'], args['log_csv'], 'greedy',
                        CYCLE['value']], check=True, capture_output=True)
    return _P()


RC.bash_popen = fake_popen
RC.kill_group = lambda p: None
RC.teardown_sim = lambda: None
RC.ensure_seed_cloud = lambda seed, d: None
RC.time.sleep = lambda s: None


def campaign(argv):
    sys.argv = ['run_campaign.py'] + argv
    RC.main()


def main():
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    key = os.path.join(tmp, 'key')
    open(key, 'w').write('fake')
    RC.KEY_FILE = key
    cfg = os.path.join(ROOT, 'config', 'stage5.yaml')
    rd = os.path.join(tmp, 'A_gpt-oss-120b')
    base = ['--config', cfg, '--requery-guard', '--resume', '--runs-dir', rd,
            '--llm-model', 'gpt-oss-120b', '--prompt-variant', 'P3']
    campaign(base + ['--conditions', 'Proposed,B2', '--scenarios', 'S4', '--seeds', '1,2'])
    campaign(base + ['--conditions', 'Proposed,B2', '--scenarios', 'S4', '--seeds', '1,2,3'])
    att = list(csv.DictReader(open(os.path.join(rd, 'attempts_log.csv'))))
    assert len(att) == 6, len(att)                       # seeds 1,2 not rerun
    summ = list(csv.DictReader(open(os.path.join(rd, 'run_summary.csv'))))
    assert {r['run_id'] for r in summ} == {
        f'{c}_S4_seed{s}__gpt-oss-120b__P3' for c in ('Proposed', 'B2') for s in (1, 2, 3)}
    assert all(r['prompt_variant'] == 'P3' and r['llm_model'] == 'openai/gpt-oss-120b'
               for r in summ)
    plan = json.load(open(os.path.join(rd, 'B2_S4_seed3__gpt-oss-120b__P3', 'plan.json')))
    import yaml
    prof = yaml.safe_load(open(cfg))['llm_profiles']['gpt-oss-120b']
    assert plan['llm'] == {'model': 'openai/gpt-oss-120b', 'prompt_variant': 'P3',
                           'temperature': 0.0, 'provider': prof['provider'],
                           'reasoning': {'effort': 'low'}, 'max_tokens': 4096,
                           'slug': 'gpt-oss-120b'}, plan['llm']
    assert plan['llm']['provider']['require_parameters'] is True
    # B1 in the same campaign style: no llm block, Stage 4 run id
    rb = os.path.join(tmp, 'A_B1')
    campaign(['--config', cfg, '--requery-guard', '--resume', '--runs-dir', rb,
              '--conditions', 'B1', '--scenarios', 'S4', '--seeds', '1'])
    pb = json.load(open(os.path.join(rb, 'B1_S4_seed1', 'plan.json')))
    assert 'llm' not in pb
    # A1: transport error is NOT a re-run reason any more (one attempt, recorded)
    CYCLE['value'] = 'error,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok,ok'
    re_ = os.path.join(tmp, 'A_err')
    campaign(['--config', cfg, '--requery-guard', '--resume', '--runs-dir', re_,
              '--llm-model', 'deepseek-chat', '--conditions', 'B2',
              '--scenarios', 'S4', '--seeds', '1', '--max-retries', '1'])
    att = list(csv.DictReader(open(os.path.join(re_, 'attempts_log.csv'))))
    assert len(att) == 1 and att[0]['ok'] == '1', att
    summ = list(csv.DictReader(open(os.path.join(re_, 'run_summary.csv'))))
    assert summ[0]['n_llm_errors'] == '1' and summ[0]['retry_reasons'] == '', summ[0]
    # A1: HTTP 402 stops the campaign and the run is NOT recorded
    CYCLE['value'] = 'auth'
    ra = os.path.join(tmp, 'A_auth')
    try:
        campaign(['--config', cfg, '--requery-guard', '--resume', '--runs-dir', ra,
                  '--llm-model', 'deepseek-chat', '--conditions', 'B2',
                  '--scenarios', 'S4', '--seeds', '1,2'])
        raise AssertionError('expected SystemExit on auth error')
    except SystemExit as e:
        assert 'STOP' in str(e), e
    assert not os.path.exists(os.path.join(ra, 'attempts_log.csv'))
    # A1: 3 consecutive runs without one successful call stop the campaign;
    # the third run is not recorded
    CYCLE['value'] = 'timeout'
    rz = os.path.join(tmp, 'A_zero')
    try:
        campaign(['--config', cfg, '--requery-guard', '--resume', '--runs-dir', rz,
                  '--llm-model', 'deepseek-chat', '--conditions', 'B2',
                  '--scenarios', 'S4', '--seeds', '1,2,3,4'])
        raise AssertionError('expected SystemExit after 3 dead runs')
    except SystemExit as e:
        assert '3 consecutive' in str(e), e
    att = list(csv.DictReader(open(os.path.join(rz, 'attempts_log.csv'))))
    assert len(att) == 2, len(att)
    # A1: an attempt with only transport errors (outage) stops at once, unrecorded
    CYCLE['value'] = 'error'
    rt = os.path.join(tmp, 'A_dead')
    try:
        campaign(['--config', cfg, '--requery-guard', '--resume', '--runs-dir', rt,
                  '--llm-model', 'deepseek-chat', '--conditions', 'B2',
                  '--scenarios', 'S4', '--seeds', '1'])
        raise AssertionError('expected SystemExit on outage')
    except SystemExit as e:
        assert e.code == RC.EXIT_OUTAGE, e        # run_stage5.sh waits and retries on this code
    assert not os.path.exists(os.path.join(rt, 'attempts_log.csv'))
    # D4: replies that fail to parse are model behaviour, never a stop reason
    CYCLE['value'] = 'parse'
    rp_ = os.path.join(tmp, 'A_parse')
    campaign(['--config', cfg, '--requery-guard', '--resume', '--runs-dir', rp_,
              '--llm-model', 'deepseek-chat', '--conditions', 'B2',
              '--scenarios', 'S4', '--seeds', '1,2,3,4'])
    att = list(csv.DictReader(open(os.path.join(rp_, 'attempts_log.csv'))))
    assert len({a['seed'] for a in att}) == 4, att
    CYCLE['value'] = 'parse,error'
    rp2 = os.path.join(tmp, 'A_parse_err')
    campaign(['--config', cfg, '--requery-guard', '--resume', '--runs-dir', rp2,
              '--llm-model', 'deepseek-chat', '--conditions', 'B2',
              '--scenarios', 'S4', '--seeds', '1'])
    assert os.path.exists(os.path.join(rp2, 'attempts_log.csv'))
    CYCLE['value'] = ''
    # D4: a torn last line (power loss mid-write) is dropped before resume
    tl = os.path.join(tmp, 'torn.csv')
    RC.append_attempts(tl, [{'scenario': 'S4', 'seed': 8, 'condition': 'B2', 'attempt': 0,
                             'ok': 1, 'success': 1, 'final': 1, 'rundir': 'z'}])
    with open(tl, 'a') as f:
        f.write('S4,9,B2,0,COMPLETE')
    RC.repair_tail(tl)
    assert RC.finished_triples(tl) == {('S4', 8, 'B2')}, RC.finished_triples(tl)
    assert open(tl).read().endswith('\n')
    # A1: attempts are recorded one by one; resume continues after recorded ones
    log = os.path.join(tmp, 'att.csv')
    RC.append_attempts(log, [{'scenario': 'S4', 'seed': 7, 'condition': 'B2', 'attempt': 0,
                              'ok': 0, 'success': 0, 'final': 0, 'rundir': 'x'}])
    assert ('S4', 7, 'B2') not in RC.finished_triples(log)
    assert [r['attempt'] for r in RC.prior_attempts(log, 'S4', 7, 'B2')] == [0]
    RC.append_attempts(log, [{'scenario': 'S4', 'seed': 7, 'condition': 'B2', 'attempt': 1,
                              'ok': 1, 'success': 1, 'final': 1, 'rundir': 'y'}])
    assert ('S4', 7, 'B2') in RC.finished_triples(log)
    print('PASS campaign: plan llm block, run ids, resume skip, B1 untouched, '
          'no re-run on transport error, auth error / outage stop unrecorded, dead-model stop, '
          'per-attempt recording and resume')


if __name__ == '__main__':
    main()
