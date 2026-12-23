"""run_stage6.py --vmcheck (implementation plan Task 4 VM line): one B1 and one Proposed run, seed 999,
not analysed. Fake process layer from test_campaign_lib (no ROS, no network)."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import exp_plan  # noqa: E402
import run_stage6 as D  # noqa: E402
from test_campaign_lib import (FAKE_KEY, campaign_files, common_args, driver, metrics,  # noqa: E402,F401
                               ro_rows)
from test_outage_rule import OUTAGE, paused  # noqa: E402,F401

B1_ID = 'B1_RM6_factory_hitech_T15_s999'
P_ID = 'Proposed_RM6_factory_hitech_T15_s999__claude-sonnet-4.6'


def out(tmp_path, *p):
    return str(tmp_path.joinpath('out', *p))


def test_vmcheck_seed_never_collides_with_campaign_or_smoke_seeds():
    campaign = {s for seeds in exp_plan.SEEDS.values() for s in seeds}
    assert campaign == set(range(301, 321))
    assert C.VMCHECK_SEED == 999
    assert C.VMCHECK_SEED not in campaign and C.VMCHECK_SEED not in C.SMOKE_SEEDS
    assert C.VMCHECK_BLOCK not in range(0, 11)             # campaign blocks 1-10, smoke block 0


def test_vmcheck_rows():
    rows = C.vmcheck_rows(['claude-sonnet-4.6', 'gpt-4.1-mini'])
    assert rows == [
        {'block': C.VMCHECK_BLOCK, 'order': 1, 'scene': 'factory_hitech', 'seed': 999, 'n': 15, 'cond': 'B1',
         'model': ''},
        {'block': C.VMCHECK_BLOCK, 'order': 2, 'scene': 'factory_hitech', 'seed': 999, 'n': 15,
         'cond': 'Proposed', 'model': 'claude-sonnet-4.6'}]
    assert [C.run_id_for(r) for r in rows] == [B1_ID, P_ID]


def test_vmcheck_runs_b1_then_proposed_under_out_vmcheck(driver, tmp_path, paused):
    _D, calls, _script = driver
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == 0
    assert [c['run_id'] for c in calls] == [B1_ID, P_ID]              # default model claude-sonnet-4.6
    assert calls[0]['env_key'] is None and calls[1]['env_key'] == FAKE_KEY
    got = C.read_attempts(out(tmp_path, 'vmcheck', 'attempts.csv'))
    assert [(r['run_id'], r['block'], r['attempt'], r['reason']) for r in got] == [
        (B1_ID, str(C.VMCHECK_BLOCK), 1, 'ok'), (P_ID, str(C.VMCHECK_BLOCK), 1, 'ok')]
    plan = D.json.load(open(out(tmp_path, 'vmcheck', 'runs', P_ID, 'attempt_1', 'plan.json')))
    assert plan['seed'] == 999 and len(plan['targets']) == 15 and plan['scene'] == 'factory_hitech'
    assert plan['events'] == [exp_plan.rm_event(999, 3)]
    assert os.path.exists(out(tmp_path, 'vmcheck', 'campaign_state.json'))
    assert not os.path.exists(out(tmp_path, 'attempts.csv')) and not os.path.exists(out(tmp_path, 'smoke'))
    log = open(out(tmp_path, 'vmcheck', 'campaign.log')).read()
    assert 'start vmcheck: 2 run(s)' in log and 'freeze' not in log


def test_vmcheck_uses_the_first_model_given(driver, tmp_path, paused):
    _D, calls, _script = driver
    assert D.main(common_args(tmp_path) + ['--vmcheck', '--models', 'gpt-4.1-mini', 'deepseek-chat']) == 0
    assert [c['run_id'] for c in calls] == [B1_ID, 'Proposed_RM6_factory_hitech_T15_s999__gpt-4.1-mini']


@pytest.mark.parametrize('extra', [['--smoke'], ['--run-order', 'x.csv'], ['--freeze', 'f.json'],
                                   ['--freeze-map', 'm.json'], ['--blocks', '1']])
def test_vmcheck_excludes_smoke_and_campaign_options(driver, tmp_path, capsys, extra):
    _D, calls, _script = driver
    with pytest.raises(SystemExit) as e:
        D.main(common_args(tmp_path) + ['--vmcheck'] + extra)
    assert e.value.code == 2 and calls == []
    assert '--vmcheck cannot be combined with' in capsys.readouterr().err


def test_vmcheck_resume_skips_the_finished_run(driver, tmp_path, paused):
    _D, calls, script = driver
    script[P_ID] = [{'crash': True}, {}]
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == 130
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == 0
    assert [c['run_id'] for c in calls] == [B1_ID, P_ID, P_ID]          # B1 not run again
    got = C.read_attempts(out(tmp_path, 'vmcheck', 'attempts.csv'))
    assert [(r['run_id'], r['attempt']) for r in got] == [(B1_ID, 1), (P_ID, 1)]


def test_vmcheck_outage_rule_and_cut_rows_apply(driver, tmp_path, paused):
    _D, _calls, script = driver
    script[P_ID] = [OUTAGE, {}]
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == 0
    assert paused == [600.0]
    assert len(C.read_cuts(out(tmp_path, 'vmcheck', 'cut_attempts.csv'))) == 1


def test_vmcheck_summary_lines(driver, tmp_path, paused):
    _D, _calls, script = driver
    script[P_ID] = [{'cost': 0.0123}]
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == 0
    lines = [l.split('] ', 1)[1].rstrip('\n') for l in open(out(tmp_path, 'vmcheck', 'campaign.log'))
             if 'vmcheck summary' in l]
    assert lines[0] == 'vmcheck summary: 2 of 2 run(s) recorded'
    b1, p = lines[1], lines[2]
    assert b1.startswith(f'vmcheck summary {B1_ID}: ok attempt 1 elapsed ') and ' s cost $0.0000' in b1
    assert p.startswith(f'vmcheck summary {P_ID}: ok attempt 1 elapsed ') and 'cost $0.0123' in p
    # the fake process layer writes events.csv only; the VM writes all four
    for l in (b1, p):
        assert 'events.csv ok' in l and 'odom_rate.csv missing' in l and 'mem.csv missing' in l \
            and 'relay.csv missing' in l and 'relay_wp.csv missing' in l


def test_vmcheck_summary_flags_empty_files_and_missing_runs(driver, tmp_path, paused):
    _D, _calls, script = driver
    script[P_ID] = [{'crash': True}]
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == 130
    open(out(tmp_path, 'vmcheck', 'runs', B1_ID, 'attempt_1', 'mem.csv'), 'w').close()
    script[P_ID] = [{'crash': True}, {'crash': True}]
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == 130
    text = open(out(tmp_path, 'vmcheck', 'campaign.log')).read()
    assert 'vmcheck summary: 1 of 2 run(s) recorded' in text
    assert 'mem.csv empty' in text
    assert f'vmcheck summary {P_ID}: not recorded' in text


def test_docstring_has_the_vmcheck_usage_line():
    assert 'python3 run_stage6.py --vmcheck' in D.__doc__



def test_relay_wp_csv_lands_in_the_attempt_folder_next_to_relay_csv(tmp_path):
    # the driver passes relay_log:=<attempt>/relay.csv to the launch, which gives it to waypoint_relay
    # as log_csv; relay_wp.csv is derived from that path, so no launch change is needed
    repo = os.path.abspath(os.path.join(HERE, '..'))
    drv = open(os.path.join(HERE, 'run_stage6.py')).read()
    assert 'f"relay_log:={j(\'relay.csv\')}"' in drv
    launch = open(os.path.join(repo, 'real_map', 'launch', 'swarm_realmap.launch.py')).read()
    assert "{'log_csv': LaunchConfiguration('relay_log').perform(context)}" in launch
    sys.path.insert(0, os.path.join(repo, 'real_map'))
    from real_map.relay_logic import wp_log_path
    rundir = str(tmp_path / 'runs' / 'r' / 'attempt_1')
    assert wp_log_path(os.path.join(rundir, 'relay.csv')) == os.path.join(rundir, 'relay_wp.csv')
    assert 'relay_wp.csv' in D.Campaign.VM_FILES


def test_vmcheck_summary_reports_relay_wp_csv(driver, tmp_path, paused):
    _D, _calls, _script = driver
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == 0
    rd = out(tmp_path, 'vmcheck', 'runs', B1_ID, 'attempt_1')
    os.remove(os.path.join(rd, 'events.csv'))
    open(os.path.join(rd, 'relay_wp.csv'), 'w').write('t_ros,drone\n1.0,0\n')
    D.Campaign.vm_summary(_FakeCampaign(out(tmp_path, 'vmcheck')))
    text = open(out(tmp_path, 'vmcheck', 'campaign.log')).read().splitlines()[-2]
    assert 'relay_wp.csv ok' in text and 'events.csv missing' in text


class _FakeCampaign:
    """Just what vm_summary reads, so it can be called on an existing vmcheck folder."""
    VM_FILES = D.Campaign.VM_FILES

    def __init__(self, base):
        self.base = base
        self.attempts = os.path.join(base, 'attempts.csv')
        self.rows = C.vmcheck_rows([C.VMCHECK_MODEL])
        self.log = D.Log(base)
