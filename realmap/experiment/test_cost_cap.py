"""Design v6 section 8: the cost cap from the smoke projection P, set in the freeze manifest
(extra cost_cap_usd), read by the campaign driver and test_request.py; smoke and vmcheck keep $35."""
import csv
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import freeze  # noqa: E402
import run_order as RO  # noqa: E402
import run_stage6 as D  # noqa: E402
from test_campaign_lib import (PROMPT_HASH, attempts_of, campaign_files, common_args, driver,  # noqa: E402,F401
                               metrics, ro_rows, runtime_map)


# ----------------------------------------------------------------- the formula
@pytest.mark.parametrize('p,want', [
    (0.0, (35, 37, True)),
    (27.0, (35, 37, True)),           # 33.75 -> 34 -> at least 35
    (28.0, (35, 37, True)),           # exactly 35
    (30.0, (38, 40, True)),           # 37.5 -> 38
    (38.4, (48, 50, True)),           # 48.0: the largest allowed
    (38.5, (None, None, False)),      # 48.125 -> 49 > 48: stop before freeze
    (100.0, (None, None, False)),
])
def test_cap_from_projection(p, want):
    assert C.cap_from_projection(p) == want
    assert (C.CAP_MIN, C.CAP_MAX, C.CAP_FACTOR, C.OPENROUTER_MARGIN) == (35, 48, 1.25, 2)
    assert C.COST_CAP == 35.00


@pytest.mark.parametrize('v,ok', [(35, True), (48, True), (40, True), (40.5, False), (35.0, True), (47.999, False),
                                  (34, False), (49, False), (48.01, False), ('40', False), (True, False),
                                  (None, False), (float('nan'), False), (float('inf'), False)])
def test_cost_cap_problem(v, ok):
    assert (C.cost_cap_problem(v) is None) == ok


def test_manifest_cost_cap():
    assert C.manifest_cost_cap(None) == (C.COST_CAP, None)
    assert C.manifest_cost_cap({'extra': {'prompt_hash': 'x'}}) == (C.COST_CAP, None)
    assert C.manifest_cost_cap({'extra': {'cost_cap_usd': 40}}) == (40.0, None)
    cap, prob = C.manifest_cost_cap({'extra': {'cost_cap_usd': 49}})
    assert cap is None and 'cost_cap_usd' in prob


# ----------------------------------------------------------------- freeze.py CLI
def freeze_map_file(tmp_path):
    p = tmp_path / 'fmap.json'
    p.write_text(json.dumps({'stage5_yaml': runtime_map()['stage5_yaml']}))
    return str(p)


def test_freeze_cli_writes_cost_cap_into_extra(tmp_path):
    out = str(tmp_path / 'freeze.json')
    rc = freeze.main(['--map', freeze_map_file(tmp_path), '--stop-date', '2099-12-31', '--prompt-hash', PROMPT_HASH,
                      '--cost-cap-usd', '40', '--out', out])
    assert rc == 0
    m = freeze.load_freeze(out)
    assert m['extra'] == {'prompt_hash': PROMPT_HASH, 'cost_cap_usd': 40}
    assert m['stop_date'] == '2099-12-31' and list(m['files']) == ['stage5_yaml']
    assert not m['files']['stage5_yaml']['path'].startswith('/')          # no personal path
    with pytest.raises(SystemExit) as e:                    # review M-6: the cap is required at freeze
        freeze.main(['--map', freeze_map_file(tmp_path), '--stop-date', '2099-12-31', '--prompt-hash', PROMPT_HASH,
                     '--out', str(tmp_path / 'f2.json')])
    assert e.value.code == 2 and not os.path.exists(tmp_path / 'f2.json')


@pytest.mark.parametrize('bad', ['34', '49', 'forty', 'nan', '40.5'])
def test_freeze_cli_rejects_a_cap_outside_35_48(tmp_path, capsys, bad):
    out = str(tmp_path / 'freeze.json')
    rc = freeze.main(['--map', freeze_map_file(tmp_path), '--stop-date', '2099-12-31', '--prompt-hash', PROMPT_HASH,
                      '--cost-cap-usd', bad, '--out', out])
    assert rc == 2 and not os.path.exists(out)
    assert 'cost_cap_usd' in capsys.readouterr().err


# ----------------------------------------------------------------- the driver
def with_cap(tmp_path, rows, cap):
    args = campaign_files(tmp_path, rows)
    fz = args[args.index('--freeze') + 1]
    m = freeze.load_freeze(fz)
    m['extra']['cost_cap_usd'] = cap
    freeze.write_freeze(fz, m)
    return args


def test_driver_uses_the_freeze_cap(driver, tmp_path):
    _D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'cost': 20.0}]
    script[ids[2]] = [{'cost': 19.0}]                     # 39: past $35 but under the frozen $40
    assert D.main(common_args(tmp_path) + with_cap(tmp_path, ro_rows(), 40)) == 0
    assert len(attempts_of(tmp_path)) == 4
    log = open(tmp_path / 'out' / 'campaign.log').read()
    assert 'cost cap $40.00 (freeze extra cost_cap_usd)' in log


def test_driver_stops_at_the_freeze_cap(driver, tmp_path):
    _D, calls, script = driver
    ids = [C.run_id_for(r) for r in ro_rows()]
    script[ids[1]] = [{'cost': 20.0}]
    script[ids[2]] = [{'cost': 20.0}]                     # 40 = the cap
    assert D.main(common_args(tmp_path) + with_cap(tmp_path, ro_rows(), 40)) == D.EXIT_COST
    assert len(attempts_of(tmp_path)) == 3
    log = open(tmp_path / 'out' / 'campaign.log').read()
    assert '>= $40.00' in log and '$35' not in log


@pytest.mark.parametrize('bad', [34, 49, 'forty', None])
def test_driver_invalid_freeze_cap_is_a_freeze_failure(driver, tmp_path, bad):
    _D, calls, _script = driver
    assert D.main(common_args(tmp_path) + with_cap(tmp_path, ro_rows(), bad)) == D.EXIT_FREEZE == 6
    assert calls == []
    assert 'cost_cap_usd' in open(tmp_path / 'out' / 'campaign.log').read()


def test_freeze_problems_validates_the_cap(tmp_path):
    args = with_cap(tmp_path, ro_rows(), 49)
    m = freeze.load_freeze(args[args.index('--freeze') + 1])
    fmap = json.load(open(args[args.index('--freeze-map') + 1]))
    assert any('cost_cap_usd' in p for p in C.freeze_problems(m, fmap))


def test_smoke_and_vmcheck_keep_35(driver, tmp_path):
    _D, calls, script = driver
    script['Proposed_RM6_factory_hitech_T15_s901__gpt-4.1-mini'] = [{'cost': 34.0}]
    script['Proposed_RM6_factory_hitech_T15_s902__gpt-4.1-mini'] = [{'cost': 2.0}]
    assert D.main(common_args(tmp_path) + ['--smoke', '--models', 'gpt-4.1-mini', 'deepseek-chat']) == D.EXIT_COST
    assert len(calls) == 2
    assert '>= $35.00' in open(tmp_path / 'out' / 'smoke' / 'campaign.log').read()
    script['Proposed_RM6_factory_hitech_T15_s999__claude-sonnet-4.6'] = [{'cost': 36.0}]
    assert D.main(common_args(tmp_path) + ['--vmcheck']) == D.EXIT_COST
    assert '>= $35.00' in open(tmp_path / 'out' / 'vmcheck' / 'campaign.log').read()


def test_no_fixed_35_left_in_messages():
    for name in ('run_stage6.py', 'test_request.py'):
        src = open(os.path.join(HERE, name)).read()
        assert '$35 cap' not in src and 'cost cap ($35)' not in src, name


# ----------------------------------------------------------------- test_request.py
def test_test_request_reads_the_freeze_cap(tmp_path):
    import test_request as T
    from test_test_request import CONFIG, M1, SCENES, backend
    os.makedirs(tmp_path / 'out')
    C.save_state(str(tmp_path / 'out' / 'campaign_state.json'),
                 {'cost_total': 0.0, 'updated_at': '', 'runs': {'runs/x/attempt_1': 36.0}})
    base = ['--models', M1, '--out', str(tmp_path / 'out'), '--config', CONFIG, '--scene-root', SCENES]
    assert T.main(base, backend=backend({M1: [('ok', 1.0, 0.0)] * 2})) == T.EXIT_COST       # default $35
    fz = tmp_path / 'freeze.json'
    for cap, want in ((40, 0), (49, 6), ('x', 6)):
        freeze.write_freeze(str(fz), {'stop_date': '2099-12-31', 'files': {}, 'extra': {'cost_cap_usd': cap}})
        assert T.main(base + ['--freeze', str(fz)], backend=backend({M1: [('ok', 1.0, 0.0)] * 2})) == want, cap
    assert 'cost cap $40.00' in open(tmp_path / 'out' / 'campaign.log').read()


# ----------------------------------------------------------------- cost_projection.py
def smoke_dir(tmp_path, costs, name='smoke'):
    """costs: {slug: [final-attempt cost per smoke run]}; adds a non-final attempt that must be ignored."""
    base = tmp_path / name
    base.mkdir()
    rows = []
    for slug, cs in costs.items():
        for k, c in enumerate(cs):
            rid = f'Proposed_RM6_factory_hitech_T15_s{901 + k}__{slug}'
            if k == 0:
                rows.append({'run_id': rid, 'block': 0, 'attempt': 1, 'reason': 'abort', 'retry': 1, 'final': 0,
                             'cost': 9.0, 'wall_s': 1, 'terminal': 'ABORT', 'rundir': f'runs/{rid}/attempt_1',
                             'started_at': 'x'})
            rows.append({'run_id': rid, 'block': 0, 'attempt': 2 if k == 0 else 1, 'reason': 'ok', 'retry': 0,
                         'final': 1, 'cost': c, 'wall_s': 1, 'terminal': 'COMPLETE',
                         'rundir': f'runs/{rid}/attempt_x', 'started_at': 'x'})
    for r in rows:
        C.append_attempt(str(base / 'attempts.csv'), r)
    return str(base)


def test_projection_ok(tmp_path, capsys):
    import cost_projection as P
    costs = {m: [0.01, 0.03] for m in RO.DEFAULT_MODELS}
    costs['claude-sonnet-4.6'] = [0.2, 0.2]                     # mean 0.2 -> 24.0
    d = smoke_dir(tmp_path, costs)
    before = sorted(os.listdir(d))
    assert P.main([d]) == 0
    out = capsys.readouterr().out
    assert sorted(os.listdir(d)) == before                      # print-only
    # P = 0.2 * 120 + 6 * 0.02 * 120 = 24 + 14.4 = 38.4 -> cap 48, OpenRouter 50
    assert 'P = $38.40' in out and 'driver cap $48' in out and 'OpenRouter limit $50' in out
    assert '--cost-cap-usd 48' in out and 'OK' in out
    assert 'claude-sonnet-4.6' in out and '0.2000' in out


def test_projection_stop(tmp_path, capsys):
    import cost_projection as P
    costs = {m: [0.02, 0.02] for m in RO.DEFAULT_MODELS}
    costs['claude-sonnet-4.6'] = [0.2, 0.2025]                 # 24.15 + 14.4 = 38.55 -> 49 > 48
    assert P.main([smoke_dir(tmp_path, costs)]) == 1
    out = capsys.readouterr().out
    assert 'STOP' in out and 'deviation' in out and '--cost-cap-usd' not in out


def test_projection_missing_model_and_out_csv(tmp_path, capsys):
    import cost_projection as P
    costs = {m: [0.01, 0.01] for m in RO.DEFAULT_MODELS[:6]}
    assert P.main([smoke_dir(tmp_path, costs)]) == 2
    assert RO.DEFAULT_MODELS[6] in capsys.readouterr().err
    costs = {m: [0.01, 0.01] for m in RO.DEFAULT_MODELS}
    d = smoke_dir(tmp_path, costs, 'smoke2')
    out = str(tmp_path / 'proj.csv')
    assert P.main([d, '--out-csv', out]) == 0
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert [r['slug'] for r in rows] == list(RO.DEFAULT_MODELS) + ['TOTAL']
    assert rows[0]['runs'] == '2' and rows[0]['mean_cost'] == '0.010000' and rows[0]['projected'] == '1.2000'
    assert rows[-1]['projected'] == '8.4000' and rows[-1]['cap'] == '35' and rows[-1]['openrouter_limit'] == '37'


# ----------------------------------------------------------------- final pre-smoke review I-2 / M-5: P per deciding runs
def _proj_csv(path):
    with open(path) as f:
        return {r['slug']: r for r in csv.DictReader(f)}


def test_projection_pool_adds_the_resmoke_runs_of_that_model(tmp_path, capsys):
    import cost_projection as P
    first = smoke_dir(tmp_path, {m: [0.01, 0.01] for m in RO.DEFAULT_MODELS})
    again = smoke_dir(tmp_path, {'gpt-4.1-mini': [0.05, 0.05]}, 'resmoke')
    out = str(tmp_path / 'p.csv')
    assert P.main([first, '--pool', f'gpt-4.1-mini={again}', '--out-csv', out]) == 0
    rows = _proj_csv(out)
    assert rows['gpt-4.1-mini']['runs'] == '4' and rows['gpt-4.1-mini']['mean_cost'] == '0.030000'
    assert rows['deepseek-chat']['runs'] == '2'
    assert rows['gpt-4.1-mini']['sources'].count(';') == 1 and rows['deepseek-chat']['sources'].count(';') == 0
    text = capsys.readouterr().out
    assert 'resmoke' in text


def test_projection_replace_uses_only_the_new_folder_for_that_model(tmp_path):
    import cost_projection as P
    costs = {m: [0.01, 0.01] for m in RO.DEFAULT_MODELS if m != 'gpt-oss-120b'}
    costs['gpt-oss-120b'] = [9.0]                     # pause-capped or temperature-0 runs: not used
    first = smoke_dir(tmp_path, costs)
    t1 = smoke_dir(tmp_path, {'gpt-oss-120b': [0.02, 0.04]}, 't1')
    out = str(tmp_path / 'p.csv')
    assert P.main([first, '--replace', f'gpt-oss-120b={t1}', '--out-csv', out]) == 0
    rows = _proj_csv(out)
    assert rows['gpt-oss-120b']['runs'] == '2' and rows['gpt-oss-120b']['mean_cost'] == '0.030000'
    assert rows['gpt-oss-120b']['sources'].endswith('t1')
    assert rows['TOTAL']['projected'] == f"{(6 * 0.01 + 0.03) * 120:.4f}"


def test_projection_replace_rescues_a_model_without_final_attempts(tmp_path):
    import cost_projection as P
    first = smoke_dir(tmp_path, {m: [0.01, 0.01] for m in RO.DEFAULT_MODELS[:6]})
    again = smoke_dir(tmp_path, {RO.DEFAULT_MODELS[6]: [0.01, 0.01]}, 'again')
    assert P.main([first]) == 2
    assert P.main([first, '--replace', f'{RO.DEFAULT_MODELS[6]}={again}']) == 0


def test_projection_models_lists_the_campaign_models(tmp_path):
    import cost_projection as P
    first = smoke_dir(tmp_path, {m: [0.01, 0.01] for m in RO.DEFAULT_MODELS[:6]})
    out = str(tmp_path / 'p.csv')
    assert P.main([first, '--models', *RO.DEFAULT_MODELS[:6], '--out-csv', out]) == 0
    assert list(_proj_csv(out)) == list(RO.DEFAULT_MODELS[:6]) + ['TOTAL']


@pytest.mark.parametrize('bad', [['--pool', 'gpt-4.1-mini'], ['--pool', 'no-such-model=x'],
                                 ['--pool', 'gpt-4.1-mini=A', '--replace', 'gpt-4.1-mini=B'],
                                 ['--replace', 'gpt-4.1-mini=/nonexistent']])
def test_projection_bad_pool_or_replace_is_a_usage_error(tmp_path, bad):
    import cost_projection as P
    first = smoke_dir(tmp_path, {m: [0.01, 0.01] for m in RO.DEFAULT_MODELS})
    assert P.main([first] + bad) == 2


def test_projection_prints_runs_and_public_source_paths(tmp_path, capsys, monkeypatch):
    import cost_projection as P
    home = tmp_path / 'hm'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    first = smoke_dir(home, {m: [0.01, 0.01] for m in RO.DEFAULT_MODELS})
    again = smoke_dir(home, {'gpt-4.1-mini': [0.01, 0.01]}, 'resmoke')
    assert P.main([first, '--pool', f'gpt-4.1-mini={again}']) == 0
    text = capsys.readouterr().out
    assert '~/smoke;~/resmoke' in text and str(home) not in text
    line = [l for l in text.splitlines() if l.startswith('gpt-4.1-mini')][0]
    assert ' 4 ' in line



# ----------------------------------------------------------------- final pre-smoke review I-5: --extra-json
def freeze_args(tmp_path, *extra):
    return ['--map', freeze_map_file(tmp_path), '--stop-date', '2099-12-31', '--prompt-hash', PROMPT_HASH,
            '--cost-cap-usd', '40', '--out', str(tmp_path / 'freeze.json'), *extra]


def test_freeze_extra_json_is_merged(tmp_path):
    xj = tmp_path / 'extra.json'
    xj.write_text(json.dumps({'vm': {'vcpu': 6, 'ram_gb': 11, 'nproc': 6}, 'gpt_oss_temperature': 1.0,
                              'r': {'version': '4.3.3'}}))
    assert freeze.main(freeze_args(tmp_path, '--extra-json', str(xj))) == 0
    m = freeze.load_freeze(str(tmp_path / 'freeze.json'))
    assert m['extra'] == {'prompt_hash': PROMPT_HASH, 'cost_cap_usd': 40, 'vm': {'vcpu': 6, 'ram_gb': 11, 'nproc': 6},
                          'gpt_oss_temperature': 1.0, 'r': {'version': '4.3.3'}}


@pytest.mark.parametrize('content', [json.dumps({'prompt_hash': 'x'}), json.dumps({'cost_cap_usd': 41}),
                                     json.dumps([1, 2]), '{not json', None])
def test_freeze_extra_json_rejected(tmp_path, capsys, content):
    xj = tmp_path / 'extra.json'
    if content is not None:
        xj.write_text(content)
    assert freeze.main(freeze_args(tmp_path, '--extra-json', str(xj))) == 2
    assert not os.path.exists(tmp_path / 'freeze.json')
    assert 'extra' in capsys.readouterr().err


def test_driver_rejects_a_non_integer_frozen_cap(driver, tmp_path):
    _D, calls, _script = driver
    assert D.main(common_args(tmp_path) + with_cap(tmp_path, ro_rows(), 40.5)) == D.EXIT_FREEZE
    assert calls == []


# ----------------------------------------------------------------- re-check m-5: --replace several folders
def test_projection_replace_twice_uses_the_union_of_those_folders_only(tmp_path):
    import cost_projection as P
    m = 'gpt-4.1-mini'
    costs = {x: [0.01, 0.01] for x in RO.DEFAULT_MODELS}
    costs[m] = [9.0, 9.0]                                   # first smoke of m: a system failure, not used
    first = smoke_dir(tmp_path, costs)
    sys_m = smoke_dir(tmp_path, {m: [0.02, 0.02]}, f'sys_{m}')
    resm = smoke_dir(tmp_path, {m: [0.04, 0.04]}, f'resmoke_{m}')
    out = str(tmp_path / 'p.csv')
    assert P.main([first, '--replace', f'{m}={sys_m}', '--replace', f'{m}={resm}', '--out-csv', out]) == 0
    r = _proj_csv(out)[m]
    assert r['runs'] == '4' and r['mean_cost'] == '0.030000'
    assert r['sources'].split(';') == [C.freeze.public_path(sys_m), C.freeze.public_path(resm)]


@pytest.mark.parametrize('bad', ['pool_then_replace', 'replace_then_pool', 'pool_twice', 'same_dir_twice',
                                 'not_in_models'])
def test_projection_replace_twice_rules(tmp_path, bad):
    import cost_projection as P
    m = 'gpt-4.1-mini'
    first = smoke_dir(tmp_path, {x: [0.01, 0.01] for x in RO.DEFAULT_MODELS})
    a = smoke_dir(tmp_path, {m: [0.01, 0.01]}, 'a')
    b = smoke_dir(tmp_path, {m: [0.01, 0.01]}, 'b')
    args = {'pool_then_replace': ['--pool', f'{m}={a}', '--replace', f'{m}={b}'],
            'replace_then_pool': ['--replace', f'{m}={a}', '--pool', f'{m}={b}'],
            'pool_twice': ['--pool', f'{m}={a}', '--pool', f'{m}={b}'],
            'same_dir_twice': ['--replace', f'{m}={a}', '--replace', f'{m}={a}'],
            'not_in_models': ['--models', *[x for x in RO.DEFAULT_MODELS if x != m], '--replace', f'{m}={a}',
                              '--replace', f'{m}={b}']}[bad]
    assert P.main([first] + args) == 2


def test_projection_usage_shows_replace_twice():
    import cost_projection as P
    assert ('--replace m=$HOME/drone_ws/stage6_smoke/sys_m/smoke --replace m=$HOME/drone_ws/stage6_smoke/resmoke_m/smoke'
            in ' '.join(P.__doc__.replace('\\\n', ' ').split()))
