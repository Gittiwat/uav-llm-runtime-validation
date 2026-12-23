import csv
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import smoke_check as S  # noqa: E402


def run(**kw):
    row = {'terminal_event': 'COMPLETE', 'n_calls_ok': 10, 'n_llm_calls': 10, 'n_proposals': 10,
           'n_parse_fail': 0, 'n_shape_fail': 0, 'n_timeouts': 0,
           'served_providers': json.dumps({'Anthropic': 10}), 'wall_s': 100.0}
    row.update(kw)
    return row


def ev(rows, primary='Anthropic'):
    return S.evaluate_model(rows, primary)


def test_all_good_passes():
    r = ev([run(), run(wall_s=140.0)])
    assert r['pass'] is True and r['failed'] == []
    assert r['runs'] == 2 and r['complete'] == 2 and r['calls'] == 20 and r['ok_calls'] == 20
    assert r['wall_mean'] == pytest.approx(120.0)
    assert r['primary_served'] == 20


def test_missing_runs():
    r = ev([run()])
    assert not r['pass'] and r['failed'] == ['missing runs']
    assert not ev([])['pass']


def test_rule1_not_complete():
    r = ev([run(), run(terminal_event='ABORT')])
    assert not r['pass'] and any(f.startswith('1') for f in r['failed'])
    assert r['complete'] == 1


def test_rule2_run_without_ok_call():
    r = ev([run(), run(n_calls_ok=0, n_timeouts=0)])
    assert any(f.startswith('2') for f in r['failed'])


def test_rule3_primary_not_served():
    other = json.dumps({'DeepInfra': 10})
    r = ev([run(served_providers=other), run(served_providers=other)])
    assert any(f.startswith('3') for f in r['failed'])
    # one call across both runs is enough
    mixed = json.dumps({'DeepInfra': 9, 'Anthropic': 1})
    assert not any(f.startswith('3') for f in ev([run(served_providers=other), run(served_providers=mixed)])['failed'])


def test_rule3_unknown_primary_fails():
    r = ev([run(), run()], '')
    assert any(f.startswith('3') for f in r['failed'])


def test_rule4_timeouts_boundary():
    # 1 of 20 = 5% passes, 2 of 20 = 10% fails
    assert ev([run(n_timeouts=1), run()])['pass']
    r = ev([run(n_timeouts=2), run()])
    assert any(f.startswith('4') for f in r['failed']) and r['timeout_pct'] == pytest.approx(10.0)


def test_rule5_parse_shape_boundary():
    assert ev([run(n_parse_fail=1), run()])['pass']
    assert ev([run(n_parse_fail=1), run(n_shape_fail=1)])['pass'] is False
    r = ev([run(n_parse_fail=1, n_shape_fail=1), run()])
    assert any(f.startswith('5') for f in r['failed']) and r['parse_shape_pct'] == pytest.approx(10.0)


def test_calls_denominator_is_max_of_calls_and_proposals():
    # only 12 completed calls but 20 proposals (timeouts count as proposals): 1 timeout of 20 = 5%
    r = ev([run(n_llm_calls=12, n_proposals=20, n_timeouts=1), run(n_llm_calls=0, n_proposals=0, n_calls_ok=1)])
    assert r['calls'] == 20 + 0 and r['pass']


def test_blank_strings_tolerated():
    r = ev([run(n_parse_fail='', n_shape_fail='', n_timeouts='', served_providers=''), run()])
    assert r['pass']


def test_missing_metrics_row_counts_as_incomplete():
    r = ev([run(), None])
    assert not r['pass'] and any(f.startswith('1') for f in r['failed'])


# ---------------------------------------------------------------- collection from a smoke dir
def make_smoke(tmp_path, specs, name='smoke'):
    """specs: list of (slug, seed, attempt, final, wall)."""
    base = tmp_path / name
    base.mkdir()
    rows = []
    for slug, seed, att, final, wall in specs:
        rid = f'Proposed_RM6_factory_hitech_T15_s{seed}__{slug}'
        rd = base / 'runs' / rid / f'attempt_{att}'
        rd.mkdir(parents=True)
        (rd / 'plan.json').write_text(json.dumps({'llm': {'slug': slug}}))
        (rd / 'events.csv').write_text(f'{rid},{att}\n')
        rows.append({'run_id': rid, 'block': 0, 'attempt': att, 'reason': 'ok', 'retry': 0,
                     'final': int(final), 'cost': 0, 'wall_s': wall, 'terminal': 'COMPLETE',
                     'rundir': os.path.relpath(rd, base), 'started_at': 'x'})
    with open(base / 'attempts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=C.ATTEMPT_COLS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return str(base)


def test_collect_uses_final_attempt_only(tmp_path):
    base = make_smoke(tmp_path, [('m1', 901, 1, False, 10), ('m1', 901, 2, True, 20), ('m1', 902, 1, True, 30)])
    seen = []

    def fake(ev, cfg, crash, **kw):
        seen.append(os.path.relpath(ev, base))
        return run()
    by = S.collect(base, {}, fake)
    assert sorted(by) == ['m1'] and len(by['m1']) == 2
    assert sorted(m['wall_s'] for m in by['m1']) == [20.0, 30.0]
    assert not any('attempt_1' in s and '901' in s for s in seen)


def test_main_writes_csv_and_exit_codes(tmp_path, capsys):
    base = make_smoke(tmp_path, [('claude-sonnet-4.6', 901, 1, True, 10), ('claude-sonnet-4.6', 902, 1, True, 30),
                                 ('gpt-4.1-mini', 901, 1, True, 5)])
    cfg = tmp_path / 's5.yaml'
    cfg.write_text('llm_profiles:\n  claude-sonnet-4.6: {primary_display: Anthropic}\n'
                   '  gpt-4.1-mini: {primary_display: OpenAI}\n')
    rc = S.main([base, '--config', str(cfg)], compute_run=lambda *a, **k: run())
    out = capsys.readouterr().out
    assert rc == 1 and 'PASS' in out and 'FAIL' in out and 'missing runs' in out
    with open(os.path.join(base, 'smoke_check.csv')) as f:
        rows = {r['slug']: r for r in csv.DictReader(f)}
    assert rows['claude-sonnet-4.6']['result'] == 'PASS' and rows['gpt-4.1-mini']['result'] == 'FAIL'
    assert float(rows['claude-sonnet-4.6']['wall_s_mean']) == 20.0


def test_main_all_pass_exit_0(tmp_path, monkeypatch):
    monkeypatch.setattr(S.RO, 'DEFAULT_MODELS', ['m'])
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    cfg = tmp_path / 's5.yaml'
    cfg.write_text('llm_profiles:\n  m: {primary_display: Anthropic}\n')
    assert S.main([base, '--config', str(cfg)], compute_run=lambda *a, **k: run()) == 0


def test_model_with_no_runs_listed_as_missing(tmp_path, capsys):
    import run_order as RO
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    cfg = tmp_path / 's5.yaml'
    cfg.write_text('llm_profiles:\n  m: {primary_display: Anthropic}\n')
    assert S.main([base, '--config', str(cfg)], compute_run=lambda *a, **k: run()) == 1
    with open(os.path.join(base, 'smoke_check.csv')) as f:
        rows = {r['slug']: r for r in csv.DictReader(f)}
    assert set(RO.DEFAULT_MODELS) <= set(rows) and rows[RO.DEFAULT_MODELS[0]]['failed_rules'] == 'missing runs'


# ---------------------------------------------------------------- design v5: transport errors and cut attempts
def cutrec(n_proposals, n_llm_errors, capped=False):
    return {'n_proposals': n_proposals, 'n_llm_errors': n_llm_errors, 'capped': capped}


def test_rule6_transport_errors_boundary():
    # 1 of 20 = 5% passes, 2 of 20 = 10% fails
    assert ev([run(n_llm_errors=1), run()])['pass']
    r = ev([run(n_llm_errors=2), run()])
    assert any(f.startswith('6') for f in r['failed']) and r['transport_pct'] == pytest.approx(10.0)


def test_rule6_counts_calls_of_cut_attempts_in_numerator_and_denominator():
    rows = [run(n_llm_calls=19, n_proposals=19, n_calls_ok=19), run(n_llm_calls=19, n_proposals=19, n_calls_ok=19)]
    # 2 errors in a cut attempt with 2 calls: 2 / (38 + 2) = 5.0% passes (2 / 38 = 5.3% would fail)
    r = S.evaluate_model(rows, 'Anthropic', cuts=[cutrec(2, 2)])
    assert r['calls_with_cuts'] == 40 and r['transport_errors'] == 2
    assert r['transport_pct'] == pytest.approx(5.0) and r['pass']
    # one more cut call with an error: 3 / 41 = 7.3% fails
    r = S.evaluate_model(rows, 'Anthropic', cuts=[cutrec(2, 2), cutrec(1, 1)])
    assert any(f.startswith('6') for f in r['failed'])
    # the other criteria keep the final runs only
    assert r['calls'] == 38 and r['timeout_pct'] == 0.0


def test_rule7_stopped_by_the_pause_cap_fails():
    r = S.evaluate_model([run(), run()], 'Anthropic', cuts=[cutrec(2, 2, capped=True)])
    assert any(f.startswith('7') for f in r['failed']) and not r['pass']


def write_cut_dir(base, rid, name, statuses):
    d = base / 'runs' / rid / name
    d.mkdir(parents=True)
    with open(d / 'events.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['event_type', 'extra'])
        w.writeheader()
        for st in statuses:
            call = {'status': st}
            if st == 'llm_error':
                call['error'] = 'LLMTransportError: HTTP 503 after 3 attempt(s)'
            w.writerow({'event_type': 'PROPOSAL', 'extra': json.dumps({'call': call})})
    return os.path.relpath(d, base)


def test_collect_cuts_reads_cut_attempts_and_the_cut_folders(tmp_path):
    base = tmp_path / 'smoke'
    base.mkdir()
    rid = 'Proposed_RM6_factory_hitech_T15_s901__m1'
    d1 = write_cut_dir(base, rid, 'attempt_1_outagecut1', ['llm_error', 'llm_error', 'timeout'])
    rows = [{'run_id': rid, 'block': 0, 'cond': 'Proposed', 'model': 'm1', 'attempt': 1, 'reason': 'outage',
             'n_proposals': 99, 'n_llm_errors': 99, 'wait_index': 1, 'cut_dir': d1},     # folder wins
            {'run_id': rid, 'block': 0, 'cond': 'Proposed', 'model': 'm1', 'attempt': 1, 'reason': 'outage',
             'n_proposals': 4, 'n_llm_errors': 4, 'wait_index': 7, 'cut_dir': 'runs/x/gone'},  # no folder: csv
            {'run_id': 'r2', 'block': 0, 'cond': 'Proposed', 'model': 'm2', 'attempt': 1, 'reason': 'http4xx',
             'n_proposals': 1, 'n_llm_errors': 1, 'wait_index': '', 'cut_dir': 'runs/y/gone'}]
    for r in rows:
        C.append_cut(str(base / 'cut_attempts.csv'), r)
    got = S.collect_cuts(str(base))
    assert got['m1'] == [cutrec(3, 2, False), cutrec(4, 4, True)]
    assert got['m2'] == [cutrec(1, 1, False)]
    assert S.collect_cuts(str(tmp_path)) == {}


def test_main_reports_transport_and_cut_calls(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S.RO, 'DEFAULT_MODELS', ['m'])
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    d = write_cut_dir(tmp_path / 'smoke', 'Proposed_RM6_factory_hitech_T15_s901__m', 'attempt_1_outagecut5',
                      ['llm_error'] * 3)
    C.append_cut(os.path.join(base, 'cut_attempts.csv'),
                 {'run_id': 'x', 'model': 'm', 'reason': 'outage', 'wait_index': 1, 'cut_dir': d})
    cfg = tmp_path / 's5.yaml'
    cfg.write_text('llm_profiles:\n  m: {primary_display: Anthropic}\n')
    assert S.main([base, '--config', str(cfg)], compute_run=lambda *a, **k: run()) == 1   # 3 / 23 = 13%
    with open(os.path.join(base, 'smoke_check.csv')) as f:
        row = next(csv.DictReader(f))
    assert row['transport_pct'] == '13.0' and row['cut_calls'] == '3'
    assert '6 transport errors' in row['failed_rules']


def test_main_notes_when_every_model_hit_the_pause_cap(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S.RO, 'DEFAULT_MODELS', ['m'])
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    C.append_cut(os.path.join(base, 'cut_attempts.csv'),
                 {'run_id': 'x', 'model': 'm', 'reason': 'outage', 'wait_index': 7, 'n_proposals': 0,
                  'n_llm_errors': 0, 'cut_dir': 'runs/x/gone'})
    cfg = tmp_path / 's5.yaml'
    cfg.write_text('llm_profiles:\n  m: {primary_display: Anthropic}\n')
    assert S.main([base, '--config', str(cfg)], compute_run=lambda *a, **k: run()) == 1
    assert 'every model was stopped by the outage pause cap' in capsys.readouterr().out



# ---------------------------------------------------------------- design v6 section 10: --models and --pool
def cfg_file(tmp_path, *slugs):
    p = tmp_path / 's5.yaml'
    p.write_text('llm_profiles:\n' + ''.join(f'  {m}: {{primary_display: Anthropic}}\n' for m in slugs))
    return str(p)


def runs_15(timeouts_by_path):
    """compute_run stand-in: 15 calls per run; timeouts from the first matching path fragment."""
    def fake(ev, cfg, crash, **kw):
        t = next((v for k, v in timeouts_by_path.items() if k in ev), 0)
        return run(n_calls_ok=15 - t, n_llm_calls=15 - t, n_proposals=15, n_timeouts=t,
                   served_providers=json.dumps({'Anthropic': 15 - t}))
    return fake


def read_rows(path):
    with open(path) as f:
        return {r['slug']: r for r in csv.DictReader(f)}


def test_models_option_judges_only_those_models(tmp_path, capsys):
    base = make_smoke(tmp_path, [('m1', 901, 1, True, 1), ('m1', 902, 1, True, 1), ('m2', 901, 1, True, 1)])
    rc = S.main([base, '--config', cfg_file(tmp_path, 'm1', 'm2'), '--models', 'm1'], compute_run=lambda *a, **k: run())
    assert rc == 0
    rows = read_rows(os.path.join(base, 'smoke_check.csv'))
    assert list(rows) == ['m1'] and rows['m1']['result'] == 'PASS'
    assert 'missing runs' not in capsys.readouterr().out


def test_without_models_option_behaviour_is_unchanged(tmp_path):
    import run_order as RO
    base = make_smoke(tmp_path, [('m1', 901, 1, True, 1), ('m1', 902, 1, True, 1)])
    assert S.main([base, '--config', cfg_file(tmp_path, 'm1')], compute_run=lambda *a, **k: run()) == 1
    assert set(RO.DEFAULT_MODELS) | {'m1'} == set(read_rows(os.path.join(base, 'smoke_check.csv')))


def two_dirs(tmp_path, second=((901, True), (902, True))):
    first = make_smoke(tmp_path, [('m', 901, 1, True, 10), ('m', 902, 1, True, 20)], 'smoke')
    again = make_smoke(tmp_path, [('m', seed, 1, fin, 30) for seed, fin in second], 'smoke2')
    return first, again


def test_pooled_timeouts_pass_over_four_runs_but_fail_over_the_first_two(tmp_path):
    first, again = two_dirs(tmp_path)
    fake = runs_15({os.sep + 'smoke' + os.sep + 'runs' + os.sep + 'Proposed_RM6_factory_hitech_T15_s901': 2})
    cfg = cfg_file(tmp_path, 'm')
    assert S.main([first, '--config', cfg, '--models', 'm'], compute_run=fake) == 1      # 2 of 30 = 6.7%
    alone = read_rows(os.path.join(first, 'smoke_check.csv'))['m']
    assert alone['timeout_pct'] == '6.7' and '4 timeouts' in alone['failed_rules']
    out = str(tmp_path / 'pooled.csv')
    assert S.main([first, '--pool', again, '--config', cfg, '--models', 'm', '--out-csv', out],
                  compute_run=fake) == 0                                                  # 2 of 60 = 3.3%
    pooled = read_rows(out)['m']
    assert pooled['runs'] == '4' and pooled['calls'] == '60' and pooled['timeout_pct'] == '3.3'
    assert pooled['result'] == 'PASS' and pooled['n_runs_required'] == '4'
    assert pooled['smoke_dirs'].count(';') == 1


def test_pooled_default_output_goes_to_the_second_dir_and_keeps_the_first_verdict(tmp_path):
    first, again = two_dirs(tmp_path)
    cfg = cfg_file(tmp_path, 'm')
    S.main([first, '--config', cfg, '--models', 'm'], compute_run=lambda *a, **k: run())
    before = open(os.path.join(first, 'smoke_check.csv')).read()
    assert S.main([first, '--pool', again, '--config', cfg, '--models', 'm'], compute_run=lambda *a, **k: run()) == 0
    assert open(os.path.join(first, 'smoke_check.csv')).read() == before
    rows = read_rows(os.path.join(again, 'smoke_check_pooled.csv'))
    assert rows['m']['runs'] == '4' and rows['m']['n_runs_required'] == '4'
    assert not os.path.exists(os.path.join(first, 'smoke_check_pooled.csv'))


def test_pooled_every_run_must_complete_and_have_an_ok_call(tmp_path):
    first, again = two_dirs(tmp_path)
    cfg = cfg_file(tmp_path, 'm')

    def fake(ev, cfg_, crash, **kw):
        if 'smoke2' in ev and 's902' in ev:
            return run(n_calls_ok=0, terminal_event='ABORT')
        return run()
    assert S.main([first, '--pool', again, '--config', cfg, '--models', 'm'], compute_run=fake) == 1
    r = read_rows(os.path.join(again, 'smoke_check_pooled.csv'))['m']
    assert '1 not complete (3/4)' in r['failed_rules'] and '2 a run has no ok call' in r['failed_rules']


def test_pooled_pause_cap_in_either_dir_fails(tmp_path):
    first, again = two_dirs(tmp_path)
    C.append_cut(os.path.join(again, 'cut_attempts.csv'),
                 {'run_id': 'x', 'model': 'm', 'reason': 'outage', 'wait_index': 7, 'n_proposals': 1,
                  'n_llm_errors': 1, 'cut_dir': 'runs/x/gone'})
    cfg = cfg_file(tmp_path, 'm')
    assert S.main([first, '--pool', again, '--config', cfg, '--models', 'm'], compute_run=lambda *a, **k: run()) == 1
    r = read_rows(os.path.join(again, 'smoke_check_pooled.csv'))['m']
    assert '7 stopped by the outage pause cap' in r['failed_rules'] and r['pause_cap'] == '1'
    assert r['cut_attempts'] == '1' and r['cut_calls'] == '1'


def test_pooled_missing_run(tmp_path):
    first, again = two_dirs(tmp_path, second=((901, True),))
    cfg = cfg_file(tmp_path, 'm')
    assert S.main([first, '--pool', again, '--config', cfg, '--models', 'm'], compute_run=lambda *a, **k: run()) == 1
    r = read_rows(os.path.join(again, 'smoke_check_pooled.csv'))['m']
    assert r['runs'] == '3' and r['failed_rules'] == 'missing runs'


def test_pool_with_the_same_dir_twice_is_a_usage_error(tmp_path, capsys):
    first, _again = two_dirs(tmp_path)
    assert S.main([first, '--pool', first, '--config', cfg_file(tmp_path, 'm')], compute_run=lambda *a, **k: run()) == 2


def test_docstring_shows_both_vm_usages():
    doc = S.__doc__
    assert '--models gpt-oss-120b' in doc and '--pool ' in doc
    assert '--config ~/drone_ws/src/llm_orchestrator/config/stage5.yaml' in doc


def test_driver_docstring_says_smoke_has_no_prompt_hash_check():
    import run_stage6 as D
    doc = ' '.join(D.__doc__.split()).lower()
    assert 'smoke has no freeze, so prompt_hash is not checked during smoke' in doc


# ---------------------------------------------------------------- final pre-smoke review M-11 / M-5
def set_hash(base, slug, seed, att, *hashes, sub=None):
    rd = os.path.join(base, 'runs', f'Proposed_RM6_factory_hitech_T15_s{seed}__{slug}', sub or f'attempt_{att}')
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, 'events.csv'), 'w') as f:
        f.write('time,event_type,prompt_hash\n' + ''.join(f'{i}.0,PROPOSAL,{h}\n' for i, h in enumerate(hashes)))
    return os.path.relpath(rd, base)


def test_prompt_hashes_column_and_no_warning_for_the_expected_hash(tmp_path, capsys):
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    set_hash(base, 'm', 901, 1, '83c771cd691b', '83c771cd691b')
    set_hash(base, 'm', 902, 1, '83c771cd691b')
    assert S.EXPECTED_PROMPT_HASH == '83c771cd691b'
    assert S.main([base, '--config', cfg_file(tmp_path, 'm'), '--models', 'm'], compute_run=lambda *a, **k: run()) == 0
    assert read_rows(os.path.join(base, 'smoke_check.csv'))['m']['prompt_hashes'] == '83c771cd691b'
    assert 'WARNING' not in capsys.readouterr().out


def test_other_prompt_hash_in_a_run_or_a_cut_attempt_warns_but_does_not_change_the_result(tmp_path, capsys):
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    set_hash(base, 'm', 901, 1, '83c771cd691b')
    set_hash(base, 'm', 902, 1, '83c771cd691b')
    d = set_hash(base, 'm', 901, 1, '0123456789ab', sub='attempt_1_outagecut5')
    C.append_cut(os.path.join(base, 'cut_attempts.csv'), {'run_id': 'x', 'model': 'm', 'reason': 'outage',
                                                          'wait_index': 1, 'cut_dir': d})
    assert S.main([base, '--config', cfg_file(tmp_path, 'm'), '--models', 'm'], compute_run=lambda *a, **k: run()) == 0
    row = read_rows(os.path.join(base, 'smoke_check.csv'))['m']
    assert row['prompt_hashes'] == '0123456789ab;83c771cd691b' and row['result'] == 'PASS'
    out = capsys.readouterr().out
    warn = [l for l in out.splitlines() if l.startswith('WARNING')]
    assert len(warn) == 1 and 'm' in warn[0] and '0123456789ab' in warn[0] and '83c771cd691b' in warn[0]
    assert S.main([base, '--config', cfg_file(tmp_path, 'm'), '--models', 'm', '--expect-prompt-hash',
                   '0123456789ab'], compute_run=lambda *a, **k: run()) == 0
    assert 'WARNING' in capsys.readouterr().out            # now 83c771cd691b is the unexpected one


def test_docstring_shows_the_pause_capped_model_judged_on_its_resmoke_alone():
    doc = ' '.join(S.__doc__.split())
    assert 'stopped by the pause cap' in doc and 'judged on its re-smoke folder alone (no --pool)' in doc


# ---------------------------------------------------------------- re-check m-6: empty prompt_hash as in the campaign
def test_empty_prompt_hash_in_a_run_warns_and_shows_as_empty(tmp_path, capsys):
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    set_hash(base, 'm', 901, 1, '83c771cd691b', '')
    set_hash(base, 'm', 902, 1, '83c771cd691b')
    assert S.main([base, '--config', cfg_file(tmp_path, 'm'), '--models', 'm'], compute_run=lambda *a, **k: run()) == 0
    row = read_rows(os.path.join(base, 'smoke_check.csv'))['m']
    assert row['prompt_hashes'] == '83c771cd691b;<empty>' and row['result'] == 'PASS'      # sorted
    warn = [l for l in capsys.readouterr().out.splitlines() if l.startswith('WARNING')]
    assert len(warn) == 1 and '<empty>' in warn[0]


def test_empty_prompt_hash_in_a_cut_attempt_warns(tmp_path, capsys):
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    set_hash(base, 'm', 901, 1, '83c771cd691b')
    set_hash(base, 'm', 902, 1, '83c771cd691b')
    d = set_hash(base, 'm', 901, 1, '', '', sub='attempt_1_outagecut5')
    C.append_cut(os.path.join(base, 'cut_attempts.csv'), {'run_id': 'x', 'model': 'm', 'reason': 'outage',
                                                          'wait_index': 1, 'cut_dir': d})
    S.main([base, '--config', cfg_file(tmp_path, 'm'), '--models', 'm'], compute_run=lambda *a, **k: run())
    assert 'WARNING' in capsys.readouterr().out


@pytest.mark.parametrize('hashes', [('83c771cd691b',), ('83c771cd691b', ''), ('', ''), ('0123456789ab',),
                                    ('83c771cd691b', '0123456789ab'), ()])
def test_smoke_warning_matches_the_campaign_check_exactly(tmp_path, capsys, hashes):
    base = make_smoke(tmp_path, [('m', 901, 1, True, 1), ('m', 902, 1, True, 1)])
    d = set_hash(base, 'm', 901, 1, *hashes)
    set_hash(base, 'm', 902, 1, '83c771cd691b')
    S.main([base, '--config', cfg_file(tmp_path, 'm'), '--models', 'm'], compute_run=lambda *a, **k: run())
    campaign_cuts = C.prompt_hash_mismatch(os.path.join(base, d, 'events.csv'), S.EXPECTED_PROMPT_HASH) is not None
    assert ('WARNING' in capsys.readouterr().out) == campaign_cuts
