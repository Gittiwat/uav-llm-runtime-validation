#!/usr/bin/env python3
"""Pre-registered smoke check (design section 10): decides PASS/FAIL per model.

Usage:
  python3 smoke_check.py <smoke_dir> [--config <stage5.yaml>] [--models m1 [m2 ...]]
      [--pool <second_smoke_dir>] [--out-csv <file>]

On the VM (design 10: every smoke in its own new folder under ~/drone_ws/stage6_smoke/, apart from
the campaign folder ~/drone_ws/stage6_runs):
  # the first smoke of all models (run_stage6.py --smoke --out ~/drone_ws/stage6_smoke/s1)
  python3 smoke_check.py ~/drone_ws/stage6_smoke/s1/smoke --config ~/drone_ws/src/llm_orchestrator/config/stage5.yaml
  # design 10 (1): a model that failed an LLM criterion, after 2 more smoke runs in a NEW folder
  # (run_stage6.py --smoke --models <model> --out ~/drone_ws/stage6_smoke/resmoke_<model>), judged on the 4 runs pooled
  python3 smoke_check.py ~/drone_ws/stage6_smoke/s1/smoke --pool ~/drone_ws/stage6_smoke/resmoke_<model>/smoke \
      --models <model> --config ~/drone_ws/src/llm_orchestrator/config/stage5.yaml
  # design 10 (1), a model stopped by the pause cap in the first smoke:
  # judged on its re-smoke folder alone (no --pool), since the first smoke has at most 1 recorded
  # run of it and pooling could only fail with 'missing runs'.
  python3 smoke_check.py ~/drone_ws/stage6_smoke/resmoke_<model>/smoke --models <model> \
      --config ~/drone_ws/src/llm_orchestrator/config/stage5.yaml
  # design 10 (4): gpt-oss-120b re-smoked at temperature 1.0 in a new folder, judged on those 2 runs alone
  # (run_stage6.py --smoke --models gpt-oss-120b --config <copy of stage5.yaml with gpt-oss-120b at
  # temperature 1.0> --out ~/drone_ws/stage6_smoke/t1)
  python3 smoke_check.py ~/drone_ws/stage6_smoke/t1/smoke --models gpt-oss-120b \
      --config <copy of stage5.yaml with gpt-oss-120b at temperature 1.0>
  # design 10, a new smoke after a system failure: the model's LLM criteria are judged on that new
  # smoke alone (run_stage6.py --smoke --models <model> --out ~/drone_ws/stage6_smoke/sys_<model>)
  python3 smoke_check.py ~/drone_ws/stage6_smoke/sys_<model>/smoke --models <model> \
      --config ~/drone_ws/src/llm_orchestrator/config/stage5.yaml

--models judges only these models (default: the 7 run_order.DEFAULT_MODELS plus any other model
found, each without runs reported as 'missing runs'). --pool adds the final attempts and the cut
attempts of each judged model from a second smoke folder; the criteria are then computed on the
pooled set and need 4 runs (all 4 COMPLETE, each with >= 1 ok call), and rule 7 applies if either
folder shows the pause cap for the model.

<smoke_dir> is the folder written by `run_stage6.py --smoke` (attempts.csv and runs/).
Per model, over its 2 smoke runs (final attempt of each):
  1. both runs COMPLETE
  2. each run has >= 1 ok call
  3. the primary provider (llm_profiles[slug].primary_display) served >= 1 call across the runs
  4. timeouts <= 5% of calls
  5. parse_fail + shape_fail <= 5% of calls
  6. transport errors (llm_error) <= 5% of calls, where the calls and the errors of the model's cut
     attempts (cut_attempts.csv, any reason) count in the numerator and the denominator
  7. the model was not stopped by the outage pause cap (an outage cut with wait_index > 6, design
     section 10; the driver then skipped the model for the rest of that smoke session)
calls = sum over runs of max(n_llm_calls, n_proposals); a cut attempt adds its PROPOSAL rows
(one per finished request) and its llm_error rows, recounted from the kept cut folder's events.csv
(cut_attempts.csv columns when the folder is gone). A model with fewer than 2 smoke runs fails
with 'missing runs'. When every model was stopped by the pause cap, no model replied in that
period: the design says to rerun the smoke later (in a fresh --out folder). Writes
<smoke_dir>/smoke_check.csv, or with --pool <second_smoke_dir>/smoke_check_pooled.csv (so the first
folder's own verdict is kept), or --out-csv; the columns smoke_dirs and n_runs_required show what
was judged. The column prompt_hashes lists the distinct prompt_hash values in the events.csv of the
judged attempts and of the model's cut attempts, read on every row as the campaign's check reads
them (campaign_lib.prompt_hash_values), an empty value shown as <empty>; any value other than the
expected P0 hash (EXPECTED_PROMPT_HASH, --expect-prompt-hash), <empty> included, prints a WARNING
line, so a run the campaign would cut for its prompt_hash warns here (design: check the prompt
hash after smoke). It does not change PASS/FAIL. Exit code 0 if all judged models pass, 1 otherwise (2 on a usage or input problem).
"""
import argparse
import csv
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import run_order as RO  # noqa: E402

DEFAULT_CONFIG = os.path.join(HERE, '..', '..', 'stage5_code', 'llm_orchestrator', 'config', 'stage5.yaml')
EXPECTED_PROMPT_HASH = '83c771cd691b'     # P0 (allocator_llm.SYSTEM_PROMPT), as frozen
MAX_FAIL_PCT = 5.0
N_RUNS = 2
EPS = 1e-9
CSV_COLS = ['slug', 'runs', 'complete', 'ok_calls', 'calls', 'timeout_pct', 'parse_shape_pct',
            'cut_attempts', 'cut_calls', 'transport_errors', 'transport_pct', 'pause_cap',
            'primary', 'primary_served', 'wall_s_mean', 'result', 'failed_rules', 'n_runs_required',
            'smoke_dirs', 'prompt_hashes']


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _providers(v) -> dict:
    if isinstance(v, str):
        try:
            v = json.loads(v) if v.strip() else {}
        except ValueError:
            return {}
    return v if isinstance(v, dict) else {}


def evaluate_model(rows: list, primary: str, cuts: list = None, n_runs: int = N_RUNS) -> dict:
    """rows: one metrics dict (or None for a run without metrics) per smoke run of the model.
    cuts: one {n_proposals, n_llm_errors, capped} per cut attempt of the model (collect_cuts)."""
    rows = [r or {} for r in rows] if rows else []
    cuts = list(cuts or [])
    n = len(rows)
    complete = sum(1 for r in rows if r.get('terminal_event') == 'COMPLETE')
    ok = [int(_num(r.get('n_calls_ok'))) for r in rows]
    calls = sum(max(int(_num(r.get('n_llm_calls'))), int(_num(r.get('n_proposals')))) for r in rows)
    timeouts = sum(int(_num(r.get('n_timeouts'))) for r in rows)
    ps = sum(int(_num(r.get('n_parse_fail'))) + int(_num(r.get('n_shape_fail'))) for r in rows)
    errors = sum(int(_num(r.get('n_llm_errors'))) for r in rows)
    cut_calls = sum(int(_num(c.get('n_proposals'))) for c in cuts)
    cut_errors = sum(int(_num(c.get('n_llm_errors'))) for c in cuts)
    capped = any(c.get('capped') for c in cuts)
    served = sum(int(_num(_providers(r.get('served_providers')).get(primary))) for r in rows) if primary else 0
    walls = [_num(r.get('wall_s')) for r in rows if r.get('wall_s') not in (None, '')]
    out = {'runs': n, 'complete': complete, 'ok_calls': sum(ok), 'calls': calls,
           'timeout_pct': 100.0 * timeouts / calls if calls else 0.0,
           'parse_shape_pct': 100.0 * ps / calls if calls else 0.0,
           'cut_attempts': len(cuts), 'cut_calls': cut_calls, 'calls_with_cuts': calls + cut_calls,
           'transport_errors': errors + cut_errors,
           'transport_pct': 100.0 * (errors + cut_errors) / (calls + cut_calls) if calls + cut_calls else 0.0,
           'pause_cap': capped,
           'primary': primary, 'primary_served': served,
           'wall_mean': sum(walls) / len(walls) if walls else float('nan')}
    failed = []
    if capped:
        failed.append('7 stopped by the outage pause cap')
    if n < n_runs:
        failed.append('missing runs')
    else:
        if complete < n:
            failed.append(f'1 not complete ({complete}/{n})')
        if any(k < 1 for k in ok):
            failed.append('2 a run has no ok call')
        if served < 1:
            failed.append(f'3 primary provider {primary or "unknown"} served no call')
        if out['timeout_pct'] > MAX_FAIL_PCT + EPS:
            failed.append(f"4 timeouts {out['timeout_pct']:.1f}% > {MAX_FAIL_PCT:.0f}%")
        if out['parse_shape_pct'] > MAX_FAIL_PCT + EPS:
            failed.append(f"5 parse+shape failures {out['parse_shape_pct']:.1f}% > {MAX_FAIL_PCT:.0f}%")
        if out['transport_pct'] > MAX_FAIL_PCT + EPS:
            failed.append(f"6 transport errors {out['transport_pct']:.1f}% > {MAX_FAIL_PCT:.0f}% "
                          f"(incl. {cut_calls} calls of {len(cuts)} cut attempt(s))")
    out['failed'] = failed
    out['pass'] = not failed
    return out


def collect(smoke_dir: str, config: dict, compute_run) -> dict:
    """{slug: [metrics row or None per final-attempt smoke run]} from <smoke_dir>/attempts.csv."""
    final = {}
    for a in C.read_attempts(os.path.join(smoke_dir, 'attempts.csv')):
        if a['final']:
            final[a['run_id']] = a
    by = {}
    for rid, a in sorted(final.items()):
        rundir = os.path.join(smoke_dir, a['rundir'])
        with open(os.path.join(rundir, 'plan.json')) as f:
            slug = json.load(f)['llm']['slug']
        m = C.compute_metrics(os.path.join(rundir, 'events.csv'), config,
                              C.planner_died(os.path.join(rundir, 'swarm.log')), compute_run)
        m = dict(m) if m else {}
        m['wall_s'] = _num(a['wall_s'])
        by.setdefault(slug, []).append(m)
    return by


def collect_cuts(smoke_dir: str) -> dict:
    """{slug: [{n_proposals, n_llm_errors, capped}] per row of <smoke_dir>/cut_attempts.csv}.
    The counts are recounted from the kept cut folder's events.csv; the csv columns are used
    only when the folder is gone. capped: an outage cut with wait_index > MAX_OUTAGE_PAUSES."""
    by = {}
    for c in C.read_cuts(os.path.join(smoke_dir, 'cut_attempts.csv')):
        ev = os.path.join(smoke_dir, c.get('cut_dir') or '', 'events.csv')
        if c.get('cut_dir') and os.path.isfile(ev):
            calls = C.llm_calls(ev)
            n_prop, n_err = calls['n_proposals'], calls['n_llm_errors']
        else:
            n_prop, n_err = int(_num(c.get('n_proposals'))), int(_num(c.get('n_llm_errors')))
        capped = c.get('reason') == 'outage' and _num(c.get('wait_index')) > C.MAX_OUTAGE_PAUSES
        by.setdefault(c.get('model') or '', []).append(
            {'n_proposals': n_prop, 'n_llm_errors': n_err, 'capped': bool(capped)})
    return by


EMPTY_HASH = '<empty>'


def _hashes(events_csv: str) -> set:
    """The values the campaign's prompt_hash check reads (campaign_lib.prompt_hash_values: every row,
    an empty value kept), with '' shown as <empty>."""
    return {v if v else EMPTY_HASH for v in C.prompt_hash_values(events_csv)}


def collect_prompt_hashes(smoke_dir: str) -> dict:
    """{slug: distinct prompt_hash values in events.csv of its final attempts and its cut attempts}."""
    by = {}
    final = {}
    for a in C.read_attempts(os.path.join(smoke_dir, 'attempts.csv')):
        if a['final']:
            final[a['run_id']] = a
    for rid, a in final.items():
        if '__' in rid:
            by.setdefault(rid.split('__', 1)[1], set()).update(
                _hashes(os.path.join(smoke_dir, a['rundir'], 'events.csv')))
    for c in C.read_cuts(os.path.join(smoke_dir, 'cut_attempts.csv')):
        if c.get('cut_dir'):
            by.setdefault(c.get('model') or '', set()).update(
                _hashes(os.path.join(smoke_dir, c['cut_dir'], 'events.csv')))
    return by


def _load_compute_run():
    pkg = os.path.abspath(os.path.join(HERE, '..', '..', 'stage5_code', 'llm_orchestrator'))
    try:
        from llm_orchestrator import metrics
    except ImportError:
        sys.path.insert(0, pkg)
        if 'llm_orchestrator.pathmap' not in sys.modules:
            try:
                import llm_orchestrator.pathmap  # noqa: F401
            except ImportError:
                stub = types.ModuleType('llm_orchestrator.pathmap')
                stub.ObstacleMap = object
                sys.modules['llm_orchestrator.pathmap'] = stub
        from llm_orchestrator import metrics
    return metrics.compute_run


def main(argv=None, compute_run=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('smoke_dir')
    ap.add_argument('--config', default=DEFAULT_CONFIG, help='stage5.yaml (llm_profiles primary_display)')
    ap.add_argument('--models', nargs='+', default=None, help='judge only these models')
    ap.add_argument('--pool', default=None, help='a second smoke folder whose runs are pooled with the first')
    ap.add_argument('--out-csv', default=None, help='where to write the table (default: see the usage)')
    ap.add_argument('--expect-prompt-hash', default=EXPECTED_PROMPT_HASH,
                    help=f'the prompt_hash every LLM run must carry (default {EXPECTED_PROMPT_HASH})')
    a = ap.parse_args(argv)
    import yaml
    dirs = [a.smoke_dir] + ([a.pool] if a.pool else [])
    if len({os.path.realpath(os.path.expanduser(d)) for d in dirs}) != len(dirs):
        print('--pool must name a second smoke folder, not the first one again', file=sys.stderr)
        return 2
    with open(os.path.expanduser(a.config)) as f:
        cfg = yaml.safe_load(f)
    profiles = cfg.get('llm_profiles') or {}
    compute_run = compute_run or _load_compute_run()
    by, cuts, hashes = {}, {}, {}
    for d in dirs:
        d = os.path.expanduser(d)
        for slug, hs in collect_prompt_hashes(d).items():
            hashes.setdefault(slug, set()).update(hs)
        for slug, rows in collect(d, cfg, compute_run).items():
            by.setdefault(slug, []).extend(rows)
        for slug, rows in collect_cuts(d).items():
            cuts.setdefault(slug, []).extend(rows)
    if not by and not cuts:
        print(f"no final smoke attempts found in {', '.join(d + '/attempts.csv' for d in dirs)}", file=sys.stderr)
        return 2
    n_runs = N_RUNS * len(dirs)
    shown = ';'.join(C.freeze.public_path(os.path.expanduser(d)) for d in dirs)
    judged = list(a.models) if a.models else sorted(set(by) | set(cuts) | set(RO.DEFAULT_MODELS))
    table = []
    capped = []
    for slug in judged:
        primary = (profiles.get(slug) or {}).get('primary_display') or ''
        r = evaluate_model(by.get(slug, []), primary, cuts.get(slug, []), n_runs=n_runs)
        if r['pause_cap']:
            capped.append(slug)
        table.append({'slug': slug, 'runs': r['runs'], 'complete': r['complete'], 'ok_calls': r['ok_calls'],
                      'calls': r['calls'], 'timeout_pct': f"{r['timeout_pct']:.1f}",
                      'parse_shape_pct': f"{r['parse_shape_pct']:.1f}", 'cut_attempts': r['cut_attempts'],
                      'cut_calls': r['cut_calls'], 'transport_errors': r['transport_errors'],
                      'transport_pct': f"{r['transport_pct']:.1f}", 'pause_cap': int(r['pause_cap']),
                      'primary': primary,
                      'primary_served': r['primary_served'],
                      'wall_s_mean': f"{r['wall_mean']:.1f}",
                      'result': 'PASS' if r['pass'] else 'FAIL', 'failed_rules': '; '.join(r['failed']),
                      'n_runs_required': n_runs, 'smoke_dirs': shown,
                      'prompt_hashes': ';'.join(sorted(hashes.get(slug, set())))})
    out_csv = os.path.expanduser(a.out_csv) if a.out_csv else (
        os.path.join(os.path.expanduser(a.pool), 'smoke_check_pooled.csv') if a.pool
        else os.path.join(os.path.expanduser(a.smoke_dir), 'smoke_check.csv'))
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, lineterminator='\n')
        w.writeheader()
        w.writerows(table)
    hdr = ['slug', 'runs', 'complete', 'ok_calls', 'calls', 'timeout %', 'parse+shape %', 'cut calls',
           'transport %', 'primary served', 'T15 wall_s', 'result', 'failed rules']
    lines = [hdr] + [[t['slug'], t['runs'], t['complete'], t['ok_calls'], t['calls'], t['timeout_pct'],
                      t['parse_shape_pct'], t['cut_calls'], t['transport_pct'],
                      f"{t['primary']}:{t['primary_served']}", t['wall_s_mean'],
                      t['result'], t['failed_rules']] for t in table]
    wd = [max(len(str(l[i])) for l in lines) for i in range(len(hdr))]
    for l in lines:
        print('  '.join(str(c).ljust(wd[i]) for i, c in enumerate(l)))
    if capped and len(capped) == len(table):
        print('note: every model was stopped by the outage pause cap, so no model replied in that period; '
              'rerun the smoke later in a fresh --out folder (design section 10)')
    for t in table:
        other = sorted(set(t['prompt_hashes'].split(';')) - {'', a.expect_prompt_hash})
        if other:
            print(f"WARNING: {t['slug']} has prompt_hash {', '.join(other)} besides or instead of the expected "
                  f"{a.expect_prompt_hash} in its judged or cut attempts; check the installed orchestrator "
                  f"(PASS/FAIL above is not changed by this)")
    if a.pool:
        print(f'pooled over {len(dirs)} smoke folders ({shown}): {n_runs} runs required per model')
    print(f'table written to {C.freeze.public_path(out_csv)}')
    ok = all(t['result'] == 'PASS' for t in table)
    print('SMOKE CHECK ' + ('PASS: all models pass' if ok else 'FAIL: see failed rules above'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
