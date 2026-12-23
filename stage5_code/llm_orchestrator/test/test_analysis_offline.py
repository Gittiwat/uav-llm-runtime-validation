"""Offline end-to-end check of analysis/analyze_stage5.py on synthetic Stage 5
logs (fake simulator + fake LLM, simulated latency), including the replay part.

Run from the package root:  python3 test/test_analysis_offline.py
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'test'))
import test_campaign_offline as TC  # noqa: E402
import test_replay_offline as TR  # noqa: E402
import replay_stage5 as RP  # noqa: E402
import yaml  # noqa: E402


def main():
    os.environ['FAKE_LAT_TICKS'] = '40'          # 8 s simulated LLM latency
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    cfgp = os.path.join(ROOT, 'config', 'stage5.yaml')
    key = os.path.join(tmp, 'key')
    open(key, 'w').write('fake')
    TC.RC.KEY_FILE = key
    runs = os.path.join(tmp, 'runs_s5')
    seeds = '1,2,3,4,5,6,7,8'
    TC.campaign(['--config', cfgp, '--requery-guard', '--resume', '--runs-dir',
                 os.path.join(runs, 'A_B1'), '--conditions', 'B1', '--scenarios', 'S0,S4',
                 '--seeds', seeds])
    TC.campaign(['--config', cfgp, '--requery-guard', '--resume', '--runs-dir',
                 os.path.join(runs, 'A_deepseek-chat'), '--llm-model', 'deepseek-chat',
                 '--conditions', 'Proposed,B2', '--scenarios', 'S0,S4', '--seeds', seeds])
    cfg = yaml.safe_load(open(cfgp))
    cfg['replay']['proc_seeds'] = [101, 102]
    cfg_t = os.path.join(tmp, 'cfg.yaml')
    yaml.safe_dump(cfg, open(cfg_t, 'w'))
    sp = os.path.join(runs, 'replay', 'states.json')
    sys.argv = ['x', 'build', '--config', cfg_t, '--b1-runs', os.path.join(runs, 'A_B1'),
                '--out', sp]
    RP.main()
    RP.LLMClient = TR.FakeClient
    RP.KEY_FILE = key
    sys.argv = ['x', 'run', '--config', cfg_t, '--states', sp, '--out', os.path.join(runs, 'replay')]
    RP.main()
    out = os.path.join(tmp, 'analysis')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis', 'analyze_stage5.py'),
                        '--config', cfg_t, '--runs', runs,
                        '--stage4-b1', os.path.join(runs, 'A_B1'), '--out', out,
                        '--models', 'deepseek-chat'], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    txt = open(os.path.join(out, 'results_stage5.txt')).read()
    for needle in ('H5-1 (S4)', 'McNemar exact', 'Decomposition', 'exec_viol_llm',
                   'H5-2 total_path', 'latency cost', 'H5-3 violation', 'P1 vs P0', 'p_cluster',
                   'correct answer', 'State difficulty', 'family-wise', 'failed runs as worst',
                   'Reasoning arm', 'Repair loop', 'Test-retest', 'served providers'):
        assert needle in txt, needle
    assert '(origin not logged' not in txt, 'Stage 5 logs must carry the origin fields'
    rs = list(csv.DictReader(open(os.path.join(out, 'replay_summary.csv'))))
    assert len(rs) == 7 * 6, len(rs)
    pa = list(csv.DictReader(open(os.path.join(out, 'partA_runs.csv'))))
    b2 = [x for x in pa if x['label'] == 'deepseek-chat' and x['condition'] == 'B2'
          and x['scenario'] == 'S4']
    tot = sum(int(x['executed_range_violations'] or 0) for x in b2)
    parts = sum(int(x[k] or 0) for x in b2 for k in ('exec_viol_llm', 'exec_viol_stale',
                                                     'exec_viol_fallback'))
    assert tot == parts and tot > 0, (tot, parts)
    print(f'PASS analysis: full pipeline on synthetic Stage 5 logs; B2 S4 executed violations '
          f'{tot} = sum of decomposition parts; replay summary 42 cells; all report sections present')
    print('--- excerpt ---')
    print('\n'.join(l for l in txt.splitlines()[:40]))


if __name__ == '__main__':
    main()
