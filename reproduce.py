#!/usr/bin/env python3
"""Repeat the analysis of Stages 3 to 6 from the archived runs and compare it with results/.

    pip install -r requirements.txt
    python reproduce.py            # a few minutes; no simulator, no API key
    python reproduce.py --slow     # also the reference tours and sensitivity analyses (Linux or macOS, about 40 min more)

New results are written to out/. The last lines say for every file whether it matches the published one.
Stages 1 and 2 are single missions without a statistical analysis. The R test is described in REPRODUCE.md.
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = 'stage5_code/llm_orchestrator'
CFG = f'{PKG}/config/stage5.yaml'
S3 = 'data/stage3_runs'
S4 = 'data/pilot_runs/runs_s4_full'
E1 = 'data/experiment1_runs/runs_s5'
E2 = 'data/experiment2_runs/stage6_runs'
ORDER = 'realmap/registration/run_order.csv'
RES = 'results'
TINY = ('llm_latency', 'call_latency', 'lag')      # last digit depends on the Python version
bad = []


def long_path(p):
    return '\\\\?\\' + str(p) if os.name == 'nt' else str(p)


def unpack():
    for z in sorted((ROOT / 'data_archives').glob('*.zip')):
        done = ROOT / 'data' / f'.{z.stem}.done'
        if done.exists():
            continue
        print(f'  unpacking {z.name}', flush=True)
        with zipfile.ZipFile(z) as f:
            f.extractall(long_path(ROOT / 'data'))
        done.write_text('ok')


def run(title, *args, cwd=None, save=None):
    t = time.time()
    env = dict(os.environ, PYTHONUTF8='1', MPLBACKEND='Agg')
    r = subprocess.run([sys.executable, *args], cwd=ROOT / (cwd or '.'), env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, encoding='utf-8', errors='replace')
    if save:
        (ROOT / save).write_text(r.stdout, encoding='utf-8')
    if r.returncode:
        bad.append(title)
        print(f'  FAILED  {title}\n' + '\n'.join('    ' + x for x in r.stdout.splitlines()[-8:]))
    else:
        print(f'  done    {title} ({time.time() - t:.0f} s)', flush=True)


def compare(new, old, key=None):
    import numpy as np
    import pandas as pd
    new, old = ROOT / new, ROOT / RES / old
    name = old.relative_to(ROOT).as_posix()
    if not new.exists():
        bad.append(name)
        return print(f'  MISSING   {name}')
    if old.suffix == '.json':
        same, note = json.loads(new.read_text('utf-8')) == json.loads(old.read_text('utf-8')), ''
    else:
        a, b = pd.read_csv(new), pd.read_csv(old)
        note = ''
        same = list(a.columns) == list(b.columns) and len(a) == len(b)
        if same and key:                           # the same rows may come in another order
            a, b = (x.sort_values(key, ignore_index=True) for x in (a, b))
        for c in b.columns if same else ():
            if pd.api.types.is_numeric_dtype(b[c]) and pd.api.types.is_numeric_dtype(a[c]) and b[c].dtype != bool:
                x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                if not np.allclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True):
                    if c.startswith(TINY) and np.allclose(x, y, rtol=0, atol=1.01e-4, equal_nan=True):
                        note = ' (latency within 0.0001 s)'
                    else:
                        same = False
            elif not (a[c].fillna('').astype(str) == b[c].fillna('').astype(str)).all():
                same = False
    if not same:
        bad.append(name)
    print(f'  {"same     " if same else "DIFFERENT"} {name}{note}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--slow', action='store_true', help='also run the reference tours and the sensitivity analyses')
    a = ap.parse_args()
    need = [m for m in ('numpy', 'scipy', 'pandas', 'yaml', 'matplotlib', 'shapely', 'pyproj') if not importlib.util.find_spec(m)]
    if need:
        sys.exit(f'missing packages: {", ".join(need)}\nrun: {sys.executable} -m pip install -r requirements.txt')
    if a.slow and os.name == 'nt':
        sys.exit('--slow needs Linux or macOS')
    if os.name == 'nt' and len(str(ROOT)) > 60:
        sys.exit(f'The folder path is too long for Windows ({len(str(ROOT))} characters). Move the repository to a short path such as C:\\uav.')
    print('1. Data')
    (ROOT / 'data').mkdir(exist_ok=True)
    unpack()
    shutil.rmtree(long_path(ROOT / 'out'), ignore_errors=True)
    for d in ('stage3', 'stage4', 'exp1', 'exp1_replay', 'exp1_supplement', 'exp2'):
        (ROOT / 'out' / d).mkdir(parents=True)

    print('2. Analysis')
    A, D, s3 = '../../stage3_code/analysis', f'../../{S3}', 'out/stage3'
    summ = f'{D}/runs_full/run_summary.csv'
    run('Stage 3, descriptive tables and tests', f'{A}/analyze.py', D, cwd=s3)
    run('Stage 3, recomputed outcomes', f'{A}/recompute.py', D, cwd=s3)
    run('Stage 3, latency', f'{A}/latency_decomposition.py', '--csv', summ, '--out', 'latency_decomposition.csv', cwd=s3)
    run('Stage 3, secondary outcome', f'{A}/secondary_outcome.py', '--csv', summ, '--out', 'secondary_outcome.csv', cwd=s3)
    run('Stage 3, recovery in S1', f'{A}/s1_recovery_corrected.py', '--root', D, '--summary', summ, '--attempts',
        f'{D}/runs_full/attempts_log.csv', '--out', 's1_ttr_corrected.csv', cwd=s3)
    run('Stage 3, recovery', f'{A}/recovery.py', '--summary', summ, '--s1corr', 's1_ttr_corrected.csv', '--out', 'recovery.csv', cwd=s3)
    run('Stage 3, priority events', f'{A}/s3_priority.py', D, 's3_priority.csv', cwd=s3)
    for f in ('pilot_code/analyze_s4.py', f'{S4}/run_summary.csv', f'{S4}/attempts_log.csv'):
        shutil.copy(ROOT / f, ROOT / 'out/stage4')
    run('Stage 4, pilot study', 'analyze_s4.py', '../../data/pilot_runs', cwd='out/stage4')
    run('Stage 4, violations under B2', 'pilot_code/decompose_b2.py', S4, 'out/stage4/b2_violation_decomposition.csv')
    run('Stage 5, closed loop', f'{PKG}/analysis/analyze_stage5.py', '--config', CFG, '--runs', E1, '--stage4-b1', S4, '--out', 'out/exp1', '--skip-replay')
    run('Stage 5, replay', f'{PKG}/analysis/analyze_stage5.py', '--config', CFG, '--runs', 'data/experiment1_replay/runs_s5', '--out', 'out/exp1_replay', '--skip-partA')
    run('Stage 5, supplement', 'stage5_code/supplement_exp1.py', '--runs', E1, '--partA', f'{RES}/experiment1/partA_runs.csv',
        '--out', 'out/exp1_supplement', save='out/exp1_supplement/supplement_exp1.txt')
    run('Stage 6, registered analysis', 'realmap/analysis/stage6_analysis.py', '--runs', E2, '--run-order', ORDER, '--config', CFG,
        '--stage5-pkg', PKG, '--mtsp', f'{RES}/experiment2/mtsp/mtsp_reference.csv', '--out', 'out/exp2')
    if a.slow:
        n = str(min(8, os.cpu_count() or 1))
        run('Stage 6, reference tours', 'realmap/analysis/mtsp_reference.py', '--out', 'out/mtsp', '--workers', n)
        run('Stage 6, sensitivity', 'realmap/analysis/offline_sensitivity.py', '--runs', E2, '--run-order', ORDER, '--out', 'out/offline', '--workers', n)

    print('3. Comparison with results/')
    for f in sorted((ROOT / RES / 'stage3').glob('*.csv')):
        compare(f'out/stage3/{f.name}', f'stage3/{f.name}')
    compare('out/stage4/s4_recomputed.csv', 'pilot/s4_recomputed.csv')
    compare('out/stage4/b2_violation_decomposition.csv', 'pilot/b2_violation_decomposition.csv', key=['seed', 't_assign'])
    compare('out/exp1/margins.json', 'experiment1/margins.json')
    compare('out/exp1/partA_runs.csv', 'experiment1/partA_runs.csv', key=['run_id'])
    compare('out/exp1_replay/replay_summary.csv', 'experiment1/replay_summary.csv')
    for f in sorted((ROOT / RES / 'experiment1/supplement').glob('*.csv')):
        compare(f'out/exp1_supplement/{f.name}', f'experiment1/supplement/{f.name}')
    for f in sorted((ROOT / RES / 'experiment2/analysis').glob('*.csv')):
        if f.name != 'hr2_results.csv':            # made by the R script
            compare(f'out/exp2/{f.name}', f'experiment2/analysis/{f.name}')
    if a.slow:
        compare('out/mtsp/mtsp_reference.csv', 'experiment2/mtsp/mtsp_reference.csv')
        for f in sorted((ROOT / RES / 'experiment2/offline').glob('*.csv')):
            compare(f'out/offline/{f.name}', f'experiment2/offline/{f.name}')
    print('\nRESULT: ' + (f'{len(bad)} problem(s): {", ".join(bad)}' if bad else 'everything matches the published results'))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
