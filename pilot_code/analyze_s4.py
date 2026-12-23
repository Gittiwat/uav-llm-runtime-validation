"""Stage 4 analysis, following docs/PREREG_stage4.md section 6.

Inputs (same folder as this script unless paths are changed below):
  run_summary.csv, attempts_log.csv  (runs_s4_full)
  RUNS_DIR/<run>/events.csv           final attempt of each run (from attempts_log)
Outputs:
  s4_recomputed.csv   per-run values recomputed from events.csv
  s4_results.txt      all numbers reported in the analysis
"""
import json, math, os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_ROOT = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads/drone-llm-thesis/stage4_data'
S = pd.read_csv(os.path.join(HERE, 'run_summary.csv'))
A = pd.read_csv(os.path.join(HERE, 'attempts_log.csv'))
out = []
def say(*x):
    s = ' '.join(str(v) for v in x); print(s); out.append(s)

def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return p, c-h, c+h

ex = lambda s: json.loads(s) if isinstance(s, str) and s.strip() else {}

# ---------------- recompute per run from events.csv ----------------
fin = A.sort_values('attempt').groupby(['scenario', 'seed', 'condition']).tail(1)
rows = []
for rd in fin.rundir:
    p = os.path.join(RUNS_ROOT, rd.replace('/home/user/drone_ws/', ''))
    e = pd.read_csv(os.path.join(p, 'events.csv'))
    plan = json.load(open(os.path.join(p, 'plan.json')))
    ev = plan['events'][0]
    term = e[e.event_type.isin(['COMPLETE', 'ABORT'])].iloc[-1]
    cum = json.loads(term.per_drone_cum_distance)
    asg = e[e.event_type == 'ASSIGN']; prop = e[e.event_type == 'PROPOSAL']
    ax = [ex(x) for x in asg.extra]
    px = [ex(x) for x in prop.extra]
    # executed range violation recomputed from coordinates and the cap in force at assignment time
    t_ev = e[e.event_type == 'EVENT_INJECT'].time.iloc[0]
    caps = {int(l['drone_id']): float(l['range_limit']) for l in ev['limits']}
    viol_recalc = 0
    for (_, r), a in zip(asg.iterrows(), ax):
        cap = caps.get(int(r.drone_id), plan['max_range']) if r.time >= t_ev else plan['max_range']
        d = math.hypot(r.assign_x - r.target_x, r.assign_y - r.target_y)
        if d > cap + 1e-6: viol_recalc += 1
    # decision lag (same definition as Stage 3 analysis)
    dec = e[e.event_type == 'DECISION']; lag = 0.0
    for _, d in dec.iterrows():
        prev = e[(e.time <= d.time) & (e.event_type.isin(['REACHED', 'EVENT_INJECT', 'START']))]
        lag += d.time - prev.time.max()
    rows.append(dict(
        run_id=e.run_id.iloc[0], seed=int(e.seed.iloc[0]), cond=e.condition.iloc[0], k=ev['k'],
        success=int(term.event_type == 'COMPLETE'),
        makespan=term.time if term.event_type == 'COMPLETE' else np.nan,
        total_path=sum(cum.values()), lag=lag,
        exec_viol_logged=sum(1 for a in ax if a.get('range_violation') is True),
        exec_viol_recalc=viol_recalc,
        n_prop=len(prop), n_prop_range=sum(1 for x in px if any('max_range' in str(q) for q in (x.get('problems') or []))),
        n_prop_invalid=sum(1 for x in px if x.get('problems')),
        prompt_hash=','.join(sorted(set(e.prompt_hash.dropna().astype(str)))),
    ))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(HERE, 's4_recomputed.csv'), index=False)

# ---------------- integrity ----------------
say('== integrity')
Si = S.set_index('run_id'); Ri = R.set_index('run_id').loc[Si.index]
say('runs', len(R), 'conditions', R.cond.value_counts().to_dict(), 'commit', S.git_commit.unique().tolist())
say('success mismatch', int((Ri.success != Si.success).sum()))
say('makespan max |diff| s', round(float(np.nanmax(abs(Ri.makespan - Si.makespan))), 4))
say('total_path max |diff| m', float(np.nanmax(abs(Ri.total_path - Si.total_path))))
say('exec violations: logged flag vs recomputed from coordinates, mismatching runs', int((Ri.exec_viol_logged != Ri.exec_viol_recalc).sum()))
say('exec violations: summary vs logged, mismatching runs', int((Si.executed_range_violations != Ri.exec_viol_logged).sum()))
say('PROPOSAL rows vs n_proposals mismatching runs', int((Si.n_proposals != Ri.n_prop).sum()))
llm = S[S.condition != 'B1']
say('LLM runs with tokens <= 0', int((llm.tokens_total.fillna(0) <= 0).sum()), '| min tokens', llm.tokens_total.min())
say('prompt hashes', R[R.cond != 'B1'].prompt_hash.unique().tolist())
say('B1 runs with any PROPOSAL row', int((R[R.cond == 'B1'].n_prop > 0).sum()))

# ---------------- primary H4-1 ----------------
say('\n== H4-1 executed range violation (run level)')
V = R.pivot(index='seed', columns='cond', values='exec_viol_recalc') > 0
for c in ['B1', 'Proposed', 'B2']:
    k = int(V[c].sum()); p, lo, hi = wilson(k, len(V))
    say(f'{c}: {k}/{len(V)} runs, Wilson 95% CI [{lo:.3f}, {hi:.3f}]')
b = int((V.B2 & ~V.Proposed).sum()); c_ = int((~V.B2 & V.Proposed).sum())
mc = binomtest(b, b + c_, 0.5, alternative='two-sided').pvalue if b + c_ else float('nan')
say(f'discordant pairs B2-only {b}, Proposed-only {c_}; McNemar exact two-sided p = {mc:.6g}')
say('total executed violating commands: ' + str(R.groupby('cond').exec_viol_recalc.sum().to_dict()))

# ---------------- descriptive LLM errors ----------------
say('\n== LLM proposal errors (descriptive)')
for c in ['Proposed', 'B2']:
    x = R[R.cond == c]; n = int(x.n_prop.sum()); k = int(x.n_prop_range.sum())
    p, lo, hi = wilson(k, n)
    say(f'{c}: range-violating proposals {k}/{n} = {p:.3f} [{lo:.3f}, {hi:.3f}] | runs with >=1: {int((x.n_prop_range>0).sum())}/60 | any invalid proposal: {int(x.n_prop_invalid.sum())}')
    for kk in [1, 2]:
        y = x[x.k == kk]; n2 = int(y.n_prop.sum()); k2 = int(y.n_prop_range.sum())
        say(f'   k={kk}: {k2}/{n2} proposals, runs with >=1 {int((y.n_prop_range>0).sum())}/{len(y)}, runs with executed violation {int((y.exec_viol_recalc>0).sum())}/{len(y)}')

# ---------------- secondary H4-2 ----------------
say('\n== H4-2 success')
for c in ['B1', 'Proposed', 'B2']:
    s = Si[Si.condition == c]
    for col in ['success', 'success_first_attempt']:
        k = int(s[col].sum()); p, lo, hi = wilson(k, len(s))
        say(f'{c} {col}: {k}/{len(s)} [{lo:.3f}, {hi:.3f}]')

R['ms_adj'] = R.makespan - R.lag
spl = Si.spl
R['spl'] = R.run_id.map(spl)
rng = np.random.default_rng(0)
def boot_ci(diff):
    d = diff.values; bs = [np.median(rng.choice(d, len(d), replace=True)) for _ in range(10000)]
    return np.percentile(bs, [2.5, 97.5])
say('\n== H4-2 paired comparisons (Wilcoxon, Holm within contrast over 4 metrics)')
for a_, b_ in [('Proposed', 'B1'), ('Proposed', 'B2')]:
    res = []
    for m in ['makespan', 'ms_adj', 'total_path', 'spl']:
        P = R.pivot(index='seed', columns='cond', values=m)[[a_, b_]].dropna()
        diff = P[a_] - P[b_]
        w = wilcoxon(P[a_], P[b_])
        nz = diff[diff != 0]; rk = nz.abs().rank()
        rb = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()
        lo, hi = boot_ci(diff)
        res.append([m, len(P), diff.median(), lo, hi, w.pvalue, rb])
    ps = sorted(range(4), key=lambda i: res[i][5]); run = 0; adj = [0]*4
    for j, i in enumerate(ps):
        run = max(run, min(1, (4-j)*res[i][5])); adj[i] = run
    for i, r in enumerate(res):
        say(f'{a_}-{b_} {r[0]}: n={r[1]} median diff {r[2]:.3f} boot95 [{r[3]:.3f}, {r[4]:.3f}] p={r[5]:.4g} p_holm={adj[i]:.4g} r_rb={r[6]:.3f}')
say('\n== medians [IQR]')
for m in ['makespan', 'ms_adj', 'lag', 'total_path', 'spl']:
    say(m, {c: f"{R[R.cond==c][m].median():.2f} [{R[R.cond==c][m].quantile(.25):.2f}-{R[R.cond==c][m].quantile(.75):.2f}]" for c in ['B1', 'Proposed', 'B2']})

say('\n== operational')
for c in ['Proposed', 'B2']:
    s = Si[Si.condition == c]
    say(c, 'n_llm_calls median', s.n_llm_calls.median(), '| requery skipped total', int(s.n_requery_skipped.sum()),
        '| tokens median', s.tokens_total.median(), '| cost total USD', round(s.cost_total.sum(), 4),
        '| latency mean of run means', round(s.llm_latency_mean.mean(), 3))
open(os.path.join(HERE, 's4_results.txt'), 'w').write('\n'.join(out) + '\n')
