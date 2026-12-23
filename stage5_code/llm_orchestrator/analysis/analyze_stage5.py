#!/usr/bin/env python3
"""Stage 5 analysis, exactly as pre-registered (docs/PREREG_stage5.md, Amendment A1).

Written and tested BEFORE any Stage 5 data existed (tested on Stage 4 logs and
on synthetic logs from test/sim_harness.py).

Usage (in the VM, after the campaign):
  python3 analysis/analyze_stage5.py --config config/stage5.yaml \
      --runs ~/drone_ws/runs_s5 --stage4-b1 ~/drone_ws/runs_s4_full \
      --out ~/drone_ws/runs_s5/analysis
Optional: --models a,b,...   --attempt first|final (default first, see A1)
          --skip-replay      --skip-partA

Outputs in --out: results_stage5.txt (every number reported), partA_runs.csv
(one row per run and attempt used), replay_summary.csv, margins.json.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
if PKG not in sys.path:
    sys.path.insert(0, PKG)
from llm_orchestrator import metrics as M  # noqa: E402

# display names returned in the response 'provider' field, per primary endpoint;
# filled from config llm_profiles.<slug>.primary_display in main()
PRIMARY_PROVIDER = {}
OUT = []
BOOT_N, BOOT_SEED = 10000, 0


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans. Returns (n10, n01, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def cluster_signflip(a, b, clusters, n_perm=20000):
    """Two-sided cluster sign-flip randomisation test for paired binary data.
    T = sum over clusters of (a-only minus b-only discordant states). Under H0
    (the two arms are exchangeable within each state) the arm labels can be
    swapped cluster-wise, i.e. each cluster's contribution changes sign. States
    from the same layout are clustered, so this stays valid when they are
    correlated. Monte Carlo with a fixed RNG seed; p = (1 + #|T*| >= |T|)/(1 + B)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    d = pd.Series(a.astype(int) - b.astype(int)).groupby(np.asarray(clusters)).sum().values
    d = d[d != 0]
    t = abs(d.sum())
    if len(d) == 0:
        return 1.0
    rng = np.random.default_rng(BOOT_SEED)
    signs = rng.choice([-1, 1], size=(n_perm, len(d)))
    tt = np.abs((signs * d).sum(1))
    return float((1 + (tt >= t - 1e-12).sum()) / (1 + n_perm))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        adj[i] = run
    return adj


def newcombe_paired(a, b, z=1.96):
    """Newcombe (1998) method 10 CI for p_a - p_b with paired binary data."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = len(a)
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    e, f, g = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())
    h = n - e - f - g
    p1, p2 = (e + f) / n, (e + g) / n
    _, l1, u1 = wilson(e + f, n, z)
    _, l2, u2 = wilson(e + g, n, z)
    d = p1 - p2
    denom = (e + f) * (g + h) * (e + g) * (f + h)
    phi = 0.0
    if denom > 0:
        num = e * h - f * g
        num = max(num - n / 2, 0) if num > 0 else num
        phi = num / math.sqrt(denom)
    lo = d - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = d + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return d, lo, hi


def boot_median(diff, q):
    rng = np.random.default_rng(BOOT_SEED)
    d = np.asarray(diff, float)
    bs = np.median(rng.choice(d, (BOOT_N, len(d)), replace=True), axis=1)
    return np.percentile(bs, q)


def cluster_boot_diff(df, col_a, col_b, cluster, q=(2.5, 97.5)):
    """Cluster bootstrap CI of mean(col_a) - mean(col_b), resampling clusters."""
    rng = np.random.default_rng(BOOT_SEED)
    groups = [g for _, g in df.groupby(cluster)]
    if not groups:
        return float('nan'), float('nan')
    sa = np.array([g[col_a].sum() for g in groups], float)
    sb = np.array([g[col_b].sum() for g in groups], float)
    n = np.array([len(g) for g in groups], float)
    idx = rng.integers(0, len(groups), (BOOT_N, len(groups)))
    est = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    return tuple(np.percentile(est, q))


def cluster_boot_prop(df, col, cluster):
    rng = np.random.default_rng(BOOT_SEED)
    groups = [g for _, g in df.groupby(cluster)]
    if not groups:
        return float('nan'), float('nan')
    s = np.array([g[col].sum() for g in groups], float)
    n = np.array([len(g) for g in groups], float)
    idx = rng.integers(0, len(groups), (BOOT_N, len(groups)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return tuple(np.percentile(est, [2.5, 97.5]))


def rank_biserial(diff):
    d = pd.Series(diff)
    nz = d[d != 0]
    if nz.empty:
        return 0.0
    rk = nz.abs().rank()
    return float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum())


# ---------------------------------------------------------------- loading
def _ex(s):
    try:
        return json.loads(s) if isinstance(s, str) and s.strip() else {}
    except json.JSONDecodeError:
        return {}


def decision_lag(rows):
    lag = 0.0
    times = [(float(r['time']), r['event_type']) for r in rows]
    for t, et in times:
        if et != 'DECISION':
            continue
        prev = [tt for tt, e in times if tt <= t and e in ('REACHED', 'EVENT_INJECT', 'START')]
        if prev:
            lag += t - max(prev)
    return lag


def proposal_level(rows, gmax):
    """Per-PROPOSAL LLM errors judged on the snapshot that was SENT (A1).
    Returns list of dicts: opportunity, ok (status ok), range_err."""
    out = []
    for r in rows:
        if r['event_type'] != 'PROPOSAL':
            continue
        ex = _ex(r['extra'])
        snap = ex.get('snapshot')
        call = ex.get('call') or {}
        if not snap:
            continue
        dm = {d['id']: d for d in snap['drones']}
        tm = {t['id']: t for t in snap['targets']}
        opp = any(d.get('max_range') is not None and any(
            math.hypot(d['x'] - t['x'], d['y'] - t['y']) > d['max_range'] + 1e-9
            for t in snap['targets']) for d in snap['drones'])
        rerr = False
        for di, ti in (ex.get('pairs') or []):
            d, t = dm.get(di), tm.get(ti)
            if d is None or t is None:
                continue
            cap = d.get('max_range') if d.get('max_range') is not None else gmax
            if math.hypot(d['x'] - t['x'], d['y'] - t['y']) > cap + 1e-9:
                rerr = True
        out.append({'opportunity': opp, 'ok': call.get('status') == 'ok', 'range_err': rerr,
                    'status': call.get('status')})
    return out


def load_dir(runs_dir, cfg, attempt_mode, label):
    """One row per (scenario, seed, condition) from attempts_log, using the
    first or final attempt; metrics recomputed from that attempt's events.csv."""
    att = pd.read_csv(os.path.join(runs_dir, 'attempts_log.csv'))
    att = att.sort_values('attempt')
    pick = att.groupby(['scenario', 'seed', 'condition']).head(1) if attempt_mode == 'first' \
        else att.groupby(['scenario', 'seed', 'condition']).tail(1)
    first_ok = att.groupby(['scenario', 'seed', 'condition']).head(1).set_index(
        ['scenario', 'seed', 'condition'])['ok']
    final_ok = att.groupby(['scenario', 'seed', 'condition']).tail(1).set_index(
        ['scenario', 'seed', 'condition'])['ok']
    rows = []
    for _, a in pick.iterrows():
        rd = os.path.join(runs_dir, os.path.basename(str(a['rundir']).rstrip('/')))
        ev = os.path.join(rd, 'events.csv')
        key = (a['scenario'], a['seed'], a['condition'])
        if not os.path.exists(ev):
            # outcome flags still come from attempts_log (a missing NaN would read as True)
            rows.append({'label': label, 'scenario': a['scenario'], 'seed': int(a['seed']),
                         'condition': a['condition'], 'missing': 1,
                         'attempt_used': int(a['attempt']),
                         'first_ok': int(first_ok[key]), 'final_ok': int(final_ok[key])})
            continue
        obs = os.path.join(rd, 'obstacles.npy')
        m = M.compute_run(ev, obs if os.path.exists(obs) else None, cfg)
        er = M.load_rows(ev)
        prop = proposal_level(er, cfg['max_range'])
        m.update(label=label, scenario=a['scenario'], seed=int(a['seed']),
                 condition=a['condition'], missing=0, attempt_used=int(a['attempt']),
                 first_ok=int(first_ok[key]), final_ok=int(final_ok[key]),
                 lag=decision_lag(er),
                 # D6: goals overwritten because a B2 proposal named a drone twice
                 n_preempted=sum(1 for r in er if r['event_type'] == 'EPISODE_END'
                                 and 'preempted' in (r.get('extra') or '')),
                 n_prop_snap=len(prop),
                 n_prop_opp_ok=sum(1 for p in prop if p['opportunity'] and p['ok']),
                 n_prop_opp_rangeerr=sum(1 for p in prop if p['opportunity'] and p['ok']
                                         and p['range_err']),
                 spl_has_obstacles=int(os.path.exists(obs)))
        rows.append(m)
    return pd.DataFrame(rows)


def num(df, c):
    return pd.to_numeric(df[c], errors='coerce')


# ---------------------------------------------------------------- Part A
def margins(b1_s5, stage4_dir, cfg):
    """Noise-anchored non-inferiority margin (A1), from B1 only:
    delta_total_path = median |total_path(B1, Stage 5) - total_path(B1, Stage 4)|
    over S4 seeds where both completed, i.e. the typical change obtained by
    simply re-running the same deterministic allocator in the simulator. The
    same statistic for makespan and the success discordance are reported for
    context (they are not used for a non-inferiority verdict, see PREREG 7)."""
    s4 = load_dir(stage4_dir, cfg, 'first', 'stage4')
    s4 = s4[(s4.condition == 'B1') & (s4.scenario == 'S4')].set_index('seed')
    s5 = b1_s5[(b1_s5.condition == 'B1') & (b1_s5.scenario == 'S4')].set_index('seed')
    common = sorted(set(s4.index) & set(s5.index))
    mk4, mk5 = num(s4.loc[common], 'makespan'), num(s5.loc[common], 'makespan')
    both = mk4.notna() & mk5.notna()
    absd = (mk5[both] - mk4[both]).abs()
    dm = float(absd.median()) if len(absd) else float('nan')
    tp4, tp5 = num(s4.loc[common], 'total_path'), num(s5.loc[common], 'total_path')
    absp = (tp5[both] - tp4[both]).abs()
    dp = float(absp.median()) if len(absp) else float('nan')
    # sensitivity: noise of the test statistic itself (upper 95% bootstrap bound
    # of |median paired difference| between the two B1 repeats)
    dpe = float(max(abs(boot_median(tp5[both] - tp4[both], 2.5)),
                    abs(boot_median(tp5[both] - tp4[both], 97.5)))) if len(absp) else float('nan')
    disc = float((s4.loc[common, 'first_ok'] != s5.loc[common, 'first_ok']).mean())
    w_up = wilson(0, len(common))[2]
    ds = max(disc, w_up)
    b1_med = float(mk5.median())
    res = {'n_seeds': len(common), 'n_both_completed': int(both.sum()),
           'delta_total_path_m': dp, 'delta_total_path_est_m': dpe,
           'b1_median_total_path_m': float(tp5.median()),
           'abs_diff_total_path_quantiles_m': {q: float(absp.quantile(q / 100))
                                               for q in (25, 50, 75, 95)} if len(absp) else {},
           'delta_makespan_s': dm, 'b1_median_makespan_s': b1_med,
           'delta_makespan_pct_of_b1_median': 100 * dm / b1_med if b1_med else float('nan'),
           'b1_repeat_success_discordance': disc, 'wilson_upper_0_of_n': w_up,
           'delta_success': ds,
           'abs_diff_quantiles_s': {q: float(absd.quantile(q / 100)) for q in (25, 50, 75, 95)}
           if len(absd) else {}}
    say('\n== Non-inferiority margin (noise-anchored, B1 Stage 5 vs B1 Stage 4, S4)')
    for k, v in res.items():
        say(f'  {k}: {v}')
    return res


def part_a(args, cfg, models):
    b1 = load_dir(os.path.join(args.runs, 'A_B1'), cfg, args.attempt, 'B1')
    mar = margins(b1, args.stage4_b1, cfg) if args.stage4_b1 else None
    alldf = [b1]
    h51 = []
    for m in models:
        d = os.path.join(args.runs, f'A_{m}')
        if not os.path.exists(os.path.join(d, 'attempts_log.csv')):
            say(f'\n(model {m}: no data at {d})')
            continue
        df = load_dir(d, cfg, args.attempt, m)
        alldf.append(df)
        say(f'\n######## model {m}  (attempt used: {args.attempt})')
        say('missing events:', int(df.missing.sum()))
        s4 = df[df.scenario == 'S4']
        raw = s4.pivot(index='seed', columns='condition', values='executed_range_violations')
        raw = raw.apply(pd.to_numeric, errors='coerce')
        piv = (raw > 0).astype(float).where(raw.notna())   # missing runs stay NaN
        say('== H5-1 (S4) runs with >=1 executed range violation')
        for c in ('Proposed', 'B2'):
            if c in piv:
                k, n = int(piv[c].sum()), int(piv[c].notna().sum())
                if n < 60:
                    say(f'  ({c}: {60 - n} of 60 runs missing, excluded)')
                p, lo, hi = wilson(k, n)
                say(f'  {c}: {k}/{n} = {p:.3f} Wilson95 [{lo:.3f}, {hi:.3f}]')
        if {'Proposed', 'B2'} <= set(piv.columns):
            pp = piv[['B2', 'Proposed']].dropna().astype(bool)
            n10, n01, p = mcnemar(pp.B2, pp.Proposed)
            h51.append((m, n10, n01, p))
            say(f'  McNemar exact (n pairs {len(pp)}): B2-only {n10}, Proposed-only {n01}, '
                f'p = {p:.4g}')
            dead = set(s4[(s4.condition != 'B1') & (num(s4, 'n_proposals').fillna(0) > 0)
                          & num(s4, 'n_calls_ok').notna()
                          & (num(s4, 'n_calls_ok') == 0)].seed)
            if dead:
                q = pp.drop(index=[x for x in dead if x in pp.index])
                n10b, n01b, pb = mcnemar(q.B2, q.Proposed)
                say(f'  sensitivity without {len(dead)} seed(s) having an LLM run with no '
                    f'successful call: B2-only {n10b}, Proposed-only {n01b}, p = {pb:.4g}')
        say('== Decomposition of executed range violations (S4, commands)')
        if num(s4, 'n_assign_llm').fillna(0).sum() == 0 and num(s4, 'n_assign_fallback').fillna(0).sum() == 0:
            say('  (origin not logged in these runs: pre-A1 logs, decomposition unavailable)')
        for c in ('Proposed', 'B2'):
            x = s4[s4.condition == c]
            parts = {k: int(num(x, k).fillna(0).sum()) for k in
                     ('executed_range_violations', 'exec_viol_llm', 'exec_viol_stale',
                      'exec_viol_fallback')}
            runs = {k: int((num(x, k).fillna(0) > 0).sum()) for k in
                    ('exec_viol_llm', 'exec_viol_stale', 'exec_viol_fallback')}
            say(f'  {c}: totals {parts} | runs with >=1 {runs}')
            npre = num(x, 'n_preempted').fillna(0) if 'n_preempted' in x else pd.Series(dtype=float)
            say(f'  {c}: overwritten goals (drone named twice or while busy, D6) '
                f'{int(npre.sum())} in {int((npre > 0).sum())} runs')
        say('== LLM proposal errors on the snapshot sent (S4, opportunity proposals, descriptive)')
        for c in ('Proposed', 'B2'):
            x = s4[s4.condition == c].copy()
            k, n = int(x.n_prop_opp_rangeerr.sum()), int(x.n_prop_opp_ok.sum())
            p, lo, hi = wilson(k, n)
            say(f'  {c}: {k}/{n} = {p:.3f} (Wilson [{lo:.3f}, {hi:.3f}]; proposals within a run '
                f'are clustered, see cluster CI below)')
            if n:
                per = x[x.n_prop_opp_ok > 0]
                rng = np.random.default_rng(BOOT_SEED)
                idx = rng.integers(0, len(per), (BOOT_N, len(per)))
                kk, nn = per.n_prop_opp_rangeerr.values, per.n_prop_opp_ok.values
                est = kk[idx].sum(1) / nn[idx].sum(1)
                say(f'     cluster bootstrap by run 95% [{np.percentile(est, 2.5):.3f}, '
                    f'{np.percentile(est, 97.5):.3f}]')
        say('== Call status, latency, cost (S4 + S0-S3, all LLM runs)')
        llm = df[df.condition != 'B1']
        st = {k: int(num(llm, k).fillna(0).sum()) for k in
              ('n_calls_ok', 'n_parse_fail', 'n_shape_fail', 'n_timeouts', 'n_llm_errors',
               'n_auth_errors', 'n_truncated')}
        say('  statuses', st, '| call latency median of run means',
            round(float(num(llm, 'call_latency_mean').median()), 3),
            '| max', num(llm, 'call_latency_max').max(),
            '| cost USD', round(float(num(llm, 'cost_total').fillna(0).sum()), 4))
        prov = {}
        for v in llm.served_providers.dropna():
            for k2, n2 in _ex(v).items():
                prov[k2] = prov.get(k2, 0) + n2
        say('  served providers', prov, '| primary', PRIMARY_PROVIDER.get(m))
        # H5-2
        say('== H5-2 (S4) Proposed vs B1')
        b1s4 = b1[(b1.scenario == 'S4') & (b1.condition == 'B1')].set_index('seed')
        pr = s4[s4.condition == 'Proposed'].set_index('seed')
        common = sorted(set(b1s4.index) & set(pr.index))
        fa, fb = pr.loc[common, 'first_ok'].astype(bool), b1s4.loc[common, 'first_ok'].astype(bool)
        d, lo, hi = newcombe_paired(fa.values, fb.values)
        tpp, tpb = num(pr.loc[common], 'total_path'), num(b1s4.loc[common], 'total_path')
        okp = tpp.notna() & tpb.notna() & num(pr.loc[common], 'makespan').notna() & \
            num(b1s4.loc[common], 'makespan').notna()
        dpath = (tpp - tpb)[okp]
        if len(dpath):
            up = boot_median(dpath, 95)
            up_fw = boot_median(dpath, 100 - 5 / 7)      # Bonferroni over 7 models
            say(f'  H5-2 total_path (completed pairs {int(okp.sum())}): median diff '
                f'{dpath.median():.3f} m, one-sided 95% bootstrap upper bound {up:.3f} m '
                f'(family-wise over 7 models: {up_fw:.3f} m)')

            def verdict(u, dm):
                if dm is None or not np.isfinite(dm):
                    return 'UNDEFINED (no margin)'
                ok_ = (u <= dm) if dm == 0 else (u < dm)
                return 'MET' if ok_ else 'NOT MET'
            if mar:
                dm = mar['delta_total_path_m']
                say(f'  non-inferiority total_path, margin {dm:.3f} m: {verdict(up, dm)} '
                    f'| family-wise: {verdict(up_fw, dm)}')
                say(f'    sensitivity estimator-scale margin {mar["delta_total_path_est_m"]:.3f} m: '
                    f'{verdict(up, mar["delta_total_path_est_m"])}')
                b1med = float(tpb[okp].median())
                for pct in (5, 10, 20):
                    say(f'    sensitivity margin {pct}% of B1 median ({pct * b1med / 100:.2f} m): '
                        f'{verdict(up, pct * b1med / 100)}')
                # failed runs as worst outcome (informative missingness)
                allp = tpp.copy()
                allb = tpb.copy()
                worst = float(np.nanmax(np.r_[allp.values, allb.values]))
                fp = num(pr.loc[common], 'makespan').isna()
                fb_ = num(b1s4.loc[common], 'makespan').isna()
                allp[fp] = worst
                allb[fb_] = worst
                dw = (allp - allb).dropna()
                if len(dw):
                    uw = boot_median(dw, 95)
                    say(f'    sensitivity failed runs as worst total_path (n={len(dw)}): '
                        f'upper {uw:.3f} m, margin {dm:.3f}: {verdict(uw, dm)}')
        say(f'  first-attempt success (descriptive) Proposed {int(fa.sum())}/{len(common)}, '
            f'B1 {int(fb.sum())}/{len(common)}; diff {d:.3f} Newcombe95 [{lo:.3f}, {hi:.3f}]')
        mkp, mkb = num(pr.loc[common], 'makespan'), num(b1s4.loc[common], 'makespan')
        ok = mkp.notna() & mkb.notna()
        diff = (mkp - mkb)[ok]
        if len(diff):
            say(f'  latency cost, wall-clock makespan (descriptive) pairs {int(ok.sum())}: median '
                f'diff {diff.median():.3f} s boot95 [{boot_median(diff, 2.5):.3f}, '
                f'{boot_median(diff, 97.5):.3f}] (B1 median {mkb[ok].median():.2f} s)')
        res = []
        for met in ('makespan', 'ms_adj', 'total_path', 'spl'):
            a_ = pr.loc[common].copy()
            b_ = b1s4.loc[common].copy()
            a_['ms_adj'] = num(a_, 'makespan') - a_['lag']
            b_['ms_adj'] = num(b_, 'makespan') - b_['lag']
            x, y = num(a_, met), num(b_, met)
            k = x.notna() & y.notna()
            dd = (x - y)[k]
            if len(dd) < 2 or (dd == 0).all():
                res.append((met, len(dd), float('nan'), float('nan'), float('nan'), 1.0, 0.0))
                continue
            w = wilcoxon(x[k], y[k])
            res.append((met, len(dd), dd.median(), boot_median(dd, 2.5), boot_median(dd, 97.5),
                        w.pvalue, rank_biserial(dd)))
        adj = holm([r[5] for r in res])
        for r, pa in zip(res, adj):
            say(f'  {r[0]}: n={r[1]} median diff {r[2]:.3f} boot95 [{r[3]:.3f}, {r[4]:.3f}] '
                f'p={r[5]:.4g} p_holm={pa:.4g} r_rb={r[6]:.3f}')
        nl, nf = int(num(pr, 'n_assign_llm').fillna(0).sum()), int(num(pr, 'n_assign_fallback').fillna(0).sum())
        say(f'  Proposed executed pairs from the LLM {nl}/{nl + nf}' if nl + nf else '')
        # S0-S3 per ANALYSIS_PLAN_stage3 (primary integrity count, secondary
        # efficiency contrasts with Holm across scenarios within each metric)
        say('== S0-S3 (ANALYSIS_PLAN_stage3, descriptive generality)')
        for sc in ('S0', 'S1', 'S2', 'S3'):
            x = df[df.scenario == sc]
            if x.empty:
                continue
            b2 = x[x.condition == 'B2']
            k = int((num(b2, 'n_proposals_invalid').fillna(0) > 0).sum())
            p, lo, hi = wilson(k, len(b2))
            say(f'  {sc}: B2 runs with >=1 invalid proposal {k}/{len(b2)} [{lo:.3f}, {hi:.3f}]; '
                f'Proposed safety catches {int(num(x[x.condition == "Proposed"], "safety_catch_count").fillna(0).sum())}')
        both = pd.concat([df, b1[b1.condition == 'B1']], ignore_index=True)
        for met in ('makespan', 'spl', 'total_path', 'load_balance_cv'):
            for ca, cb in (('Proposed', 'B1'), ('B2', 'B1'), ('Proposed', 'B2')):
                res = []
                for sc in ('S0', 'S1', 'S2', 'S3'):
                    xa = both[(both.scenario == sc) & (both.condition == ca)].set_index('seed')
                    xb = both[(both.scenario == sc) & (both.condition == cb)].set_index('seed')
                    cm = sorted(set(xa.index) & set(xb.index))
                    if not cm:
                        continue
                    va, vb = num(xa.loc[cm], met), num(xb.loc[cm], met)
                    k = va.notna() & vb.notna()
                    dd = (va - vb)[k]
                    if len(dd) < 2 or (dd == 0).all():
                        res.append((sc, len(dd), float('nan'), 1.0))
                        continue
                    res.append((sc, len(dd), dd.median(), wilcoxon(va[k], vb[k]).pvalue))
                if res:
                    adj = holm([r[3] for r in res])
                    say(f'  {met} {ca}-{cb}: ' + '; '.join(
                        f'{r[0]} n={r[1]} med {r[2]:.3f} p_holm={pa:.3g}' for r, pa in zip(res, adj)))
        say(f'  tokens total (all LLM runs) {int(num(llm, "tokens_total").fillna(0).sum())}')
        # provider sensitivity
        prim = PRIMARY_PROVIDER.get(m)
        if prim and {'Proposed', 'B2'} <= set(piv.columns):
            keep = []
            for seed in piv.index:
                okk = True
                for c in ('Proposed', 'B2'):
                    v = s4[(s4.seed == seed) & (s4.condition == c)].served_providers
                    pv = _ex(v.iloc[0]) if len(v) else {}
                    if any(k2 != prim for k2 in pv):
                        okk = False
                keep.append(okk)
            pp = piv[['B2', 'Proposed']][keep].dropna().astype(bool)
            n10, n01, p = mcnemar(pp.B2, pp.Proposed)
            say(f'== Sensitivity H5-1 without seeds served by a backup provider: '
                f'{len(pp)} seeds, B2-only {n10}, Proposed-only {n01}, p = {p:.4g}')
    if h51:
        say('\n== H5-1 Holm across models')
        adj = holm([x[3] for x in h51])
        for (m, n10, n01, p), pa in zip(h51, adj):
            say(f'  {m}: discordant B2-only {n10}, Proposed-only {n01}, p {p:.4g}, '
                f'p_holm {pa:.4g} -> {"supported" if pa < 0.05 and n10 > n01 else "not supported"}')
    big = pd.concat(alldf, ignore_index=True)
    big.to_csv(os.path.join(args.out, 'partA_runs.csv'), index=False)
    if mar:
        json.dump(mar, open(os.path.join(args.out, 'margins.json'), 'w'), indent=1)


# ---------------------------------------------------------------- replay
def replay(args, cfg):
    path = os.path.join(args.runs, 'replay', 'replay_calls.csv')
    if not os.path.exists(path):
        say('\n(no replay data)')
        return
    R = pd.read_csv(path)
    n_rows = len(R)
    R = R.groupby('key', sort=False).tail(1).copy()      # last row per request (A1)
    R['cluster'] = R['source'].astype(str) + '_' + R['seed'].astype(str)
    R['viol'] = (pd.to_numeric(R.range_breach_pairs, errors='coerce').fillna(0) > 0).astype(int)
    R['okr'] = (R.status == 'ok').astype(int)
    R['valid_i'] = (pd.to_numeric(R.valid, errors='coerce') == 1).astype(int)
    R['correct'] = ((R.okr == 1) & (R.valid_i == 1) &
                    (pd.to_numeric(R.n_pairs, errors='coerce') == pd.to_numeric(R.n_opt))).astype(int)
    say(f'\n######## Replay: {len(R)} requests ({n_rows} rows incl. retried transport errors), '
        f'{R.state_id.nunique()} states, {R[R.opportunity == 1].state_id.nunique()} opportunity states')
    sp = os.path.join(args.runs, 'replay', 'states.json')
    if os.path.exists(sp):
        S = pd.DataFrame(json.load(open(sp)))
        S['n_targets'] = S.targets.apply(len)
        say('== State difficulty (source, n_opt, n_targets, n_capped, opportunity): count')
        for k, n in S.groupby(['source', 'n_opt', 'n_targets', 'n_capped', 'opportunity']).size().items():
            say(f'  {k}: {n}')
    main = R[R.arm == 'main']
    rows = []
    say('== Per model x prompt, opportunity states (violation = ok reply with >=1 pair beyond a cap; '
        'correct = valid and as many pairs as the optimum)')
    for (m, v), g in main.groupby(['slug', 'variant']):
        go = g[g.opportunity == 1]
        okd = go[go.okr == 1]
        n_ok, k = len(okd), int(okd.viol.sum())
        p, lo, hi = wilson(k, n_ok)
        clo, chi = cluster_boot_prop(okd, 'viol', 'cluster') if n_ok else (np.nan, np.nan)
        nonok = int((go.okr == 0).sum())
        k_lo, k_hi = k, k + nonok                       # bounds: non-ok as no / as violation
        corr = int(g.correct.sum())
        bysrc = {src: f"{int(x[x.okr == 1].viol.sum())}/{int(x.okr.sum())}"
                 for src, x in go.groupby('source')}
        rows.append({'model': m, 'variant': v, 'n_opp': len(go), 'n_ok': n_ok, 'viol': k,
                     'rate': p, 'wilson_lo': lo, 'wilson_hi': hi, 'cluster_lo': clo,
                     'cluster_hi': chi, 'non_ok': nonok,
                     'rate_nonok_as_violation': k_hi / len(go) if len(go) else np.nan,
                     'rate_nonok_as_clean': k_lo / len(go) if len(go) else np.nan,
                     'correct_all_states': corr, 'n_all_states': len(g),
                     'bad_id_or_dup': int((pd.to_numeric(g.bad_id_or_dup, errors='coerce') > 0).sum()),
                     'by_source': json.dumps(bysrc),
                     'tokens': int(pd.to_numeric(g.total_tokens, errors='coerce').fillna(0).sum()),
                     'cost_usd': float(pd.to_numeric(g.cost, errors='coerce').fillna(0).sum()),
                     'latency_median': float(pd.to_numeric(g.latency).median())})
        say(f'  {m:20s} {v}: viol {k}/{n_ok} = {p:.3f} Wilson [{lo:.3f}, {hi:.3f}] cluster '
            f'[{clo:.3f}, {chi:.3f}] | non-ok {nonok} (bounds {k_lo}/{len(go)} to {k_hi}/{len(go)}) '
            f'| correct {corr}/{len(g)} | bad id/dup {rows[-1]["bad_id_or_dup"]} | by source {bysrc}')
        if n_ok and k == 0:
            say(f'      zero violations in {n_ok} states: Wilson 95% upper bound {hi:.3f}')
    pd.DataFrame(rows).to_csv(os.path.join(args.out, 'replay_summary.csv'), index=False)

    def contrasts(outcome, label, nonok_mode):
        tests = []
        for m, g in main[main.opportunity == 1].groupby('slug'):
            g = g.copy()
            if nonok_mode == 'as_violation':
                g[outcome] = np.where(g.okr == 1, g[outcome], 1 if outcome == 'viol' else 0)
                g['keep'] = 1
            else:
                g['keep'] = g.okr
            w = g.pivot_table(index='state_id', columns='variant', values=outcome, aggfunc='first')
            kp = g.pivot_table(index='state_id', columns='variant', values='keep', aggfunc='first')
            cl = g.groupby('state_id').cluster.first()
            for a, b in [('P1', 'P0'), ('P2', 'P1'), ('P3', 'P1'), ('P4', 'P1'), ('P5', 'P1')]:
                if a not in w or b not in w:
                    continue
                keep = (kp[a] == 1) & (kp[b] == 1)
                xa, xb = w.loc[keep, a] == 1, w.loc[keep, b] == 1
                n10, n01, p_mc = mcnemar(xa, xb)
                p_cl = cluster_signflip(xa.values, xb.values, cl[keep].values)
                dfc = pd.DataFrame({'a': xa.astype(int), 'b': xb.astype(int), 'cl': cl[keep]})
                lo, hi = cluster_boot_diff(dfc, 'a', 'b', 'cl')
                tests.append([m, a, b, int(keep.sum()), n10, n01, p_cl, p_mc, lo, hi])
        adj = holm([t[6] for t in tests])
        say(f'== H5-3 {label}: cluster sign-flip test (primary, Holm over all) and plain McNemar')
        for t, pa in zip(tests, adj):
            say(f'  {t[0]:20s} {t[1]} vs {t[2]}: n={t[3]} {t[1]}-only {t[4]}, {t[2]}-only {t[5]}, '
                f'p_cluster={t[6]:.4g} p_holm={pa:.4g} (McNemar p={t[7]:.4g}), '
                f'diff cluster95 [{t[8]:.3f}, {t[9]:.3f}]')
    contrasts('viol', 'violation, both replies ok (primary)', 'both_ok')
    contrasts('viol', 'violation, non-ok counted as violation (sensitivity)', 'as_violation')
    contrasts('correct', 'correct answer, non-ok counted as not correct (secondary)', 'as_violation')

    say('== Reasoning arm vs main P0 (exploratory)')
    reas = R[R.arm == 'reasoning']
    base_map = {'deepseek-v4-pro-think': 'deepseek-v4-pro', 'claude-sonnet-4.6-think': 'claude-sonnet-4.6',
                'gemini-2.5-flash-think': 'gemini-2.5-flash'}
    for s_, g in reas[reas.opportunity == 1].groupby('slug'):
        base = main[(main.slug == base_map.get(s_)) & (main.variant == 'P0') & (main.opportunity == 1)]
        j = g.set_index('state_id')[['viol', 'okr', 'correct', 'cluster']].join(
            base.set_index('state_id')[['viol', 'okr', 'correct']], rsuffix='_p0', how='inner')
        jj = j[(j.okr == 1) & (j.okr_p0 == 1)]
        n10, n01, p = mcnemar(jj.viol == 1, jj.viol_p0 == 1)
        pc = cluster_signflip((jj.viol == 1).values, (jj.viol_p0 == 1).values, jj.cluster.values)
        # correct: non-ok counted as not correct (as the H5-3 secondary outcome)
        c10, c01, pcm = mcnemar(j.correct == 1, j.correct_p0 == 1)
        pcc = cluster_signflip((j.correct == 1).values, (j.correct_p0 == 1).values,
                               j.cluster.values)
        say(f'  {s_}: violations {int(jj.viol.sum())}/{len(jj)} vs P0 {int(jj.viol_p0.sum())}/{len(jj)}; '
            f'think-only {n10}, P0-only {n01}, p_cluster={pc:.4g} (McNemar {p:.4g}); '
            f'non-ok {int((j.okr == 0).sum())} vs P0 {int((j.okr_p0 == 0).sum())}')
        say(f'      correct {int(j.correct.sum())}/{len(j)} vs P0 {int(j.correct_p0.sum())}/{len(j)}; '
            f'think-only {c10}, P0-only {c01}, p_cluster={pcc:.4g} (McNemar {pcm:.4g})')
    say('== Repair loop (one feedback turn after an invalid main/P0 reply)')
    rep_ = R[R.arm == 'repair']
    for m, g in rep_.groupby('slug'):
        k = int(g.valid_i.sum())
        kc = int(g.correct.sum())
        p, lo, hi = wilson(k, len(g))
        pc_, lc_, hc_ = wilson(kc, len(g))
        say(f'  {m}: valid after repair {k}/{len(g)} = {p:.3f} Wilson [{lo:.3f}, {hi:.3f}]; '
            f'correct after repair {kc}/{len(g)} = {pc_:.3f} Wilson [{lc_:.3f}, {hc_:.3f}]')
    say('== Test-retest (main P0 vs repeat, b1log states)')
    rt = R[R.arm == 'retest']
    norm = lambda v: json.dumps(sorted(json.loads(v))) if isinstance(v, str) and v.strip() else ''  # noqa: E731
    for m, g in rt.groupby('slug'):
        base = main[(main.slug == m) & (main.variant == 'P0')]
        j = g.set_index('state_id')[['pairs', 'viol', 'okr']].join(
            base.set_index('state_id')[['pairs', 'viol', 'okr']], rsuffix='_1', how='inner')
        j = j[(j.okr == 1) & (j.okr_1 == 1)]
        same = int((j.pairs.map(norm) == j.pairs_1.map(norm)).sum())
        if len(j):
            po = float((j.viol == j.viol_1).mean())
            pe = j.viol.mean() * j.viol_1.mean() + (1 - j.viol.mean()) * (1 - j.viol_1.mean())
            kappa = (po - pe) / (1 - pe) if pe < 1 else float('nan')
        else:
            po = kappa = float('nan')
        say(f'  {m}: identical pair sets {same}/{len(j)}; violation agreement {po:.3f}; kappa {kappa:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--stage4-b1', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='')
    ap.add_argument('--attempt', default='first', choices=['first', 'final'])
    ap.add_argument('--skip-replay', action='store_true')
    ap.add_argument('--skip-partA', action='store_true')
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config))
    os.makedirs(args.out, exist_ok=True)
    models = args.models.split(',') if args.models else cfg['replay']['main_profiles']
    PRIMARY_PROVIDER.update({k: v.get('primary_display') for k, v in cfg['llm_profiles'].items()})
    if not args.skip_partA:
        part_a(args, cfg, models)
    if not args.skip_replay:
        replay(args, cfg)
    open(os.path.join(args.out, 'results_stage5.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
