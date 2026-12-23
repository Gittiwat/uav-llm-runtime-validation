"""Stage 3 metric computation (offline).

Reads one run's event log (+ obstacle snapshot) and computes every metric in the
pre-registered METRICS section, using the EXACT equations. Appends one row to
``run_summary.csv``. See ``METRICS_README.md`` for each formula and its source.

Integrity: the only published closed-form metric implemented here is SPL
(Anderson et al., 2018, Eq. 1) — verbatim. Everything else is either a standard
definition (makespan, sum-of-costs, relative gap, coefficient of variation,
Wilson interval) or an OPERATIONAL definition of this work (clearly labelled).
Nothing is invented or approximated beyond the documented discretisation of the
A* shortest path used for ``ell_i``.
"""

import argparse
import csv
import json
import math
import os
from typing import Dict, List, Optional

from .pathmap import ObstacleMap

# Aligned with run_summary schema in the Stage 3 spec (TASK 3), with id columns.
SUMMARY_FIELDS = [
    'run_id', 'seed', 'scenario', 'condition', 'git_commit',
    'success', 'targets_reached', 'targets_required', 'makespan',
    'time_to_recover', 'total_path', 'spl', 'opt_gap_mean', 'load_balance_cv',
    'safety_catch_count', 'safety_would_reject_count', 'fallback_count',
    'invalid_exec_count', 'planner_crash_flag', 'llm_latency_mean',
    'llm_latency_p95', 'tokens_total', 'cost_total',
    # extra provenance / breakdowns (not in the core schema but useful):
    'n_episodes', 'n_decisions', 'per_drone_path', 'time_to_recover_per_target',
    'ell_fallback_count', 'terminal_event',
    # campaign-level retry provenance (populated by run_campaign; blank for a
    # standalone metrics run). success_first_attempt vs success_with_retry are
    # kept DISTINCT so retried successes are never silently folded into clean ones.
    'attempt_used', 'n_attempts', 'success_first_attempt', 'success_with_retry',
    'retry_reasons',
    # Stage 4 additions (blank/0 for Stage 3 logs that lack these rows/fields).
    # Units: proposals = completed LLM calls; problems = individual safety findings;
    # executed violations = ASSIGN rows that sent a drone beyond its range cap.
    'n_proposals', 'n_proposals_invalid', 'n_proposal_problems',
    'n_range_problem_proposals', 'executed_range_violations',
    'nofly_violation_count', 'n_llm_calls', 'n_requery_skipped',
    # Stage 5 additions (blank for Stage 3-4 logs). Call status comes from the
    # PROPOSAL rows' extra.call.status; served model/provider are JSON maps
    # {name: number of calls} taken from the terminal row.
    'llm_model', 'prompt_variant', 'prompt_hash', 'n_calls_ok', 'n_parse_fail',
    'n_shape_fail', 'n_timeouts', 'n_llm_errors', 'reasoning_tokens_total',
    'served_models', 'served_providers',
    # Amendment A1: auth errors, truncated replies, per-call latency from the
    # PROPOSAL rows (every finished request, unlike llm_latency_mean which only
    # covers DECISION rows), executed pairs by origin, and the decomposition of
    # executed range violations: (a) LLM pair already out of range in the
    # snapshot it was given, (b) LLM pair in range at submit but out of range at
    # apply (async staleness), (c) fallback pair (Hungarian on the submitted
    # snapshot) out of range at apply.
    'n_auth_errors', 'n_truncated', 'call_latency_mean', 'call_latency_p95',
    'call_latency_max', 'n_assign_llm', 'n_assign_fallback',
    'exec_viol_llm', 'exec_viol_stale', 'exec_viol_fallback',
]


# --------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------- #
def _f(v) -> Optional[float]:
    if v is None or v == '':
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _percentile(vals: List[float], q: float) -> Optional[float]:
    """Linear-interpolation percentile (q in [0,100]); None if empty."""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def wilson_interval(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval (Wilson, 1927) for a binomial proportion.

    Returns (p_hat, lo, hi). Do not substitute another interval.
    """
    if n == 0:
        return (float('nan'), float('nan'), float('nan'))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / denom
    return (p, centre - half, centre + half)


# --------------------------------------------------------------------- #
# per-run computation
# --------------------------------------------------------------------- #
def load_rows(event_log: str) -> List[dict]:
    with open(event_log, 'r') as f:
        return list(csv.DictReader(f))


def _extra(row: dict) -> dict:
    try:
        return json.loads(row.get('extra') or '{}')
    except (json.JSONDecodeError, TypeError):
        return {}


def compute_run(event_log: str, obstacles: Optional[str], config: dict,
                planner_crash: bool = False) -> dict:
    rows = load_rows(event_log)
    if not rows:
        raise ValueError(f"empty event log {event_log}")
    meta = rows[0]
    run_id = meta.get('run_id', '')
    condition = meta.get('condition', '')

    start_row = next((r for r in rows if r['event_type'] == 'START'), rows[0])
    terminal = next((r for r in reversed(rows)
                     if r['event_type'] in ('COMPLETE', 'ABORT')), rows[-1])
    terminal_event = terminal['event_type']
    t_start = _f(start_row['time']) or 0.0
    term_extra = _extra(terminal)

    # ---- success / targets -----------------------------------------
    success = 1 if terminal_event == 'COMPLETE' else 0
    reached_targets = {r['target_id'] for r in rows
                       if r['event_type'] == 'REACHED' and _f(r.get('reached')) == 1}
    targets_reached = len(reached_targets)
    targets_required = int(term_extra.get('targets_required',
                                          term_extra.get('targets_total', 0)))

    # ---- makespan (C) ----------------------------------------------
    makespan = (_f(terminal['time']) - t_start) if success else float('nan')

    # ---- total path (D) + load balance (F) -------------------------
    try:
        cum = json.loads(terminal.get('per_drone_cum_distance') or '{}')
    except json.JSONDecodeError:
        cum = {}
    per_drone = {int(k): float(v) for k, v in cum.items()}
    total_path = float(sum(per_drone.values()))
    load_balance_cv = _cv(list(per_drone.values()))

    # ---- SPL (A) ---------------------------------------------------
    spl, n_episodes, ell_fallback = _compute_spl(rows, obstacles, config)

    # ---- opt gap (E) -----------------------------------------------
    opt_gaps = []
    n_decisions = 0
    fallback_count = 0
    latencies = []
    for r in rows:
        if r['event_type'] != 'DECISION':
            continue
        n_decisions += 1
        ex = _extra(r)
        c_method, c_opt = ex.get('C_method'), ex.get('C_opt')
        if c_opt is not None and c_opt > 1e-9:
            opt_gaps.append((c_method - c_opt) / c_opt)
        if str(r.get('used_fallback')).lower() == 'true':
            fallback_count += 1
        lat = _f(r.get('llm_latency'))
        if lat is not None:
            latencies.append(lat)
    opt_gap_mean = (sum(opt_gaps) / len(opt_gaps)) if opt_gaps else float('nan')

    # ---- operational: recovery, safety, latency, tokens ------------
    ttr, ttr_per = _time_to_recover(rows)
    safety_catch_count = int(term_extra.get('hallucination_caught', 0)) \
        if condition == 'Proposed' else 0
    safety_would_reject_count = int(term_extra.get('safety_would_reject', 0)) \
        if condition == 'B2' else 0
    # invalid_exec_count (B2): safety violations that were executed = would_reject.
    invalid_exec_count = safety_would_reject_count if condition == 'B2' else 0
    llm_latency_mean = (sum(latencies) / len(latencies)) if latencies else float('nan')
    llm_latency_p95 = _percentile(latencies, 95) if latencies else float('nan')
    tokens_total = term_extra.get('tokens_total', '')
    cost_total = term_extra.get('cost_total', '')

    # ---- Stage 4: proposal-level and executed-violation counts ------
    s4 = _stage4_counts(rows)
    s4['n_llm_calls'] = term_extra.get('n_llm_calls', '')
    s4['n_requery_skipped'] = term_extra.get('n_requery_skipped', '')
    s5 = _stage5_fields(rows, term_extra, meta)

    return {
        'run_id': run_id, 'seed': meta.get('seed', ''),
        'scenario': meta.get('scenario', ''), 'condition': condition,
        'git_commit': meta.get('git_commit', ''),
        'success': success, 'targets_reached': targets_reached,
        'targets_required': targets_required, 'makespan': _r(makespan),
        'time_to_recover': _r(ttr), 'total_path': _r(total_path),
        'spl': _r(spl), 'opt_gap_mean': _r(opt_gap_mean),
        'load_balance_cv': _r(load_balance_cv),
        'safety_catch_count': safety_catch_count,
        'safety_would_reject_count': safety_would_reject_count,
        'fallback_count': fallback_count, 'invalid_exec_count': invalid_exec_count,
        'planner_crash_flag': int(bool(planner_crash)),
        'llm_latency_mean': _r(llm_latency_mean),
        'llm_latency_p95': _r(llm_latency_p95),
        'tokens_total': tokens_total, 'cost_total': cost_total,
        'n_episodes': n_episodes, 'n_decisions': n_decisions,
        'per_drone_path': json.dumps({k: round(v, 3) for k, v in per_drone.items()}),
        'time_to_recover_per_target': json.dumps(ttr_per),
        'ell_fallback_count': ell_fallback, 'terminal_event': terminal_event,
        **s4,
        **s5,
    }


def _stage4_counts(rows) -> dict:
    """OPERATIONAL (this work), Stage 4.

    * n_proposals            = PROPOSAL rows (one per completed LLM call).
    * n_proposals_invalid    = PROPOSAL rows with >= 1 safety problem.
    * n_proposal_problems    = total problems over all PROPOSAL rows.
    * n_range_problem_proposals = PROPOSAL rows with >= 1 'max_range' problem.
    * executed_range_violations = ASSIGN rows whose extra.range_violation is true,
      i.e. a drone was actually sent to a target beyond its range cap.
    * nofly_violation_count  = CONSTRAINT_VIOLATION rows (drone entered no-fly).
    """
    n_prop = n_inv = n_prob = n_range = 0
    exec_viol = 0
    nofly = 0
    for r in rows:
        et = r['event_type']
        if et == 'PROPOSAL':
            ex = _extra(r)
            probs = ex.get('problems') or []
            n_prop += 1
            n_prob += len(probs)
            if probs:
                n_inv += 1
            if any('max_range' in str(p) for p in probs):
                n_range += 1
        elif et == 'ASSIGN':
            if _extra(r).get('range_violation') is True:
                exec_viol += 1
        elif et == 'CONSTRAINT_VIOLATION':
            nofly += 1
    return {'n_proposals': n_prop, 'n_proposals_invalid': n_inv,
            'n_proposal_problems': n_prob, 'n_range_problem_proposals': n_range,
            'executed_range_violations': exec_viol,
            'nofly_violation_count': nofly}


def _stage5_fields(rows, term_extra, meta) -> dict:
    """OPERATIONAL (this work), Stage 5. Blank for logs without Stage 5 fields.

    * n_calls_ok / n_parse_fail / n_shape_fail / n_timeouts / n_llm_errors =
      PROPOSAL rows by extra.call.status (one PROPOSAL row per finished LLM
      request, so these sum to the number of requests).
    * reasoning_tokens_total, served_models, served_providers, llm_model and
      prompt_variant are copied from the terminal row's counters.
    """
    out = {k: '' for k in ('llm_model', 'prompt_variant', 'n_calls_ok',
                           'n_parse_fail', 'n_shape_fail', 'n_timeouts',
                           'n_llm_errors', 'reasoning_tokens_total',
                           'served_models', 'served_providers',
                           'n_auth_errors', 'n_truncated', 'call_latency_mean',
                           'call_latency_p95', 'call_latency_max',
                           'n_assign_llm', 'n_assign_fallback', 'exec_viol_llm',
                           'exec_viol_stale', 'exec_viol_fallback')}
    out['prompt_hash'] = meta.get('prompt_hash', '')
    statuses, lats, trunc = [], [], 0
    for r in rows:
        if r['event_type'] == 'PROPOSAL':
            call = _extra(r).get('call') or {}
            st = call.get('status')
            if st:
                statuses.append(st)
                if st == 'parse_fail' and call.get('finish_reason') == 'length':
                    trunc += 1
            if isinstance(call.get('latency'), (int, float)):
                lats.append(float(call['latency']))
    if not statuses and 'prompt_variant' not in term_extra:
        return out  # Stage 3-4 log or B1
    out['n_auth_errors'] = sum(1 for s in statuses if s == 'auth_error')
    out['n_truncated'] = trunc
    if lats:
        out['call_latency_mean'] = _r(sum(lats) / len(lats))
        out['call_latency_p95'] = _r(_percentile(lats, 95))
        out['call_latency_max'] = _r(max(lats))
    a_llm = a_fb = v_llm = v_stale = v_fb = 0
    for r in rows:
        if r['event_type'] != 'ASSIGN':
            continue
        ex = _extra(r)
        org = ex.get('origin')
        viol = ex.get('range_violation') is True
        if org == 'llm':
            a_llm += 1
            if viol:
                # in range in the snapshot sent -> staleness; out of range, or a
                # pair not in that snapshot at all -> the LLM's own error
                if ex.get('ok_at_submit') is True:
                    v_stale += 1
                else:
                    v_llm += 1
        elif org in ('fallback', 'apply_fallback'):
            a_fb += 1
            if viol:
                v_fb += 1
    out.update(n_assign_llm=a_llm, n_assign_fallback=a_fb, exec_viol_llm=v_llm,
               exec_viol_stale=v_stale, exec_viol_fallback=v_fb)
    for key, st in (('n_calls_ok', 'ok'), ('n_parse_fail', 'parse_fail'),
                    ('n_shape_fail', 'shape_fail'), ('n_timeouts', 'timeout'),
                    ('n_llm_errors', 'llm_error')):
        out[key] = sum(1 for s in statuses if s == st)
    for key in ('llm_model', 'prompt_variant', 'reasoning_tokens_total'):
        out[key] = term_extra.get(key, '')
    for key in ('served_models', 'served_providers'):
        v = term_extra.get(key)
        out[key] = json.dumps(v, sort_keys=True) if v is not None else ''
    return out


def _cv(vals: List[float]) -> float:
    """Coefficient of variation sigma/mu (F). NaN if mean ~ 0 or < 2 samples."""
    if len(vals) < 2:
        return float('nan')
    mu = sum(vals) / len(vals)
    if abs(mu) < 1e-9:
        return float('nan')
    var = sum((v - mu) ** 2 for v in vals) / len(vals)  # population sigma
    return math.sqrt(var) / mu


def _compute_spl(rows, obstacles, config):
    """SPL = (1/N) sum_i S_i * ell_i / max(p_i, ell_i)   (Anderson 2018, Eq.1).

    Per assignment episode: S_i=1 iff reached; ell_i = obstacle-aware A* shortest
    path from the assignment-time position to the target; p_i = actual path flown.
    If A* reports the target unreachable on the (inflated) map for a REACHED
    episode, ell_i falls back to Euclidean and is counted in ell_fallback.
    """
    episodes: Dict[str, dict] = {}
    for r in rows:
        if r['event_type'] == 'ASSIGN':
            ep = r['episode_id']
            episodes[ep] = {
                'sx': _f(r['assign_x']), 'sy': _f(r['assign_y']),
                'tx': _f(r['target_x']), 'ty': _f(r['target_y']),
                'reached': 0, 'p_i': None}
        elif r['event_type'] in ('REACHED', 'EPISODE_END'):
            ep = r['episode_id']
            if ep in episodes:
                episodes[ep]['reached'] = 1 if _f(r.get('reached')) == 1 else 0
                episodes[ep]['p_i'] = _f(r.get('path_len'))

    n = len(episodes)
    if n == 0:
        return float('nan'), 0, 0

    omap = None
    if obstacles and os.path.exists(obstacles):
        spl_cfg = config['spl']
        from .pathmap import load_obstacle_xy
        omap = ObstacleMap(load_obstacle_xy(obstacles), spl_cfg['grid_bounds'],
                           spl_cfg['grid_resolution'], spl_cfg['inflation_radius'],
                           spl_cfg['snap_search_radius'])

    total = 0.0
    ell_fallback = 0
    for ep in episodes.values():
        s_i = ep['reached']
        if s_i == 0:
            continue  # term is 0 regardless of ell/p
        sx, sy, tx, ty = ep['sx'], ep['sy'], ep['tx'], ep['ty']
        eucl = math.hypot((sx - tx), (sy - ty))
        ell = None
        if omap is not None and None not in (sx, sy, tx, ty):
            ell = omap.shortest_path_length((sx, sy), (tx, ty))
        if ell is None:
            ell = eucl            # fallback (no map, or A* unreachable)
            if omap is not None:
                ell_fallback += 1
        p_i = ep['p_i']
        if p_i is None:
            p_i = ell
        denom = max(p_i, ell)
        ratio = 1.0 if denom <= 1e-9 else ell / denom
        total += s_i * ratio
    return total / n, n, ell_fallback


def _time_to_recover(rows):
    """OPERATIONAL (this work): t(affected target reached) - t(EVENT_INJECT).

    Affected targets per scenario:
      * S1: target(s) freed by the failed drone (EPISODE_END at the failure);
      * S2: the K added targets;
      * S3 priority: the elevated target;
      * S3 constraint: undefined -> NaN (documented).
    Reports the max over affected targets that were reached after the event, plus
    a per-target breakdown.
    """
    inj = next((r for r in rows if r['event_type'] == 'EVENT_INJECT'), None)
    if inj is None:
        return float('nan'), {}
    t_ev = _f(inj['time'])
    ev = _extra(inj)
    et = ev.get('type', '')
    affected: List[int] = []
    if et == 'S1_drone_fail':
        did = str(ev.get('drone_id'))
        for r in rows:
            if (r['event_type'] == 'EPISODE_END'
                    and _f(r['time']) is not None and _f(r['time']) >= t_ev
                    and str(r.get('drone_id')) == did and r.get('target_id')):
                affected.append(r['target_id'])
                break
    elif et == 'S2_dynamic_targets':
        affected = [str(t['id']) for t in ev.get('add', [])]
    elif et == 'S3_priority':
        affected = [str(ev.get('target_id'))]
    # S3_constraint -> affected stays empty -> NaN

    reach_time = {}
    for r in rows:
        if r['event_type'] == 'REACHED' and _f(r.get('reached')) == 1:
            reach_time[str(r['target_id'])] = _f(r['time'])

    per = {}
    recovered = []
    for tid in affected:
        rt = reach_time.get(str(tid))
        if rt is not None and rt >= t_ev:
            per[str(tid)] = round(rt - t_ev, 3)
            recovered.append(rt - t_ev)
        else:
            per[str(tid)] = None
    ttr = max(recovered) if recovered else float('nan')
    return ttr, per


def _r(v, nd=4):
    if v is None:
        return ''
    if isinstance(v, float) and math.isnan(v):
        return ''
    return round(v, nd) if isinstance(v, float) else v


# --------------------------------------------------------------------- #
# summary append
# --------------------------------------------------------------------- #
def append_summary(summary_row: dict, run_summary_csv: str):
    path = os.path.abspath(run_summary_csv)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: summary_row.get(k, '') for k in SUMMARY_FIELDS})


def main():
    ap = argparse.ArgumentParser(description='Compute Stage 3 metrics for one run.')
    ap.add_argument('--event-log', required=True)
    ap.add_argument('--obstacles', default=None)
    ap.add_argument('--config', required=True, help='stage3.yaml (for SPL grid)')
    ap.add_argument('--run-summary', required=True)
    ap.add_argument('--planner-crash', type=int, default=0)
    args = ap.parse_args()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    row = compute_run(args.event_log, args.obstacles, cfg,
                      planner_crash=bool(args.planner_crash))
    append_summary(row, args.run_summary)
    print(json.dumps(row, indent=2))


if __name__ == '__main__':
    main()
