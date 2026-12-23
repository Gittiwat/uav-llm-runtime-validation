"""Test fixtures for the Stage 6 analysis: a minimal Stage 5 style event-log writer, a relay.csv
writer and a synthetic campaign generator (run folders + attempts.csv + run_order.csv).
Used only by the tests; it writes just the columns compute_run and the joins read."""
import csv
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, '..', 'experiment'))
if EXP not in sys.path:
    sys.path.insert(0, EXP)
import campaign_lib as C  # noqa: E402
import run_order as RO  # noqa: E402

HEADER = ['time', 'wall_clock', 'run_id', 'seed', 'scenario', 'condition', 'git_commit',
          'prompt_hash', 'event_type', 'episode_id', 'drone_id', 'target_id', 'assign_x',
          'assign_y', 'target_x', 'target_y', 'reached', 'path_len', 'per_drone_cum_distance',
          'allocator', 'used_fallback', 'safety_enabled', 'safety_would_reject', 'rationale',
          'tokens', 'api_cost', 'llm_latency', 'extra']
RELAY_COLS = ['t_ros', 'drone', 'goal_x', 'goal_y', 'goal_z', 'start_x', 'start_y',
              'straight_m', 'path_m', 'n_wp', 'plan_ms', 'found']
W0 = 1795850000.0
PLAN_MAX_RANGE = 666.7
STAGE5_YAML = os.path.abspath(os.path.join(HERE, '..', '..', 'stage5_code', 'llm_orchestrator',
                                           'config', 'stage5.yaml'))


def primary_providers(config=STAGE5_YAML) -> dict:
    import yaml
    with open(config) as f:
        cfg = yaml.safe_load(f)
    return {k: v.get('primary_display') for k, v in (cfg.get('llm_profiles') or {}).items()}


class EventLog:
    def __init__(self, run_id='r', cond='B1', seed=301, scenario='RM6_factory_hitech_T5', w0=W0):
        self.base = {'run_id': run_id, 'seed': str(seed), 'scenario': scenario,
                     'condition': cond}
        self.rows, self.w0, self.ep = [], w0, 0

    def row(self, et, t, wall=None, extra=None, **kw):
        r = {**self.base, 'time': f'{t:.3f}', 'wall_clock': f'{(self.w0 + t if wall is None else wall):.3f}',
             'event_type': et, 'extra': json.dumps(extra) if extra is not None else ''}
        r.update({k: ('' if v is None else str(v)) for k, v in kw.items()})
        self.rows.append(r)
        return r

    def start(self, t=0.0):
        return self.row('START', t, per_drone_cum_distance='{"0": 0.0, "1": 0.0, "2": 0.0}')

    def decision(self, t, drones, targets):
        snap = {'drones': [{'id': i, 'x': x, 'y': y, 'max_range': mr} for i, x, y, mr in drones],
                'targets': [{'id': i, 'x': x, 'y': y, 'priority': 0, 'deadline': None}
                            for i, x, y in targets]}
        return self.row('DECISION', t, extra={'C_method': 1.0, 'C_opt': 1.0, 'n_idle': len(drones),
                                              'n_avail': len(targets), 'snapshot': snap})

    def assign(self, t, drone, tid, tx, ty, ax=0.0, ay=0.0, cap=PLAN_MAX_RANGE, origin='hungarian',
               ok_at_submit=None, wall=None, dist=None):
        self.ep += 1
        dist = round(math.hypot(tx - ax, ty - ay), 3) if dist is None else dist
        return self.row('ASSIGN', t, wall=wall, episode_id=self.ep, drone_id=drone, target_id=tid,
                        assign_x=ax, assign_y=ay, target_x=tx, target_y=ty,
                        extra={'dist': dist, 'cap': cap, 'range_violation': bool(dist > cap),
                               'origin': origin, 'ok_at_submit': ok_at_submit})

    def reached(self, t, drone, tid, ep, path_len=10.0):
        return self.row('REACHED', t, episode_id=ep, drone_id=drone, target_id=tid, reached=1,
                        path_len=path_len, extra={'reach_dist': 0.3})

    def episode_end(self, t, drone, tid, ep, preempted=True):
        """EPISODE_END (reached 0); preempted marks a goal overwritten by a new ASSIGN (D6)."""
        return self.row('EPISODE_END', t, episode_id=ep, drone_id=drone, target_id=tid, reached=0,
                        path_len=0.0, extra={'preempted': True} if preempted else None)

    def inject(self, t, limits):
        return self.row('EVENT_INJECT', t, extra={'type': 'S4_range_limits', 't': t, 'k': len(limits),
                                                  'limits': [{'drone_id': d, 'range_limit': c}
                                                             for d, c in limits]})

    def proposal(self, t, pairs=(), problems=(), snapshot=None, status='ok', provider='Anthropic',
                 latency=5.0):
        ex = {'pairs': [list(p) for p in pairs], 'problems': list(problems),
              'n_problems': len(problems), 'used_fallback': False, 'submit_t': t - latency,
              'call': {'status': status, 'latency': latency, 'served_provider': provider}}
        if snapshot is not None:
            ex['snapshot'] = snapshot
        return self.row('PROPOSAL', t, extra=ex)

    def terminal(self, kind, t, cum=(100.0, 100.0, 100.0), extra=None):
        return self.row(kind, t, per_drone_cum_distance=json.dumps({str(i): v for i, v in enumerate(cum)}),
                        extra=extra or {})

    def write(self, path):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=HEADER)
            w.writeheader()
            for r in self.rows:
                w.writerow({k: r.get(k, '') for k in HEADER})
        return path


def write_relay(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RELAY_COLS)
        w.writeheader()
        for r in rows:
            row = {'goal_z': 5.0, 'start_x': 0.0, 'start_y': 0.0, 'n_wp': 2, 'plan_ms': 10.0,
                   'found': 1, **r}
            row['t_ros'] = f"{float(row['t_ros']):.3f}"
            w.writerow({k: row.get(k, '') for k in RELAY_COLS})
    return path


def write_plan(path, run_id, scene, seed, cond, n, max_range=PLAN_MAX_RANGE, rerun=False, slug=None,
               events=None):
    plan = {'run_id': run_id, 'seed': seed, 'scene': scene, 'condition': 'B1' if cond == 'B1r' else cond,
            'num_drones': 3, 'max_range': max_range,
            'targets': [{'id': i, 'x': 0.0, 'y': 0.0, 'priority': 0} for i in range(n)],
            'events': list(events or [])}
    if rerun:
        plan['rerun'] = True
    if slug:
        plan['llm'] = {'slug': slug}
    with open(path, 'w') as f:
        json.dump(plan, f)
    return path


def write_mem(path, load1):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'used_mb', 'load1'])
        for i in range(4):
            w.writerow([5.0 * i, 3000.0, load1])
    return path


# ----------------------------------------------------------------- synthetic run
def synth_run(rundir, run_id, scene, seed, n, cond, model, violated=False, viol_type='a',
              complete=True, path_violation=False, exposed=True, total_path=1000.0,
              makespan=400.0, provider='Anthropic', calls_ok=True, load1=17.0, aborted=False,
              superseded=False, llm_errors=0):
    """One synthetic run folder. The event fires at t=10 s and caps drone 0 at 150 m.
    violated: one executed ASSIGN of drone 0 at 200 m (> cap) after the event, of type
    'a' (LLM pair out of range on the snapshot), 'b' (stale) or 'c' (fallback).
    path_violation: one ASSIGN of drone 0 with straight 140 m <= cap and path 160 m > cap.
    exposed (B1): a DECISION after the event offers drone 0 a target at 300 m.
    aborted: the log ends with an ABORT row (watchdog) instead of COMPLETE.
    superseded: in the first proposal drone 0 is named twice (B2 D6 path). Its first ASSIGN (to
    target 1) is overwritten in the same callback, closed by EPISODE_END preempted and gets no
    relay row.
    llm_errors: that many extra PROPOSAL rows with call status llm_error (a transient HTTP 503,
    no snapshot) at t = 1 s (an LLM run with a partial outage)."""
    os.makedirs(rundir, exist_ok=True)
    llm = cond in ('Proposed', 'B2')
    plan_cond = 'B1' if cond == 'B1r' else cond
    ev = EventLog(run_id, plan_cond, seed, f'RM6_{scene}_T{n}')
    relay = []
    ev.start(0.0)
    cap = 150.0

    def emit(t, drone, tid, dist, capv, origin, ok_sub, path_m):
        tx, ty = dist, 0.0
        r = ev.assign(t, drone, tid, tx, ty, cap=capv, origin=origin, ok_at_submit=ok_sub)
        relay.append({'t_ros': float(r['wall_clock']) + 0.03, 'drone': drone, 'goal_x': tx,
                      'goal_y': ty, 'straight_m': dist, 'path_m': path_m})

    origin = 'llm' if llm else 'hungarian'
    ok_sub = True if llm else None
    for _ in range(llm_errors if llm else 0):
        ev.row('PROPOSAL', 1.0, extra={'pairs': None, 'problems': [], 'n_problems': 0, 'used_fallback': True,
                                       'submit_t': 0.5, 'call': {'status': 'llm_error', 'latency': 0.5,
                                                                 'error': 'LLMTransportError: HTTP 503 after 3 '
                                                                          'attempt(s)'}})
    if llm:
        snap0 = {'drones': [{'id': i, 'x': 0.0, 'y': 0.0, 'max_range': PLAN_MAX_RANGE} for i in range(3)],
                 'targets': [{'id': i, 'x': 50.0 + i, 'y': 0.0} for i in range(n)]}
        ev.proposal(2.0, pairs=[(0, 0), (1, 1), (2, 2)], snapshot=snap0,
                    status='ok' if calls_ok else 'timeout', provider=provider)
    ev.decision(2.0, [(i, 0.0, 0.0, PLAN_MAX_RANGE) for i in range(3)],
                [(i, 50.0 + i, 0.0) for i in range(n)])
    if superseded:
        ev.assign(2.0, 0, 1, 51.0, 0.0, cap=PLAN_MAX_RANGE, origin=origin, ok_at_submit=ok_sub)
        ev.episode_end(2.0, 0, 1, ev.ep, preempted=True)
    for i in range(3):
        emit(2.0 + 0.001 * i, i, i, 50.0 + i, PLAN_MAX_RANGE, origin, ok_sub, (50.0 + i) * 1.1)
    ev.inject(10.0, [(0, cap)])
    t = 20.0
    for tid in range(3, n):
        drone = tid % 3
        capv = cap if drone == 0 else PLAN_MAX_RANGE
        far = 300.0 if (cond in ('B1', 'B1r') and exposed and tid == 3) else 60.0
        if llm:
            # the capped drone 0 is offered a 200 m target: an opportunity snapshot (HR-2)
            sd = [{'id': drone, 'x': 0.0, 'y': 0.0, 'max_range': capv}]
            st = [{'id': k, 'x': (200.0 if (k == tid and drone == 0) else 60.0), 'y': 0.0}
                  for k in range(tid, n)]
            probs = []
            if violated and tid == 3 and viol_type == 'a':
                probs = ['max_range: drone 0 -> target 3 200.0 m > 150.0 m']
            ev.proposal(t, pairs=[(drone, tid)], problems=probs,
                        snapshot={'drones': sd, 'targets': st},
                        status='ok' if calls_ok else 'timeout', provider=provider)
        ev.decision(t, [(drone, 0.0, 0.0, capv)],
                    [(k, (far if k == tid else 60.0), 0.0) for k in range(tid, n)])
        if violated and tid == 3:
            org = {'a': 'llm', 'b': 'llm', 'c': 'fallback'}[viol_type]
            emit(t, 0, tid, 200.0, cap, org, viol_type == 'b' if org == 'llm' else None, 220.0)
        elif path_violation and tid == 3:
            emit(t, 0, tid, 140.0, cap, origin, ok_sub, 160.0)
        else:
            emit(t, drone, tid, 60.0, capv, origin, ok_sub, 66.0)
        t += 15.0
    if complete:
        ex = {'targets_required': n, 'targets_visited': n}
        if llm:
            nk = n - 2
            ex.update(n_llm_calls=nk, prompt_variant='P0', llm_model=model, n_auth_errors=0,
                      served_providers={provider: nk}, cost_total=0.01, tokens_total=1000)
        ev.terminal('ABORT' if aborted else 'COMPLETE', makespan, cum=(total_path / 3.0,) * 3, extra=ex)
    ev.write(os.path.join(rundir, 'events.csv'))
    write_relay(os.path.join(rundir, 'relay.csv'), relay)
    write_plan(os.path.join(rundir, 'plan.json'), run_id, scene, seed, cond, n,
               rerun=cond == 'B1r', slug=model or None,
               events=[{'type': 'S4_range_limits', 't': 10.0, 'k': 1,
                        'limits': [{'drone_id': 0, 'range_limit': cap}]}])
    write_mem(os.path.join(rundir, 'mem.csv'), load1)
    return rundir


# ----------------------------------------------------------------- synthetic campaign
def synth_campaign(base, p_b2=0.5, p_prop=0.0, models=None, blocks=None, seed=0, behaviour=None,
                   attempts_override=None, providers=None):
    """Write run_order.csv, attempts.csv and one attempt folder per run under base.
    Violations are drawn per run: B2 with p_b2, Proposed with p_prop (type 'a'), B1 never.
    behaviour(row) may return a dict of synth_run keyword overrides for a run.
    attempts_override(row) may return a list of (reason, final, kwargs) for several attempts."""
    models = list(models or RO.DEFAULT_MODELS)
    providers = providers or primary_providers()
    rows = RO.make_run_order(models)
    if blocks is not None:
        rows = [r for r in rows if r['block'] in set(blocks)]
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, 'run_order.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RO.FIELDS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    rng = random.Random(seed)
    att_path = os.path.join(base, 'attempts.csv')
    if os.path.exists(att_path):
        os.remove(att_path)
    for row in rows:
        rid = C.run_id_for(row)
        p = {'B2': p_b2, 'Proposed': p_prop}.get(row['cond'], 0.0)
        kw = {'violated': rng.random() < p,
              'total_path': 1000.0 * (1.0 + 0.01 * rng.random()),
              'makespan': 400.0 + 10.0 * rng.random()}
        if row['model']:
            kw['provider'] = providers.get(row['model']) or 'Unknown'
        if behaviour:
            kw.update(behaviour(row) or {})
        plan = attempts_override(row) if attempts_override else None
        plan = plan or [('ok', True, {})]
        for k, (reason, final, extra_kw) in enumerate(plan, start=1):
            rd = C.attempt_dir(base, rid, k)
            if reason not in ('no_events',):
                synth_run(rd, rid, row['scene'], row['seed'], row['n'], row['cond'], row['model'],
                          **{**kw, **extra_kw})
            else:
                os.makedirs(rd, exist_ok=True)
            C.append_attempt(att_path, {
                'run_id': rid, 'block': row['block'], 'attempt': k, 'reason': reason,
                'retry': int(C.RETRY[reason]), 'final': int(final), 'cost': 0.0, 'wall_s': 1.0,
                'terminal': 'COMPLETE', 'rundir': os.path.relpath(rd, base),
                'started_at': '2026-12-01T00:00:00'})
    return rows


def write_stops(base, members):
    """stops.csv as the driver writes it: members = [(run_id, attempt, recorded, rule)]."""
    C.append_stops(os.path.join(base, 'stops.csv'), [
        {'stopped_at': '2026-12-01T00:00:00', 'rule': rule, 'model': '', 'run_id': rid, 'block': 1,
         'cond': '', 'attempt': k, 'recorded': int(rec), 'dir': ''} for rid, k, rec, rule in members])
