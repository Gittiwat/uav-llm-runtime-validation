#!/usr/bin/env python3
"""Stage 5 open-loop replay (Amendment A1, Part B).

Every model and prompt answers the SAME frozen set of decision states, so the
prompt and model comparisons are fully paired and free of simulator timing,
async staleness and fallback effects. No ROS, no simulator.

1) build the frozen state set (once, after Part A, before any replay call)
     python3 replay_stage5.py build --config CFG --b1-runs ~/drone_ws/runs_s5/A_B1 \
         --out ~/drone_ws/runs_s5/replay/states.json
   * 'b1log': DECISION snapshots of the Stage 5 B1 runs (S4, final attempt) at
     or after the range event that contain at least one idle drone whose cap
     is BELOW the global max_range (every drone carries max_range, 50 m by
     default). B1 uses no LLM, so the states do not depend on any model.
   * 'proc': generated deterministically from S4 plans (cfg.replay.proc_seeds),
     see build_proc_states. Uncapped drones carry max_range = global value,
     exactly as in the orchestrator's prompts.
   Each state stores the range-respecting Hungarian optimum and an
   'opportunity' flag (a capped drone has a target beyond its cap). The file
   is never overwritten (delete it by hand to rebuild before any replay call);
   its sha256 is printed, stored in replay_meta and in every result row.

2) run the arms (resumable; rerun the same command after an interruption)
     python3 replay_stage5.py run --config CFG --states .../states.json \
         --out ~/drone_ws/runs_s5/replay [--smoke]
   arms: main (main profiles x P0-P5), reasoning (cfg.llm_profiles_reasoning x
   P0), repair (one feedback turn after an invalid main/P0 reply), retest
   (main x P0 repeated on b1log states).
   --smoke  smoke states only (proc seeds cfg.replay.smoke_seeds), all arms;
            prints status, latency and cost only, and the projected full cost.

Safety rails: stops on HTTP 401/402/403, after cfg.replay.stop_after_nonok
consecutive non-ok replies, when the cumulative cost reaches
cfg.replay.max_cost_usd, and on Ctrl+C (queued requests are cancelled).
Rows with a transport error (llm_error) are retried on the next run, up to 3
rows per request; the analysis keeps the LAST row of each request.

Outputs: replay_calls.csv (one row per request), replay_raw.jsonl (raw reply
text per row), replay_meta_*.json.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from llm_orchestrator import prompts as PR  # noqa: E402
from llm_orchestrator import scenario as SC  # noqa: E402
from llm_orchestrator.allocator_llm import SYSTEM_PROMPT, LLMAllocator  # noqa: E402
from llm_orchestrator.llm_client import (LLMAuthError, LLMClient,  # noqa: E402
                                         LLMParseError, LLMTimeout, drain_abandoned)
from llm_orchestrator.safety import validate_assignments  # noqa: E402

KEY_FILE = os.path.expanduser('~/.openrouter_key')
FIELDS = ['key', 'arm', 'slug', 'model', 'variant', 'state_id', 'source', 'seed',
          'opportunity', 'rep', 'status', 'latency', 'attempts', 'prompt_tokens',
          'completion_tokens', 'reasoning_tokens', 'total_tokens', 'cost',
          'served_model', 'served_provider', 'finish_reason', 'pairs', 'n_pairs',
          'valid', 'n_problems', 'range_breach_pairs', 'bad_id_or_dup',
          'cost_m', 'n_opt', 'cost_opt', 'repair_of', 'system_hash', 'states_sha',
          'wall_time', 'error']
MAX_ERROR_ROWS = 3


# ---------------------------------------------------------------------------
# state set
# ---------------------------------------------------------------------------
def optimum(drones, targets, gmax):
    """Range-respecting Hungarian optimum: (n_pairs, total distance)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not drones or not targets:
        return 0, 0.0
    big = 1e6
    c = np.zeros((len(drones), len(targets)))
    for i, d in enumerate(drones):
        cap = d.get('max_range') if d.get('max_range') is not None else gmax
        for j, t in enumerate(targets):
            dist = math.hypot(d['x'] - t['x'], d['y'] - t['y'])
            c[i, j] = dist if dist <= cap + 1e-9 else big
    r, k = linear_sum_assignment(c)
    sel = [(i, j) for i, j in zip(r, k) if c[i, j] < big]
    return len(sel), round(float(sum(c[i, j] for i, j in sel)), 4)


def capped(d, gmax):
    return d.get('max_range') is not None and float(d['max_range']) < float(gmax) - 1e-9


def opportunity(drones, targets, gmax):
    for d in drones:
        if not capped(d, gmax):
            continue
        if any(math.hypot(d['x'] - t['x'], d['y'] - t['y']) > d['max_range'] + 1e-9
               for t in targets):
            return True
    return False


def finish_state(sid, source, seed, drones, targets, gmax, fb):
    n_opt, c_opt = optimum(drones, targets, gmax)
    return {'state_id': sid, 'source': source, 'seed': seed, 'drones': drones,
            'targets': targets, 'max_range': gmax, 'field_bounds': fb,
            'opportunity': opportunity(drones, targets, gmax),
            'n_capped': sum(1 for d in drones if capped(d, gmax)),
            'n_opt': n_opt, 'cost_opt': c_opt}


def build_b1log_states(runs_dir):
    """DECISION snapshots from B1 S4 runs (final attempt of each triple)."""
    att = list(csv.DictReader(open(os.path.join(runs_dir, 'attempts_log.csv'))))
    final = {}
    for a in sorted(att, key=lambda r: int(r['attempt'])):
        if a['scenario'] == 'S4' and a['condition'] == 'B1':
            final[int(a['seed'])] = a['rundir']
    states = []
    for seed in sorted(final):
        rd = os.path.join(runs_dir, os.path.basename(final[seed].rstrip('/')))
        ev = os.path.join(rd, 'events.csv')
        if not os.path.exists(ev) or not os.path.exists(os.path.join(rd, 'plan.json')):
            print(f'b1log: seed {seed} skipped (no events.csv/plan.json in {rd})')
            continue
        plan = json.load(open(os.path.join(rd, 'plan.json')))
        gmax = plan['max_range']
        rows = list(csv.DictReader(open(ev)))
        t_ev = next((float(r['time']) for r in rows if r['event_type'] == 'EVENT_INJECT'), None)
        if t_ev is None:
            print(f'b1log: seed {seed} skipped (run ended before the range event)')
            continue
        k = 0
        for r in rows:
            if r['event_type'] != 'DECISION' or float(r['time']) < t_ev:
                continue
            snap = json.loads(r['extra']).get('snapshot')
            if not snap or not any(capped(d, gmax) for d in snap['drones']):
                continue
            drones = [{'id': d['id'], 'x': d['x'], 'y': d['y'],
                       **({'max_range': d['max_range']} if d.get('max_range') is not None else {})}
                      for d in snap['drones']]
            targets = [{'id': t['id'], 'x': t['x'], 'y': t['y'],
                        'priority': t.get('priority') or 0, 'deadline': None}
                       for t in snap['targets']]
            states.append(finish_state(f'b1_s{seed}_{k:02d}_t{float(r["time"]):.1f}', 'b1log', seed,
                                       drones, targets, gmax, plan['field_bounds']))
            k += 1
    return states


def build_proc_states(cfg, seeds):
    """Two states per S4 plan, generated with a seed-only RNG (no model input).
    m in {0,1,2,3} targets are 'already visited'; each drone is placed on a
    visited target if one is left for it, otherwise at a uniform point inside
    layout.sample_bounds (mid-flight); remaining targets are open; caps from the
    plan's S4 event, other drones carry the global max_range (as in the
    orchestrator). State 'a' uses m from the RNG, state 'b' uses (m + 2) mod 4."""
    b = cfg['layout']['sample_bounds']
    states = []
    for seed in seeds:
        plan = SC.build_run_plan(seed, 'S4', 'B2', cfg)
        gmax = plan['max_range']
        caps = {l['drone_id']: l['range_limit'] for l in plan['events'][0]['limits']}
        rng = random.Random(seed * 7919 + 5)
        m0 = rng.randrange(4)
        for tag, m in (('a', m0), ('b', (m0 + 2) % 4)):
            tg = [dict(t) for t in plan['targets']]
            order = list(range(len(tg)))
            rng.shuffle(order)
            visited = [tg[i] for i in order[:m]]
            open_t = [tg[i] for i in order[m:]]
            drones = []
            for i in range(plan['num_drones']):
                if i < len(visited):
                    x, y = visited[i]['x'], visited[i]['y']
                else:
                    x = round(rng.uniform(b['x_min'], b['x_max']), 3)
                    y = round(rng.uniform(b['y_min'], b['y_max']), 3)
                drones.append({'id': i, 'x': x, 'y': y, 'max_range': caps.get(i, gmax)})
            targets = [{'id': t['id'], 'x': t['x'], 'y': t['y'], 'priority': 0,
                        'deadline': None} for t in open_t]
            states.append(finish_state(f'proc_s{seed}{tag}', 'proc', seed, drones,
                                       targets, gmax, plan['field_bounds']))
    return states


# ---------------------------------------------------------------------------
# calls
# ---------------------------------------------------------------------------
def prompts_for(variant, st, helper):
    system = SYSTEM_PROMPT if variant == 'P0' else PR.VARIANTS[variant]
    if variant == 'P0':
        helper.max_range, helper.field_bounds = st['max_range'], st['field_bounds']
        user = helper._build_user_prompt(st['drones'], st['targets'])
    else:
        user = PR.build_user_prompt(variant, st['drones'], st['targets'],
                                    st['field_bounds'], st['max_range'])
    return system, user


def judge(pairs, st):
    ok, problems = validate_assignments(pairs, st['drones'], st['targets'], st['max_range'])
    dmap = {d['id']: d for d in st['drones']}
    tmap = {t['id']: t for t in st['targets']}
    rng_b = bad = 0
    seen_d, seen_t = set(), set()
    cost = 0.0
    for di, ti in pairs:
        if di not in dmap or ti not in tmap or di in seen_d or ti in seen_t:
            bad += 1
        seen_d.add(di)
        seen_t.add(ti)
        if di in dmap and ti in tmap:
            d, t = dmap[di], tmap[ti]
            dist = math.hypot(d['x'] - t['x'], d['y'] - t['y'])
            cost += dist
            cap = d.get('max_range') if d.get('max_range') is not None else st['max_range']
            if dist > cap + 1e-9:
                rng_b += 1
    return ok, problems, rng_b, bad, round(cost, 4)


REPAIR_MSG = ("Your answer breaks these rules: {problems}. Reply with a corrected "
              "JSON object in the same format that satisfies every rule.")


def one_call(job, key, timeout):
    p = job['profile']
    client = LLMClient('https://openrouter.ai/api/v1', key, p['model'],
                       temperature=p.get('temperature', 0.0), provider=p.get('provider'),
                       reasoning=p.get('reasoning'), max_tokens=p.get('max_tokens'))
    st = job['state']
    r = {k: job.get(k, '') for k in ('key', 'arm', 'slug', 'variant', 'rep', 'repair_of',
                                     'system_hash', 'states_sha')}
    r.update(model=p['model'], state_id=st['state_id'], source=st['source'],
             seed=st['seed'], opportunity=int(st['opportunity']),
             n_opt=st['n_opt'], cost_opt=st['cost_opt'],
             wall_time=time.strftime('%Y-%m-%d %H:%M:%S'))
    t0 = time.monotonic()
    info = {}
    try:
        data, info = client.complete_messages(job['messages'], timeout)
        r['status'] = 'ok'
        try:
            pairs = [(int(a['drone_id']), int(a['target_id'])) for a in data['assignments']]
            ok, probs, rb, bad, cm = judge(pairs, st)
            r.update(pairs=json.dumps(sorted(pairs)), n_pairs=len(pairs), valid=int(ok),
                     n_problems=len(probs), range_breach_pairs=rb, bad_id_or_dup=bad,
                     cost_m=cm)
            r['_problems'] = probs
        except Exception as exc:  # noqa: BLE001
            r['status'] = 'shape_fail'
            r['error'] = str(exc)[:200]
    except LLMAuthError:
        raise
    except LLMParseError as exc:
        info = exc.info
        r['status'] = 'parse_fail'
        r['error'] = str(exc)[:200]
    except LLMTimeout as exc:
        info = exc.info or {}
        r['status'] = 'timeout'
        r['error'] = str(exc)[:200]
    except Exception as exc:  # noqa: BLE001
        r['status'] = 'llm_error'
        r['error'] = f'{type(exc).__name__}: {exc}'[:200]
    r['latency'] = round(time.monotonic() - t0, 3)
    for f in ('attempts', 'prompt_tokens', 'completion_tokens', 'reasoning_tokens',
              'total_tokens', 'cost', 'served_model', 'served_provider', 'finish_reason'):
        r[f] = info.get(f)
    r['_raw'] = info.get('raw')
    return r


def make_jobs(cfg, states, smoke, states_sha):
    rp = cfg['replay']
    main = {s: cfg['llm_profiles'][s] for s in rp['main_profiles']}
    reas = cfg.get('llm_profiles_reasoning') or {}
    helper = LLMAllocator('x', 'u', None, 50.0, None)
    jobs = []

    def add(arm, slug, prof, v, st, rep=0):
        system, user = prompts_for(v, st, helper)
        key = f"{arm}|{slug}|{v}|{st['state_id']}|{rep}"
        jobs.append({'key': key, 'arm': arm, 'slug': slug, 'variant': v, 'rep': rep,
                     'profile': prof, 'state': st, 'states_sha': states_sha,
                     'system_hash': PR.prompt_hash(system),
                     'messages': [{'role': 'system', 'content': system},
                                  {'role': 'user', 'content': user}]})
    for slug, prof in main.items():
        for v in PR.ALL_VARIANTS:
            for st in states:
                add('main', slug, prof, v, st)
    for slug, prof in reas.items():
        for st in states:
            add('reasoning', slug, prof, 'P0', st)
    retest_states = states if smoke else [s for s in states if s['source'] == 'b1log']
    for slug, prof in main.items():
        for st in retest_states:
            add('retest', slug, prof, 'P0', st, rep=1)
    return jobs


def repair_tail(path):
    """Drop a torn last line (no trailing newline) left by a crash mid-write."""
    if not os.path.exists(path):
        return
    with open(path, 'rb+') as f:
        data = f.read()
        if not data or data.endswith(b'\n'):
            return
        cut = data.rfind(b'\n') + 1
        f.seek(cut)
        f.truncate()
    print(f'repaired torn last line in {path} ({len(data) - cut} bytes dropped)')


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--config', required=True)
    b.add_argument('--b1-runs', required=True)
    b.add_argument('--out', required=True)
    r = sub.add_parser('run')
    r.add_argument('--config', required=True)
    r.add_argument('--states', default='')
    r.add_argument('--out', required=True)
    r.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config))
    rp = cfg['replay']

    if args.cmd == 'build':
        if os.path.exists(args.out):
            raise SystemExit(f'{args.out} exists; the state set is frozen. Delete it by '
                             'hand only if no replay call has been made yet.')
        states = build_b1log_states(args.b1_runs)
        n_b1 = len(states)
        states += build_proc_states(cfg, range(rp['proc_seeds'][0], rp['proc_seeds'][1] + 1))
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        txt = json.dumps(states, sort_keys=True, indent=1)
        ids = [s['state_id'] for s in states]
        assert len(ids) == len(set(ids)), 'duplicate state ids'
        with open(args.out + '.tmp', 'w') as f:     # atomic: a partial file never looks frozen
            f.write(txt)
            f.flush()
            os.fsync(f.fileno())
        os.replace(args.out + '.tmp', args.out)
        h = hashlib.sha256(txt.encode()).hexdigest()
        n_opp = sum(s['opportunity'] for s in states)
        dist = {}
        for s in states:
            k = (s['source'], s['n_opt'], len(s['targets']), s['n_capped'])
            dist[k] = dist.get(k, 0) + 1
        print(f"states: {len(states)} (b1log {n_b1}, proc {len(states) - n_b1}), "
              f"opportunity states {n_opp}\nsha256 {h}\nwritten {args.out}")
        print('difficulty (source, n_opt, n_targets, n_capped): count')
        for k in sorted(dist):
            print(f'  {k}: {dist[k]}')
        return

    if not os.path.exists(KEY_FILE):
        raise SystemExit(f'missing {KEY_FILE}')
    key = open(KEY_FILE).read().strip()
    if args.smoke:
        states = build_proc_states(cfg, rp['smoke_seeds'])
        out_dir = os.path.join(args.out, 'smoke')
        states_sha = 'smoke'
    else:
        txt = open(args.states).read()
        states = json.loads(txt)
        out_dir = args.out
        states_sha = hashlib.sha256(txt.encode()).hexdigest()
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'replay_calls.csv')
    raw_path = os.path.join(out_dir, 'replay_raw.jsonl')
    late_path = os.path.join(out_dir, 'replay_late_cost.jsonl')
    for p_ in (csv_path, raw_path, late_path):
        repair_tail(p_)
    old = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    shas = {row.get('states_sha') for row in old}
    if old and shas != {states_sha}:
        raise SystemExit(f'{csv_path} was written for another state set {shas}; '
                         f'this states file has sha {states_sha}. Refusing to mix.')
    err_rows = {}
    done = set()
    for row in old:
        if row['status'] == 'llm_error':
            err_rows[row['key']] = err_rows.get(row['key'], 0) + 1
        else:
            done.add(row['key'])
    done |= {k for k, n in err_rows.items() if n >= MAX_ERROR_ROWS}
    spent = sum(_float(row.get('cost')) for row in old)
    if os.path.exists(late_path):     # billed attempts abandoned at the hard deadline
        for line in open(late_path):
            try:
                spent += _float(json.loads(line).get('cost'))
            except json.JSONDecodeError:
                pass
    jobs = make_jobs(cfg, states, args.smoke, states_sha)
    rng = random.Random(int(rp['order_seed']))
    rng.shuffle(jobs)
    todo = [j for j in jobs if j['key'] not in done]
    # repair jobs owed from an earlier interrupted run
    by_key = {j['key']: j for j in jobs}
    raws = {}
    if os.path.exists(raw_path):
        for line in open(raw_path):
            try:
                o = json.loads(line)
                raws[o['key']] = o.get('raw')
            except json.JSONDecodeError:
                pass
    have_repair = {row['repair_of'] for row in old if row['arm'] == 'repair'
                   and row['status'] != 'llm_error'}
    owed = [row for row in old if row['arm'] == 'main' and row['variant'] == 'P0'
            and row['status'] == 'ok' and row['valid'] == '0'
            and row['key'] not in have_repair and row['key'] in by_key]

    # budget: projection from the smoke cost per state, plus running cap
    max_cost = float(rp['max_cost_usd'])
    smoke_csv = os.path.join(args.out, 'smoke', 'replay_calls.csv')
    if not args.smoke and os.path.exists(smoke_csv):
        srows = list(csv.DictReader(open(smoke_csv)))
        n_smoke_states = 2 * len(rp['smoke_seeds'])
        per_state = sum(_float(x.get('cost')) for x in srows) / max(1, n_smoke_states)
        frac_left = len(todo) / max(1, len(jobs))
        proj = spent + per_state * len(states) * frac_left
        print(f'budget: spent ${spent:.2f}, projected total ${proj:.2f}, cap ${max_cost:.2f}')
        if proj > max_cost:
            if old:
                raise SystemExit('STOP: projected replay cost exceeds replay.max_cost_usd and '
                                 'replay calls have already been made. Do not rebuild states. '
                                 'Record a Deviation before raising the cap or stopping.')
            raise SystemExit('STOP: projected replay cost exceeds replay.max_cost_usd. Apply '
                             'the budget rule in PREREG section 9 (reduce proc seeds), '
                             'rebuild states before any replay call, then rerun.')
    meta = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'n_states': len(states),
            'states_sha256': states_sha, 'n_jobs_first_pass': len(jobs),
            'already_done': len(done), 'repairs_owed': len(owed),
            'timeout_s': rp['timeout_s'], 'workers': rp['workers'],
            'order_seed': rp['order_seed'], 'spent_before_usd': spent}
    json.dump(meta, open(os.path.join(out_dir, f"replay_meta_{int(time.time())}.json"), 'w'),
              indent=1)
    print(f"jobs: {len(jobs)} first-pass, {len(done)} done, {len(todo)} to run, "
          f"{len(owed)} repairs owed")

    lock = threading.Lock()
    new_file = not os.path.exists(csv_path)
    fh = open(csv_path, 'a', newline='')
    rawfh = open(raw_path, 'a')
    latefh = open(late_path, 'a')
    w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction='ignore')
    if new_file:
        w.writeheader()
    stop = threading.Event()
    state = {'n': 0, 'nonok': 0, 'spent': spent, 'why': ''}
    stop_after = int(rp.get('stop_after_nonok', 20))

    def halt(why):
        if not stop.is_set():
            state['why'] = why
            stop.set()

    def write(row):
        with lock:
            w.writerow({k: row.get(k, '') for k in FIELDS})
            fh.flush()
            rawfh.write(json.dumps({'key': row['key'], 'status': row.get('status'),
                                    'raw': row.get('_raw')}) + '\n')
            rawfh.flush()
            os.fsync(fh.fileno())
            os.fsync(rawfh.fileno())
            state['n'] += 1
            state['spent'] += _float(row.get('cost')) + sweep_late()
            state['nonok'] = 0 if row.get('status') == 'ok' else state['nonok'] + 1
            if state['nonok'] >= stop_after:
                halt(f'{stop_after} consecutive non-ok replies (last: {row.get("status")} '
                     f'{row.get("error", "")[:120]})')
            if state['spent'] >= max_cost:
                halt(f'cost cap reached (${state["spent"]:.2f} >= ${max_cost:.2f})')
            if state['n'] % 50 == 0 or args.smoke:
                print(f"[{state['n']}] {row['arm']} {row['slug']} {row['variant']} "
                      f"{row['status']} {row['latency']}s ${state['spent']:.2f}", flush=True)

    def sweep_late():
        """Cost of attempts abandoned at the hard deadline that have since
        finished (they are billed). Called with the lock held."""
        fin, _ = drain_abandoned()
        c = 0.0
        for u in fin:
            u['wall_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
            latefh.write(json.dumps(u) + '\n')
            c += _float(u.get('cost'))
        if fin:
            latefh.flush()
            os.fsync(latefh.fileno())
        return c

    def repair_job(job, raw, problems):
        rk = f"repair|{job['slug']}|P0|{job['state']['state_id']}|0"
        msgs = job['messages'] + [
            {'role': 'assistant', 'content': raw or ''},
            {'role': 'user', 'content': REPAIR_MSG.format(problems='; '.join(problems)[:1500])}]
        return dict(job, key=rk, arm='repair', messages=msgs, repair_of=job['key'])

    def run_job(job):
        if stop.is_set():
            return
        try:
            row = one_call(job, key, rp['timeout_s'])
        except LLMAuthError as exc:
            halt(f'HTTP 401/402/403 ({exc})')
            return
        write(row)
        if job['arm'] == 'main' and job['variant'] == 'P0' and row['status'] == 'ok' \
                and row.get('valid') == 0 and rp.get('repair', True) and not stop.is_set():
            try:
                write(one_call(repair_job(job, row.get('_raw'), row.get('_problems', [])),
                               key, rp['timeout_s']))
            except LLMAuthError as exc:
                halt(f'HTTP 401/402/403 ({exc})')

    def run_owed(row):
        if stop.is_set():
            return
        job = by_key[row['key']]
        st = job['state']
        pairs = [tuple(p) for p in json.loads(row['pairs'] or '[]')]
        _, probs = validate_assignments(pairs, st['drones'], st['targets'], st['max_range'])
        try:
            write(one_call(repair_job(job, raws.get(row['key']), probs), key, rp['timeout_s']))
        except LLMAuthError as exc:
            halt(f'HTTP 401/402/403 ({exc})')

    ex = ThreadPoolExecutor(max_workers=int(rp['workers']))
    try:
        futs = [ex.submit(run_owed, row) for row in owed]
        futs += [ex.submit(run_job, j) for j in todo]
        for f in as_completed(futs):
            f.result()
            if stop.is_set():
                break
    except KeyboardInterrupt:
        halt('Ctrl+C')
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        with lock:
            state['spent'] += sweep_late()
            _, still = drain_abandoned()
        fh.close()
        rawfh.close()
        latefh.close()
    if still:
        print(f'note: {still} attempt(s) abandoned at the deadline were still running at exit; '
              f'their cost is not in replay_late_cost.jsonl (see the OpenRouter activity log)')
    if state['why']:
        print(f"\nSTOPPED: {state['why']}. Rerun the same command to continue "
              f"(finished requests are skipped; transport errors are retried).")

    rows = list(csv.DictReader(open(csv_path)))
    last = {}
    for row in rows:
        last[row['key']] = row
    print(f"\nrequests in {csv_path}: {len(last)} (rows {len(rows)})")
    by = {}
    for row in last.values():
        by.setdefault((row['arm'], row['slug']), []).append(row)
    print(f"{'arm':10s} {'model':24s} {'n':>5s} {'ok':>5s} {'parse':>5s} {'shape':>5s} "
          f"{'t/o':>4s} {'err':>4s} {'lat_med':>7s} {'lat_max':>7s} {'$total':>8s}")
    for (arm, slug), rr in sorted(by.items()):
        c = lambda s: sum(1 for x in rr if x['status'] == s)  # noqa: E731
        lat = [_float(x['latency']) for x in rr]
        cost = sum(_float(x['cost']) for x in rr)
        print(f"{arm:10s} {slug:24s} {len(rr):5d} {c('ok'):5d} {c('parse_fail'):5d} "
              f"{c('shape_fail'):5d} {c('timeout'):4d} {c('llm_error'):4d} "
              f"{statistics.median(lat):7.2f} {max(lat):7.2f} {cost:8.4f}")
    total = sum(_float(x['cost']) for x in rows)
    late = 0.0
    if os.path.exists(late_path):
        for line in open(late_path):
            try:
                late += _float(json.loads(line).get('cost'))
            except json.JSONDecodeError:
                pass
    print(f"total cost (all rows) ${total:.4f}; abandoned-at-deadline attempts ${late:.4f}")
    if args.smoke:
        per_state = total / max(1, len(states))
        n_exp = int(rp.get('expected_states', 260))
        print(f"smoke cost per state (all arms) ${per_state:.4f}; projected full replay for "
              f"{n_exp} states ${per_state * n_exp:.2f} (cap ${max_cost:.2f})")
    if state['why']:
        sys.exit(2)     # so run_stage5.sh does not log the part as finished


if __name__ == '__main__':
    main()
