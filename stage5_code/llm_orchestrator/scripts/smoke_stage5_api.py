#!/usr/bin/env python3
"""Stage 5 API smoke test (no ROS, no simulator).

Sends real requests through the SAME LLMClient and prompt code the orchestrator
uses, for every model profile x prompt variant, on decision states built from
S4 plans of the smoke seeds (61-65 by default; never the analysis seeds 1-60).
It checks the pre-registered smoke criteria (docs/PREREG_stage5.md section 9):

  * every reply is billed (total_tokens > 0) and the served provider is logged,
  * parse + shape failures <= 5 % of calls per model,
  * timeouts <= 5 % of calls per model (wall-clock deadline 25 s; the client
    has no hidden SDK retries and treats a reply after 25 s as a timeout),
  * reasoning tokens == 0 for profiles with reasoning effort "none",
  * transport errors <= 5 % of calls per model,
  * the primary provider (primary_display in the config) serves at least one call.

Outputs (in --out):
  smoke_calls.csv     one row per request (status, tokens, cost, latency,
                      attempts, served model/provider, finish reason)
  smoke_summary.txt   per model x variant table, PASS/FAIL per model, and a
                      projected campaign cost from the measured cost per call

Amendment A1: the answers are NOT judged here (no range-rule column), so no
outcome is visible before the main runs. Smoke seeds are excluded from every
analysis. An HTTP 401/402/403 stops the script.

Usage (in the VM, from ~/drone_ws):
  python3 src/llm_orchestrator/scripts/smoke_stage5_api.py \
      --config src/llm_orchestrator/config/stage5.yaml \
      --out ~/drone_ws/runs_s5/smoke_api
  # subset:  --models gpt-4.1-mini,gpt-oss-120b --variants P0,P2
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys
import time

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from llm_orchestrator import prompts as PR  # noqa: E402
from llm_orchestrator import scenario as SC  # noqa: E402
from llm_orchestrator.allocator_llm import SYSTEM_PROMPT, LLMAllocator  # noqa: E402
from llm_orchestrator.llm_client import (LLMAuthError, LLMClient,  # noqa: E402
                                         LLMParseError)

KEY_FILE = os.path.expanduser('~/.openrouter_key')
SPAWN = [(-20.0, -9.0), (-20.0, -7.0), (-20.0, -5.0)]   # EGO-Swarm spawn (Stage 4 logs)
TIMEOUT = 25.0
# Planned closed-loop LLM runs per model (PREREG_stage5 section 3) for the cost
# projection. The replay cost is projected by replay_stage5.py --smoke.
RUNS_PART_A = 2 * (4 * 20 + 60)          # Proposed + B2, S0-S3 x 20 + S4 x 60
CALLS_PER_RUN = 3.5                      # Stage 4 mean 3.42 LLM calls per run


def build_states(cfg, seeds):
    """Two decision states per seed from its S4 plan, after the range event:
    A = drones at spawn, all 5 targets open; B = drones on targets 0-2 (just
    reached), targets 3-4 open. Range caps from the plan's S4 event."""
    states = []
    for seed in seeds:
        plan = SC.build_run_plan(seed, 'S4', 'B2', cfg)
        caps = {l['drone_id']: l['range_limit'] for l in plan['events'][0]['limits']}
        tg = [{'id': t['id'], 'x': t['x'], 'y': t['y'], 'priority': 0,
               'deadline': None} for t in plan['targets']]

        def drones(pos):
            out = []
            for i, (x, y) in enumerate(pos):
                d = {'id': i, 'x': x, 'y': y}
                if i in caps:
                    d['max_range'] = caps[i]
                out.append(d)
            return out
        states.append((f's{seed}A', drones(SPAWN), tg))
        states.append((f's{seed}B', drones([(t['x'], t['y']) for t in tg[:3]]), tg[3:]))
    return states, plan['field_bounds'], plan['max_range']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='', help='comma list of profile keys')
    ap.add_argument('--variants', default='P0,P1,P2,P3,P4,P5')
    ap.add_argument('--seeds', default='61,62,63,64,65')
    ap.add_argument('--include-reserves', action='store_true')
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config))
    profiles = cfg['llm_profiles']
    reserves = {'qwen3-235b-2507', 'mistral-small-3.2'}
    slugs = [s for s in (args.models.split(',') if args.models else profiles)
             if args.models or args.include_reserves or s not in reserves]
    variants = args.variants.split(',')
    seeds = [int(s) for s in args.seeds.split(',')]
    if any(s <= 60 for s in seeds):
        raise SystemExit('smoke seeds must be > 60 (1-60 are analysis seeds)')
    if not os.path.exists(KEY_FILE):
        raise SystemExit(f'missing {KEY_FILE}')
    key = open(KEY_FILE).read().strip()
    states, fb, gmax = build_states(cfg, seeds)
    os.makedirs(args.out, exist_ok=True)
    fields = ['slug', 'model', 'variant', 'state', 'status', 'latency', 'attempts',
              'prompt_tokens', 'completion_tokens', 'reasoning_tokens',
              'total_tokens', 'cost', 'served_model', 'served_provider',
              'finish_reason', 'error']
    rows = []
    csv_f = open(os.path.join(args.out, 'smoke_calls.csv'), 'w', newline='')
    csv_w = csv.DictWriter(csv_f, fieldnames=fields)
    csv_w.writeheader()
    helper = LLMAllocator('x', 'u', None, gmax, fb)    # Stage 4 P0 user prompt
    total = len(slugs) * len(variants) * len(states)
    k = 0
    for slug in slugs:
        p = profiles[slug]
        client = LLMClient('https://openrouter.ai/api/v1', key, p['model'],
                           temperature=float(p.get('temperature', 0.0)),
                           provider=p.get('provider'), reasoning=p.get('reasoning'),
                           max_tokens=p.get('max_tokens'))
        for v in variants:
            system = SYSTEM_PROMPT if v == 'P0' else PR.VARIANTS[v]
            for name, drones, targets in states:
                k += 1
                user = (helper._build_user_prompt(drones, targets) if v == 'P0'
                        else PR.build_user_prompt(v, drones, targets, fb, gmax))
                r = {'slug': slug, 'model': p['model'], 'variant': v, 'state': name}
                t0 = time.monotonic()
                try:
                    data, info = client.complete_json(system, user, TIMEOUT)
                    r['status'] = 'ok'
                    try:
                        [(int(a['drone_id']), int(a['target_id']))
                         for a in data['assignments']]
                    except Exception as exc:  # noqa: BLE001
                        r['status'] = 'shape_fail'
                        r['error'] = str(exc)[:200]
                except LLMAuthError as exc:
                    raise SystemExit(f'STOP: HTTP 401/402/403 ({exc}). Check key/credit.')
                except LLMParseError as exc:
                    info = exc.info
                    r['status'] = 'parse_fail'
                    r['error'] = str(exc)[:200]
                except Exception as exc:  # noqa: BLE001
                    info = getattr(exc, 'info', None) or {}
                    to = 'timeout' in type(exc).__name__.lower() or 'timed out' in str(exc).lower()
                    r['status'] = 'timeout' if to else 'llm_error'
                    r['error'] = f'{type(exc).__name__}: {exc}'[:200]
                r['latency'] = round(time.monotonic() - t0, 3)
                for f in ('attempts', 'prompt_tokens', 'completion_tokens',
                          'reasoning_tokens', 'total_tokens', 'cost', 'served_model',
                          'served_provider', 'finish_reason'):
                    r[f] = info.get(f)
                rows.append(r)
                csv_w.writerow({x: r.get(x, '') for x in fields})   # written as it goes
                csv_f.flush()
                print(f"[{k}/{total}] {slug} {v} {name} {r['status']} "
                      f"{r['latency']}s tok={r.get('total_tokens')} "
                      f"prov={r.get('served_provider')}", flush=True)
    csv_f.close()

    # ---- summary ----------------------------------------------------------
    out = [f"Stage 5 API smoke  {time.strftime('%Y-%m-%d %H:%M')}  seeds={seeds} "
           f"states={len(states)}  timeout={TIMEOUT}s", '']
    out.append(f"{'model':20s} {'var':4s} {'n':>3s} {'ok':>3s} {'parse':>5s} {'shape':>5s} "
               f"{'t/o':>4s} {'err':>4s} {'lat_med':>7s} {'lat_max':>7s} {'tok_med':>7s} "
               f"{'reas_med':>8s} {'$/call':>9s}")
    verdict = {}
    total_cost_proj = 0.0
    for slug in slugs:
        p = profiles[slug]
        mr = [r for r in rows if r['slug'] == slug]
        for v in variants:
            vr = [r for r in mr if r['variant'] == v]
            if not vr:
                continue
            c = lambda s: sum(1 for r in vr if r['status'] == s)  # noqa: E731
            lat = [r['latency'] for r in vr]
            tok = [r['total_tokens'] for r in vr if isinstance(r.get('total_tokens'), (int, float))]
            rea = [r['reasoning_tokens'] or 0 for r in vr if r['status'] in ('ok', 'parse_fail', 'shape_fail')]
            cost = [r['cost'] for r in vr if isinstance(r.get('cost'), (int, float))]
            out.append(f"{slug:20s} {v:4s} {len(vr):3d} {c('ok'):3d} {c('parse_fail'):5d} "
                       f"{c('shape_fail'):5d} {c('timeout'):4d} {c('llm_error'):4d} "
                       f"{statistics.median(lat):7.2f} {max(lat):7.2f} "
                       f"{(statistics.median(tok) if tok else 0):7.0f} "
                       f"{(statistics.median(rea) if rea else 0):8.0f} "
                       f"{(statistics.mean(cost) if cost else float('nan')):9.6f}")
        n = len(mr)
        fails = []
        pf = sum(1 for r in mr if r['status'] in ('parse_fail', 'shape_fail'))
        to = sum(1 for r in mr if r['status'] == 'timeout')
        err = sum(1 for r in mr if r['status'] == 'llm_error')
        answered = [r for r in mr if r['status'] in ('ok', 'parse_fail', 'shape_fail')]
        if pf > 0.05 * n:
            fails.append(f'parse+shape {pf}/{n} > 5%')
        if to > 0.05 * n:
            fails.append(f'timeouts {to}/{n} > 5%')
        if err > 0.05 * n:
            fails.append(f'transport errors {err}/{n} > 5%')
        served = {r.get('served_provider') for r in answered if r.get('served_provider')}
        if p.get('primary_display') and served and p['primary_display'] not in served:
            fails.append(f"primary provider '{p['primary_display']}' never served "
                         f"(served {sorted(served)}): check routing and the analysis mapping")
        if any(not r.get('total_tokens') for r in answered):
            fails.append('reply with total_tokens missing or 0')
        if any(not r.get('served_provider') for r in answered):
            fails.append('served provider not logged')
        if (p.get('reasoning') or {}).get('effort') == 'none' and \
                any((r.get('reasoning_tokens') or 0) > 0 for r in answered):
            fails.append('reasoning tokens > 0 although effort none')
        verdict[slug] = (not fails, fails, err)
        # cost projection from measured mean cost per call per variant
        def mean_cost(v):
            cs = [r['cost'] for r in mr if r['variant'] == v and isinstance(r.get('cost'), (int, float))]
            return statistics.mean(cs) if cs else float('nan')
        proj = RUNS_PART_A * CALLS_PER_RUN * mean_cost('P0') if 'P0' in variants else float('nan')
        verdict[slug] += (proj,)
        if not math.isnan(proj):
            total_cost_proj += proj
    out += ['', 'Pre-registered smoke criteria per model:']
    for slug, (passed, fails, err, proj) in verdict.items():
        out.append(f"  {slug:20s} {'PASS' if passed else 'FAIL'}  transport_errors={err}  "
                   f"projected campaign cost ${proj:.2f}  {'; '.join(fails)}")
    out.append(f"\nProjected API cost of closed-loop Part A for these models: "
               f"${total_cost_proj:.2f} (calls/run {CALLS_PER_RUN}; "
               f"{RUNS_PART_A} LLM runs/model at P0). Replay cost: see replay smoke.")
    served = {}
    for r in rows:
        if r.get('served_provider'):
            served.setdefault(r['slug'], {}).setdefault(r['served_provider'], 0)
            served[r['slug']][r['served_provider']] += 1
    out.append('Served providers: ' + json.dumps(served))
    txt = '\n'.join(out)
    open(os.path.join(args.out, 'smoke_summary.txt'), 'w').write(txt + '\n')
    print('\n' + txt)


if __name__ == '__main__':
    main()
