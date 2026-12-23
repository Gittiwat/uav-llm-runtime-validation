#!/usr/bin/env python3
"""Out-of-campaign test request (design v5 section 3.8): checks that each model replies before the
campaign is resumed after a stop by the no-reply streak (exit 9), the per-model streak (exit 10)
or the outage pause cap (exit 8). Not campaign data: no run folder, no attempts.csv row.

Run on the VM (no ROS needed; the installed llm_orchestrator package must be importable):
  source ~/drone_ws/install/setup.bash
  python3 test_request.py --models gpt-4.1-mini deepseek-chat --out ~/drone_ws/stage6_runs \
      --freeze freeze.json                        # before resuming the campaign
  python3 test_request.py --models <all 7 models> --out ~/drone_ws/stage6_precheck   # before approval
--out is the campaign folder (the driver's --out; <out>/smoke for a smoke session), or the separate
pre-approval folder ~/drone_ws/stage6_precheck (design 10): the result lines go to its campaign.log
and the cost to its campaign_state.json.

Per model: prompt P0 built by the orchestrator's own code (llm_orchestrator.allocator_llm
LLMAllocator: SYSTEM_PROMPT and its user prompt), on the start state of factory_hitech seed 901 at
15 targets (the smoke plan of run_stage6.py --smoke: the 3 drones idle at the scene starts with
the plan max_range 666.7, all 15 targets open), with the campaign's model settings (stage5.yaml
llm_profiles via run_stage6.load_llm_profile, OpenRouter, wall-clock timeout 25 s). At most 2
requests are sent: the model passes when both get a reply (ok, parse_fail or shape_fail) within
25 s; it fails at the first request without one. The allocator is the one the orchestrator uses,
so the request, its status and its billed cost are the same as in a run.
campaign.log gets one line per request (status, latency, served provider, cost, and for an
llm_error only its kind and HTTP codes) and one PASS/FAIL line per model; the proposed pairs are
not written. The cost is added to campaign_state.json under test_request/<time>/<model>/<i>
(counted in the campaign's cost cap: --freeze <freeze.json> reads its extra cost_cap_usd, 35-48;
without --freeze the default $35, which can only stop earlier) and the cap is checked before every request and at the
end. Requests abandoned at the deadline are still billed: their cost is added when they finish
(waited for up to 60 s at the end). The API key is read from ~/.openrouter_key and given only to
the client; it is never printed or written.
Exit codes: 0 every model passed (with one --models entry: that model passed), 1 at least one
model failed (see the PASS/FAIL lines), 2 usage/config error, 3 cost cap reached (the cap in use),
6 the freeze's cost_cap_usd is not a number from 35 to 48, 5 HTTP
401/402/403 (key or credit).
"""
import argparse
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import exp_plan  # noqa: E402
import run_stage6 as D  # noqa: E402

N_REQUESTS = 2
REPLY = ('ok', 'parse_fail', 'shape_fail')
DRAIN_WAIT_S = 60.0
EXIT_FAIL, EXIT_USAGE, EXIT_COST, EXIT_AUTH, EXIT_FREEZE = 1, D.EXIT_USAGE, D.EXIT_COST, D.EXIT_AUTH, D.EXIT_FREEZE


def request_plan(scene: dict, cfg: dict, slug: str) -> dict:
    """The smoke plan of seed 901 (factory_hitech, 15 targets, Proposed) for this model."""
    return exp_plan.build_plan(scene, C.SMOKE_SCENE, C.SMOKE_N, C.SMOKE_SEEDS[0], C.SMOKE_COND,
                               llm=D.load_llm_profile(cfg, slug))


def start_state(plan: dict, scene: dict):
    """(idle drones, open targets) as orchestrator_node._snapshot gives them at the start: every
    drone idle at its start with the plan max_range (DroneState default), every target open."""
    idle = [{'id': i, 'x': float(s['x']), 'y': float(s['y']), 'max_range': float(plan['max_range'])}
            for i, s in enumerate(scene['starts'][:int(plan['num_drones'])])]
    avail = [{'id': int(t['id']), 'x': float(t['x']), 'y': float(t['y']), 'priority': int(t.get('priority', 0)),
              'deadline': None} for t in plan['targets']]
    return idle, avail


def make_allocator(profile: dict, plan: dict, api_key):
    """The orchestrator's LLMAllocator with the settings orchestrator_node._build_allocator uses."""
    from llm_orchestrator.allocator_llm import LLMAllocator
    return LLMAllocator(model=profile['model'], base_url=C.LLM_BASE_URL, api_key=api_key,
                        max_range=float(plan['max_range']), field_bounds=plan['field_bounds'],
                        timeout=C.LLM_TIMEOUT_S, logger=None, safety_enabled=True,
                        prompt_variant=str(profile.get('prompt_variant') or 'P0'),
                        temperature=float(profile.get('temperature') or 0.0),
                        provider=profile.get('provider'), reasoning=profile.get('reasoning'),
                        max_tokens=profile.get('max_tokens'))


def drain_abandoned():
    from llm_orchestrator.llm_client import drain_abandoned as drain
    return drain()


def default_backend():
    return {'make_allocator': make_allocator, 'drain': drain_abandoned, 'read_key': D.read_key,
            'sleep': time.sleep}


def probe(alloc, idle, avail) -> dict:
    """One request through the allocator. replied: a reply within the 25 s deadline."""
    cost0 = float(alloc.cost_total or 0.0)
    alloc.allocate([dict(d) for d in idle], [dict(t) for t in avail])
    call = dict(alloc.last_call or {})
    lat = call.get('latency')
    lat = float(lat) if isinstance(lat, (int, float)) else float('nan')
    status = call.get('status') or 'none'
    out = {'status': status, 'latency': lat, 'provider': call.get('served_provider') or '',
           'cost': max(0.0, float(alloc.cost_total or 0.0) - cost0),
           'replied': status in REPLY and lat <= C.LLM_TIMEOUT_S, 'detail': ''}
    if status == 'llm_error':
        kind, codes = C.llm_error_kind(call.get('error'))
        out['detail'] = f" ({kind}, HTTP {';'.join(str(c) for c in codes) or 'none'})"
    return out


class Session:
    def __init__(self, base, log, sleep, cost_cap=None):
        self.base, self.log, self.sleep = base, log, sleep
        self.cost_cap = C.COST_CAP if cost_cap is None else float(cost_cap)
        self.state_path = os.path.join(base, 'campaign_state.json')
        self.state = C.load_state(self.state_path)
        self.stamp = time.strftime('%Y%m%dT%H%M%S')
        self.n = 0

    def add_cost(self, label, cost):
        self.n += 1
        C.add_cost(self.state, f'test_request/{self.stamp}/{label}/{self.n}', float(cost))
        C.save_state(self.state_path, self.state)

    def check_cap(self, when):
        if self.state['cost_total'] >= self.cost_cap:
            raise D.Stop(EXIT_COST, f"cost cap reached {when}: cumulative ${self.state['cost_total']:.4f} "
                                    f">= ${self.cost_cap:.2f}")

    def check_model(self, slug, alloc, idle, avail) -> bool:
        for i in range(1, N_REQUESTS + 1):
            self.check_cap(f'before test request {i} of {slug}')
            r = probe(alloc, idle, avail)
            self.add_cost(slug, r['cost'])
            self.log(f"test_request {slug} request {i}/{N_REQUESTS}: {r['status']}{r['detail']}, latency "
                     f"{r['latency']:.2f} s, provider {r['provider'] or '-'}, cost ${r['cost']:.6f}, cumulative "
                     f"${self.state['cost_total']:.4f}")
            if r['status'] == 'auth_error':
                raise D.Stop(EXIT_AUTH, f"HTTP 401/402/403 in the test request of {slug} (key or credit)")
            if not r['replied']:
                return False
        return True

    def drain(self, drain):
        """Add the cost of requests abandoned at the deadline once they finish."""
        waited = 0.0
        while True:
            done, running = drain()
            for u in done:
                c = u.get('cost') if isinstance(u, dict) else None
                if isinstance(c, (int, float)) and not isinstance(c, bool):
                    self.add_cost('late', c)
                    self.log(f"test_request late cost of an abandoned request: ${float(c):.6f}, cumulative "
                             f"${self.state['cost_total']:.4f}")
            if running == 0 or waited >= DRAIN_WAIT_S:
                if running:
                    self.log(f"test_request: {running} abandoned request(s) still running after "
                             f"{DRAIN_WAIT_S:g} s; their cost is not counted here")
                return
            self.sleep(1.0)
            waited += 1.0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', required=True, help='models to check (llm_profiles keys)')
    ap.add_argument('--out', default=os.path.join(D.WS, 'stage6_runs'),
                    help="the campaign folder (the driver's --out; <out>/smoke for a smoke session)")
    ap.add_argument('--scene-root', default=os.path.join(D.WS, 'scenes'))
    ap.add_argument('--config', default=os.path.join(D.WS, 'src', 'llm_orchestrator', 'config', 'stage5.yaml'))
    ap.add_argument('--freeze', default=None,
                    help="the campaign's freeze.json: its extra cost_cap_usd is the cap (default $35)")
    return ap.parse_args(argv)


def main(argv=None, backend=None) -> int:
    a = parse_args(argv)
    be = backend or default_backend()
    base = os.path.expanduser(a.out)
    os.makedirs(base, exist_ok=True)
    log = D.Log(base)
    try:
        with open(os.path.expanduser(a.config)) as f:
            cfg = yaml.safe_load(f)
        with open(os.path.join(os.path.expanduser(a.scene_root), C.SMOKE_SCENE, 'scene.yaml')) as f:
            scene = yaml.safe_load(f)
        plans = {m: request_plan(scene, cfg, m) for m in a.models}
    except (OSError, ValueError, KeyError) as e:
        log(f"test_request STOP ({EXIT_USAGE}): {e}")
        return EXIT_USAGE
    cap = None
    if a.freeze:
        try:
            cap, prob = C.manifest_cost_cap(D.freeze.load_freeze(os.path.expanduser(a.freeze)))
        except (OSError, ValueError) as e:
            cap, prob = None, f'cannot read the freeze: {e}'
        if prob:
            log(f"test_request STOP ({EXIT_FREEZE}): {prob}")
            return EXIT_FREEZE
    s = Session(base, log, be.get('sleep', time.sleep), cap)
    log(f"test_request start: models {', '.join(a.models)}; P0 on the start state of {C.SMOKE_SCENE} seed "
        f"{C.SMOKE_SEEDS[0]} at {C.SMOKE_N} targets; {N_REQUESTS} replies in a row within "
        f"{C.LLM_TIMEOUT_S:g} s needed; not campaign data; out {D.freeze.public_path(base)}; cost cap "
        f"${s.cost_cap:.2f} ({'freeze' if a.freeze else 'default'})")
    results = {}
    code = 0
    try:
        s.check_cap('before the test requests')
        key = be['read_key']()
        for m in a.models:
            alloc = be['make_allocator'](plans[m]['llm'], plans[m], key)
            if getattr(alloc, 'prompt_hash', None):
                transport = getattr(getattr(alloc, 'client', None), 'transport', None) or '-'
                log(f"test_request {m}: model {plans[m]['llm']['model']}, prompt_hash {alloc.prompt_hash}, "
                    f"transport {transport}")
            idle, avail = start_state(plans[m], scene)
            results[m] = s.check_model(m, alloc, idle, avail)
            log(f"test_request {m}: {'PASS' if results[m] else 'FAIL'}")
        s.drain(be['drain'])
        s.check_cap('after the test requests')
    except D.Stop as e:
        log(f"test_request STOP ({e.code}): {e}")
        code = e.code
    except KeyboardInterrupt:
        log('test_request stopped by Ctrl+C')
        return D.EXIT_INT
    if code:
        return code
    passed = [m for m in a.models if results.get(m)]
    failed = [m for m in a.models if not results.get(m)]
    log(f"test_request done: PASS {', '.join(passed) or 'none'}; FAIL {', '.join(failed) or 'none'}; "
        f"cumulative cost ${s.state['cost_total']:.4f}")
    return 0 if not failed else EXIT_FAIL


if __name__ == '__main__':
    sys.exit(main())
