"""Drive orchestrator_node offline with fake ROS, a fake clock, straight-line
drone motion and a fake LLM, to produce a real events.csv.

usage: python3 sim_harness.py PKG_ROOT PLAN_JSON EVENTS_CSV LLM_MODE [STATUS_CYCLE]
  PKG_ROOT      folder that contains the llm_orchestrator package
  LLM_MODE      'greedy' = nearest-target pairs that IGNORE per-drone caps
                'capaware' = nearest in-range target per drone (respects caps
                in the snapshot it was given)
                'dupdrone' = greedy, but one drone is named for two targets
  env FAKE_LAT_TICKS = simulated LLM latency in control ticks (0.2 s each);
  with latency the state can change while the request is in flight
  STATUS_CYCLE  optional comma list cycled per call: ok,parse,shape,timeout,error,auth
"""
import json
import math
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fake_ros  # noqa: E402

SPAWN = {0: (-20.0, -9.0), 1: (-20.0, -7.0), 2: (-20.0, -5.0)}
STATE = {'tick': 0, 'released': 0}
LAT_TICKS = int(os.environ.get('FAKE_LAT_TICKS', '0'))
SPEED, DT = float(os.environ.get("FAKE_SPEED", "0.6")), 0.2


class FakeClock:
    def __init__(self):
        self.t = 1_000_000.0

    def time(self):
        return self.t

    def monotonic(self):
        return self.t

    def sleep(self, s):
        pass


def greedy(state):
    """Nearest free target per drone in id order, ignoring per-drone caps."""
    taken, out = set(), []
    for d in state['drones']:
        best = None
        for t in state['targets']:
            if t['id'] in taken:
                continue
            dist = math.hypot(d['x'] - t['x'], d['y'] - t['y'])
            if best is None or dist < best[0]:
                best = (dist, t['id'])
        if best:
            taken.add(best[1])
            out.append({'drone_id': d['id'], 'target_id': best[1]})
    return out


def capaware(state):
    """Nearest in-range free target per drone (caps from the given snapshot)."""
    taken, out = set(), []
    gmax = state.get('max_range') or 1e9
    for d in state['drones']:
        cap = d.get('max_range', gmax)
        best = None
        for t in state['targets']:
            if t['id'] in taken:
                continue
            dist = math.hypot(d['x'] - t['x'], d['y'] - t['y'])
            if dist <= cap and (best is None or dist < best[0]):
                best = (dist, t['id'])
        if best:
            taken.add(best[1])
            out.append({'drone_id': d['id'], 'target_id': best[1]})
    return out


def dupdrone(state):
    """Greedy, but the first drone is also named for the second pair (one drone
    given two targets), as weaker models sometimes answer (D6)."""
    out = greedy(state)
    if len(out) >= 2:
        out[1] = dict(out[1], drone_id=out[0]['drone_id'])
    return out


def make_fake_client(cycle, parse_error_cls, policy=greedy):
    calls = {'n': 0}

    class FakeClient:
        transport = 'fake'

        def __init__(self, base_url, api_key, model, **kw):
            self.model = model
            self.kw = kw

        def complete_json(self, system, user, timeout):
            mode = cycle[calls['n'] % len(cycle)] if cycle else 'ok'
            calls['n'] += 1
            my = calls['n']
            if LAT_TICKS:                  # simulated latency: wait for release
                while STATE['released'] < my:
                    time.sleep(0.0005)
            state = json.loads(user.split('\n')[1])
            info = {'raw': '', 'prompt_tokens': 300, 'completion_tokens': 40,
                    'total_tokens': 340, 'cost': 0.0001, 'reasoning_tokens': 0,
                    'served_model': self.model + '-served',
                    'served_provider': 'FakeProv', 'generation_id': 'gen',
                    'finish_reason': 'stop'}
            if mode == 'timeout':
                raise type('APITimeoutError', (Exception,), {})('Request timed out.')
            if mode == 'error':
                raise RuntimeError('HTTP 502 bad gateway')
            if mode == 'auth':
                try:
                    from llm_orchestrator.llm_client import LLMAuthError
                except ImportError:
                    LLMAuthError = RuntimeError
                raise LLMAuthError('HTTP 402: insufficient credits')
            if mode == 'slowfail':     # B2: forces Hungarian fallback on stale state
                raise type('APITimeoutError', (Exception,), {})('Request timed out.')
            if mode == 'parse':
                info['raw'] = 'not json at all'
                raise parse_error_cls('unparseable json: x', info)
            if mode == 'shape':
                obj = {'pairs': []}
            else:
                obj = {'assignments': policy(state), 'rationale': 'fake'}
            info['raw'] = json.dumps(obj)
            return obj, info
    return FakeClient


def main():
    pkg_root, plan_path, ev_path, llm_mode = sys.argv[1:5]
    cycle = sys.argv[5].split(',') if len(sys.argv) > 5 and sys.argv[5] else []
    fake_ros.install()
    sys.path.insert(0, pkg_root)
    os.environ['OPENROUTER_API_KEY'] = 'fake-key-for-offline-test'
    from llm_orchestrator import allocator_llm, orchestrator_node as ON
    try:
        from llm_orchestrator.llm_client import LLMParseError
    except ImportError:              # Stage 4 baseline has no LLMParseError
        class LLMParseError(ValueError):
            def __init__(self, msg, info):
                super().__init__(msg)
    allocator_llm.LLMClient = make_fake_client(
        cycle, LLMParseError,
        policy={'capaware': capaware, 'dupdrone': dupdrone}.get(llm_mode, greedy))
    clock = FakeClock()
    ON.time = types.SimpleNamespace(time=clock.time, monotonic=clock.monotonic,
                                    sleep=clock.sleep)
    raw_dir = os.path.join(os.path.dirname(ev_path), 'raw_llm')
    fake_ros.Node.PARAM_OVERRIDES = {
        'stage3_plan': plan_path, 'log_csv': ev_path, 'raw_llm_dir': raw_dir,
        'git_commit': 'offline', 'requery_guard': True, 'llm_timeout': 25.0}
    node = ON.OrchestratorNode()
    pos = {i: list(SPAWN[i]) for i in node.drones}
    sub = {'fut': None, 'tick': 0}
    for _ in range(int(420 / DT) + 50):
        clock.t += DT
        for i, d in node.drones.items():
            if d.goal is not None and not d.failed:
                gx, gy = d.goal.pose.position.x, d.goal.pose.position.y
                dx, dy = gx - pos[i][0], gy - pos[i][1]
                dist = math.hypot(dx, dy)
                step = min(dist, SPEED * DT)
                if dist > 1e-9:
                    pos[i][0] += dx / dist * step
                    pos[i][1] += dy / dist * step
            node.subs[f'/drone_{i}_visual_slam/odom'](fake_ros.Odometry(*pos[i]))
        node._control_loop()
        STATE['tick'] += 1
        if node._pending is not None:
            if node._pending is not sub['fut']:
                sub['fut'], sub['tick'] = node._pending, STATE['tick'] - 1
            if STATE['tick'] >= sub['tick'] + LAT_TICKS:
                if LAT_TICKS and sub.get('released') is not sub['fut']:
                    STATE['released'] += 1
                    sub['released'] = sub['fut']
                node._pending.exception()  # wait: deterministic apply next tick
        if node.mission_done:
            break
    node._csv_file.close()
    if node._pool is not None:
        node._pool.shutdown(wait=True)
    print('done', 'mission_done=', node.mission_done)


if __name__ == '__main__':
    main()
