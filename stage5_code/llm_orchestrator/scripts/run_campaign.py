#!/usr/bin/env python3
"""Stage 3 batch runner (headless, no RViz).

Iterates {conditions} x {scenarios} x {seeds} with MATCHED seeds (the run plan is
deterministic from (seed, scenario), so B1/Proposed/B2 for a given (seed,
scenario) share the identical layout + events). For each run it:

  1. generates the run plan JSON (scenario.py),
  2. launches the swarm sim (map_seed = run seed) + the orchestrator (headless),
  3. waits for the orchestrator to self-terminate (COMPLETE/ABORT) or a timeout,
  4. tears the sim down cleanly,
  5. RE-RUNS the same seed on any execution failure — a planner crash, a
     watchdog-ABORT (mission didn't COMPLETE in time), an outer timeout, or a
     missing events.csv — bounded by --max-retries. Every attempt is recorded in
     attempts_log.csv, and the final row keeps success_first_attempt vs
     success_with_retry (+ retry_reasons) DISTINCT so retried successes are never
     silently counted as clean ones,
  6. computes metrics -> run_summary.csv (+ per-attempt attempts_log.csv).

Stage 5 options (all optional; without them the runner behaves as in Stage 4):
  --llm-model SLUG       model profile key from the config's ``llm_profiles``
                         (model id, temperature, provider routing, reasoning);
                         written into each LLM run's plan.json as plan['llm']
  --prompt-variant Pk    P0 (Stage 2-4 prompt) or P1-P5 (prompts.py)
  --resume               keep run_summary/attempts_log and skip (scenario, seed,
                         condition) triples already finalised in attempts_log
  --map-cache DIR        share one obstacle-map cache across runs-dirs
  --llm-timeout S        wall-clock deadline per LLM call (default 25 s)
  Amendment A1: re-runs are triggered only by infrastructure failures (planner
  crash, outer timeout, missing events.csv) and the watchdog ABORT, as in
  Stage 3-4; LLM transport errors are NOT a re-run reason (the client already
  retries transient errors inside the deadline). The campaign STOPS on an HTTP
  401/402/403 (bad key / no credit) and after 3 consecutive LLM runs in which
  no LLM call returned a reply, without recording the failing run (D4: parse
  and shape failures count as replies).

Run:
  python3 src/llm_orchestrator/scripts/run_campaign.py --smoke
  python3 src/llm_orchestrator/scripts/run_campaign.py \
      --conditions B1,Proposed,B2 --scenarios S0,S1,S2,S3 --seeds 1,2
"""

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np

# Make the package importable when run as a plain script.
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from llm_orchestrator import scenario as SC  # noqa: E402

# random_forest params — MUST mirror swarm_manual.launch.py so the cached map
# used for Fix B planning is identical to the map the sim launches (deterministic
# per seed via ObstacleShape/seed, Fix A). map_seed is injected per call.
MAP_NODE_PARAMS = (
    "-p map/x_size:=36.0 -p map/y_size:=20.0 -p map/z_size:=3.0 "
    "-p map/resolution:=0.1 -p map/obs_num:=200 -p map/circle_num:=200 "
    "-p ObstacleShape/lower_rad:=0.5 -p ObstacleShape/upper_rad:=0.7 "
    "-p ObstacleShape/lower_hei:=0.0 -p ObstacleShape/upper_hei:=3.0 "
    "-p ObstacleShape/radius_l:=0.7 -p ObstacleShape/radius_h:=0.5 "
    "-p ObstacleShape/z_l:=0.7 -p ObstacleShape/z_h:=0.8 "
    "-p ObstacleShape/theta:=0.5 -p sensing/radius:=5.0 -p sensing/rate:=1.0 "
    "-p min_distance:=1.2")

WS = os.path.expanduser('~/drone_ws')
DEFAULT_CONFIG = os.path.join(_PKG_DIR, 'config', 'stage3.yaml')
SOURCE = f'source /opt/ros/humble/setup.bash && source {WS}/install/setup.bash'
KEY_FILE = os.path.expanduser('~/.openrouter_key')
EXIT_OUTAGE = 75    # outage stop: run_stage5.sh waits and reruns (D4)

# sim node name patterns for teardown
SIM_PATTERNS = ['ego_planner_node', 'traj_server', 'random_forest',
                'quadrotor_simulator', 'so3_control', 'odom_visualization',
                'pcl_render', 'swarm_manual', 'mockamap',
                'orchestrator_node']   # a leftover orchestrator would publish goals and call the API


def log(msg):
    print(f"[campaign] {msg}", flush=True)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ['git', '-C', _PKG_DIR, 'rev-parse', 'HEAD'],
            text=True).strip()
    except Exception:  # noqa: BLE001
        return 'nogit'


def bash_popen(cmd: str, logfile: str, env=None):
    """Start a bash command in its own session (so we can kill the group)."""
    f = open(logfile, 'w')
    p = subprocess.Popen(['bash', '-c', f'{SOURCE} && exec {cmd}'],
                         stdout=f, stderr=subprocess.STDOUT,
                         start_new_session=True, env=env)
    p._logf = f  # keep handle
    return p


def kill_group(p):
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    try:
        p._logf.close()
    except Exception:  # noqa: BLE001
        pass


def teardown_sim():
    """Best-effort kill of any lingering sim nodes between runs."""
    for pat in SIM_PATTERNS:
        subprocess.run(['pkill', '-9', '-f', pat],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)


def _grab_cloud(timeout: float = 30.0):
    """Subscribe to /map_generator/global_cloud and return one Nx2 (x,y) snapshot.

    The generator republishes at sensing/rate (1 Hz), so a plain VOLATILE sub
    catches the next periodic message. Returns None on timeout."""
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2
    got = {'arr': None}

    class _Grab(Node):
        def __init__(self):
            super().__init__('seed_cloud_grabber')
            self.create_subscription(
                PointCloud2, '/map_generator/global_cloud', self._cb, 10)

        def _cb(self, msg):
            if got['arr'] is not None:
                return
            off = {f.name: f.offset for f in msg.fields}
            step = msg.point_step
            raw = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(-1, step // 4)
            got['arr'] = np.column_stack(
                [raw[:, off['x'] // 4], raw[:, off['y'] // 4]]).astype(np.float32)

    rclpy.init()
    node = _Grab()
    end = time.time() + timeout
    while rclpy.ok() and got['arr'] is None and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    return got['arr']


def ensure_seed_cloud(seed: int, cache_dir: str):
    """Return the seed's deterministic obstacle map (Nx2), generating+caching once.

    Launches ONLY the map node (map_seed=seed) headlessly, grabs one global_cloud,
    caches to <cache_dir>/seed<seed>_cloud.npy. Deterministic via Fix A, so the
    cached map matches what the swarm launches for the same seed."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f'seed{seed}_cloud.npy')
    if os.path.exists(path):
        return np.load(path).reshape(-1, 2)
    log(f"generating obstacle-map cache for seed {seed} (Fix B) ...")
    teardown_sim()
    node = bash_popen(
        f"ros2 run map_generator random_forest --ros-args "
        f"-p ObstacleShape/seed:={float(seed)} {MAP_NODE_PARAMS}",
        os.path.join(cache_dir, f'seed{seed}_mapnode.log'))
    try:
        time.sleep(4.0)  # let it generate + start publishing
        arr = _grab_cloud(timeout=30.0)
    finally:
        kill_group(node)
        teardown_sim()
    if arr is None or len(arr) == 0:
        raise RuntimeError(f"failed to capture obstacle cloud for seed {seed}")
    np.save(path, arr.astype(np.float32))
    log(f"  cached {len(arr)} obstacle pts -> {path}")
    return arr


def detect_planner_crash(swarm_log: str) -> bool:
    try:
        with open(swarm_log, 'r', errors='ignore') as f:
            txt = f.read()
    except OSError:
        return False
    return ('process has died' in txt and 'ego_planner_node' in txt) or \
           ('has already been added to an executor' in txt)


def run_tag(condition, scenario, seed, llm=None):
    """Run id / folder name. LLM runs with a Stage 5 profile carry the model
    slug and prompt variant so ids stay unique when campaigns are pooled."""
    tag = f"{condition}_{scenario}_seed{seed}"
    if llm and condition != 'B1':
        tag += f"__{llm['slug']}__{llm['prompt_variant']}"
    return tag


def run_once(condition, scenario, seed, cfg, cfgpath, runs_dir, commit,
             api_key, settle_launch, try_idx, obstacle_xy=None,
             requery_guard=False, llm=None, llm_timeout=25.0):
    tag = run_tag(condition, scenario, seed, llm)
    plan = SC.build_run_plan(seed, scenario, condition, cfg,
                             run_id=tag, obstacle_xy=obstacle_xy)
    if llm and condition != 'B1':
        plan['llm'] = {k: llm.get(k) for k in ('model', 'prompt_variant',
                                               'temperature', 'provider',
                                               'reasoning', 'max_tokens', 'slug')}
    rundir = os.path.join(runs_dir, tag + (f"_try{try_idx}" if try_idx else ''))
    if os.path.exists(rundir):
        # Left over from an interrupted campaign: keep it, but never mix its
        # files (raw_llm/*) with the new attempt.
        os.rename(rundir, f"{rundir}_stale{int(time.time())}")
    os.makedirs(rundir, exist_ok=True)
    plan_path = os.path.join(rundir, 'plan.json')
    with open(plan_path, 'w') as f:
        json.dump(plan, f, indent=2)

    ev = os.path.join(rundir, 'events.csv')
    obs = os.path.join(rundir, 'obstacles.npy')
    raw = os.path.join(rundir, 'raw_llm')
    swarm_log = os.path.join(rundir, 'swarm.log')
    orch_log = os.path.join(rundir, 'orch.log')
    n = plan['num_drones']
    pw = cfg.get('allocation', {}).get('priority_weight', 25.0)
    max_run = float(plan['run_control'].get('max_run_seconds', 120))

    log(f"RUN {tag}{f' (retry {try_idx})' if try_idx else ''} "
        f"map_seed={plan['map_seed']} events={len(plan['events'])}")

    swarm = orch = None
    timed_out = False
    try:
        # 1) swarm
        swarm = bash_popen(
            f"ros2 launch ego_planner swarm_manual.launch.py "
            f"num_drones:={n} map_seed:={plan['map_seed']}", swarm_log)
        time.sleep(settle_launch)

        # 2) orchestrator (headless); inherits API key for Proposed/B2
        env = dict(os.environ)
        if api_key:
            env['OPENROUTER_API_KEY'] = api_key
        orch_cmd = (
            f"ros2 run llm_orchestrator orchestrator_node --ros-args "
            f"-p stage3_plan:={plan_path} -p log_csv:={ev} "
            f"-p obstacle_out:={obs} -p raw_llm_dir:={raw} "
            f"-p git_commit:={commit} -p priority_weight:={pw} "
            f"-p llm_timeout:={float(llm_timeout)} "
            f"-p requery_guard:={'true' if requery_guard else 'false'}")
        orch = bash_popen(orch_cmd, orch_log, env=env)

        # 3) wait for orchestrator to self-terminate (COMPLETE/ABORT) or timeout
        deadline = time.time() + max_run + 45.0
        while True:
            rc = orch.poll()
            if rc is not None:
                break
            if time.time() > deadline:
                timed_out = True
                kill_group(orch)
                break
            time.sleep(1.0)
    finally:
        # 4) teardown, also on Ctrl+C / SIGTERM / SIGHUP (the sim and the
        # orchestrator run in their own sessions and would outlive us)
        kill_group(orch)
        kill_group(swarm)
        teardown_sim()

    crash = detect_planner_crash(swarm_log)
    log(f"  -> orch_exit={orch.poll()} timed_out={timed_out} "
        f"planner_crash={crash} events_csv={'yes' if os.path.exists(ev) else 'NO'}")
    return {'rundir': rundir, 'ev': ev, 'obs': obs, 'crash': crash,
            'timed_out': timed_out, 'tag': tag}


def compute_metrics(res, cfgpath):
    """Compute the metrics row for one attempt (does NOT append — the caller
    decides retry first, then appends the FINAL attempt with retry provenance)."""
    from llm_orchestrator import metrics as M
    import yaml
    with open(cfgpath) as f:
        cfg = yaml.safe_load(f)
    if not os.path.exists(res['ev']):
        log(f"  !! no events.csv for {res['tag']} — skipping metrics")
        return None
    obs = res['obs'] if os.path.exists(res['obs']) else None
    try:
        return M.compute_run(res['ev'], obs, cfg, planner_crash=res['crash'])
    except Exception as exc:  # noqa: BLE001 - e.g. a header-only events.csv
        log(f"  !! metrics failed for {res['tag']}: {type(exc).__name__}: {exc}")
        res['metrics_error'] = True
        return None


def classify_outcome(res, row):
    """(ok, reason): ok == a clean successful COMPLETE. reason names the failure
    that should trigger a re-run (None when ok). Retry triggers now include the
    watchdog-ABORT, not just planner crashes."""
    if res['crash']:
        return False, 'planner_crash'
    if res['timed_out']:
        return False, 'outer_timeout'
    if row is None:
        return False, 'metrics_error' if res.get('metrics_error') else 'no_events_csv'
    if int(row.get('success', 0)) == 1 and row.get('terminal_event') == 'COMPLETE':
        return True, None
    term = row.get('terminal_event', 'none')
    if term == 'ABORT':
        return False, 'watchdog_abort'
    return False, f'unsuccessful_{term}'


ATTEMPT_FIELDS = ['scenario', 'seed', 'condition', 'attempt', 'terminal_event',
                  'success', 'targets_reached', 'ok', 'reason', 'rundir',
                  'llm_model', 'prompt_variant', 'final']


def _read_attempts(attempts_log):
    if not os.path.exists(attempts_log):
        return []
    with open(attempts_log) as f:
        return list(csv.DictReader(f))


def finished_triples(attempts_log):
    """(scenario, seed, condition) whose LAST attempt is recorded. A1: every
    attempt is appended as soon as it ends, with final=1 on the last one. Logs
    written before A1 have no 'final' column; there a listed triple is final."""
    done = set()
    for r in _read_attempts(attempts_log):
        if r.get('final') in (None, '', '1'):
            done.add((r['scenario'], int(r['seed']), r['condition']))
    return done


def prior_attempts(attempts_log, scenario, seed, condition):
    """Recorded attempts of an unfinished triple (resume continues after them,
    so a recorded attempt 0 is never replaced by a new attempt 0)."""
    out = []
    for r in _read_attempts(attempts_log):
        if (r['scenario'], int(r['seed']), r['condition']) == (scenario, seed, condition):
            rec = dict(r)
            for k in ('attempt', 'success', 'ok'):
                rec[k] = int(rec[k])
            out.append(rec)
    return sorted(out, key=lambda r: r['attempt'])


def load_llm_profile(cfg, slug, variant):
    """Stage 5 model profile from cfg['llm_profiles'][slug] (None if no slug)."""
    if not slug:
        if variant != 'P0':
            raise SystemExit('--prompt-variant other than P0 needs --llm-model')
        return None
    profs = cfg.get('llm_profiles') or {}
    if slug not in profs:
        raise SystemExit(f"--llm-model {slug!r} not in config llm_profiles: "
                         f"{sorted(profs)}")
    p = profs[slug]
    return {'slug': slug, 'model': p['model'], 'prompt_variant': variant,
            'temperature': float(p.get('temperature', 0.0)),
            'provider': p.get('provider'), 'reasoning': p.get('reasoning'),
            'max_tokens': p.get('max_tokens')}


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def llm_guard(row, condition, llm, state):
    """Called for EVERY attempt before it is recorded (A1). Stops the campaign,
    leaving the attempt unrecorded, on
      * HTTP 401/402/403 (key, credit, access),
      * an attempt in which no LLM call returned a reply and at least one failed
        with a transport error (outage / routing failure: infrastructure, not
        model behaviour),
      * 3 consecutive attempts without one returned reply (e.g. all timeouts).
    A reply that fails to parse or has the wrong shape IS a reply (model
    behaviour, handled by the fallback and analysed), so it never stops the
    campaign (D4).
    """
    if not llm or condition == 'B1' or row is None:
        return
    if _int(row.get('n_auth_errors')) > 0:
        raise SystemExit('STOP: HTTP 401/402/403 from the LLM API (key, credit or '
                         'access). Fix it, then rerun the same command; this attempt '
                         'was not recorded.')
    replied = (_int(row.get('n_calls_ok')) + _int(row.get('n_parse_fail'))
               + _int(row.get('n_shape_fail')))
    dead = _int(row.get('n_proposals')) > 0 and replied == 0
    if dead and _int(row.get('n_llm_errors')) > 0:
        print('STOP: no LLM reply and transport errors in this attempt (outage or routing '
              'failure); this attempt was not recorded. run_stage5.sh waits and reruns; '
              'by hand, check OpenRouter and rerun the same command.', flush=True)
        raise SystemExit(EXIT_OUTAGE)
    state['zero_ok'] = state['zero_ok'] + 1 if dead else 0
    if state['zero_ok'] >= 3:
        raise SystemExit('STOP: 3 consecutive LLM attempts without one successful '
                         'LLM call. Check the model/provider, then rerun; this '
                         'attempt was not recorded.')


def repair_tail(path):
    """Drop a torn last line (no trailing newline) left by a crash or power
    loss mid-write, so it is neither read as a finished attempt nor merged
    with the next appended row."""
    if not os.path.exists(path):
        return
    with open(path, 'rb+') as f:
        data = f.read()
        if not data or data.endswith(b'\n'):
            return
        cut = data.rfind(b'\n') + 1
        f.seek(cut)
        f.truncate()
    log(f"repaired torn last line in {path} ({len(data) - cut} bytes dropped)")


def append_attempts(path, rows):
    """One row PER ATTEMPT (every try is recorded, retries never hidden)."""
    exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ATTEMPT_FIELDS)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in ATTEMPT_FIELDS})
        f.flush()
        os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', default='B1,Proposed,B2')
    ap.add_argument('--scenarios', default='S0,S1,S2,S3')
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    ap.add_argument('--runs-dir', default=os.path.join(WS, 'runs'))
    ap.add_argument('--run-summary', default=None)
    ap.add_argument('--max-retries', type=int, default=2)
    ap.add_argument('--settle-launch', type=float, default=10.0)
    ap.add_argument('--requery-guard', action='store_true',
                    help='Stage 4: skip LLM re-requests on an unchanged situation '
                         'that already produced no assignment')
    ap.add_argument('--smoke', action='store_true',
                    help='2-seed smoke across all conditions/scenarios')
    ap.add_argument('--llm-model', default='',
                    help='Stage 5: model profile key in config llm_profiles')
    ap.add_argument('--prompt-variant', default='P0',
                    choices=['P0', 'P1', 'P2', 'P3', 'P4', 'P5'])
    ap.add_argument('--resume', action='store_true',
                    help='keep logs and skip triples already in attempts_log')
    ap.add_argument('--map-cache', default='',
                    help='obstacle-map cache dir (default <runs-dir>/_map_cache)')
    ap.add_argument('--llm-timeout', type=float, default=25.0,
                    help='wall-clock deadline per LLM call in seconds')
    args = ap.parse_args()

    def _term(signum, _frame):     # run the finally-teardown in run_once
        raise SystemExit(f'STOPPED by signal {signum}; rerun the same command to resume')
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    conditions = args.conditions.split(',')
    scenarios = args.scenarios.split(',')
    if args.smoke:
        seeds = [1, 2]
    else:
        seeds = [int(s) for s in args.seeds.split(',')]

    runs_dir = args.runs_dir
    os.makedirs(runs_dir, exist_ok=True)
    run_summary = args.run_summary or os.path.join(runs_dir, 'run_summary.csv')
    attempts_log = os.path.join(runs_dir, 'attempts_log.csv')
    if not args.resume:
        for stale in (run_summary, attempts_log):
            if os.path.exists(stale):
                os.remove(stale)  # fresh campaign logs
    for p_ in (run_summary, attempts_log):
        repair_tail(p_)
    already = finished_triples(attempts_log) if args.resume else set()
    llm = load_llm_profile(cfg, args.llm_model, args.prompt_variant)

    commit = git_commit()
    api_key = ''
    if os.path.exists(KEY_FILE):
        api_key = open(KEY_FILE).read().strip()

    if llm and not api_key and any(c != 'B1' for c in conditions):
        raise SystemExit(f"no API key in {KEY_FILE}: LLM runs would silently "
                         "fall back to Hungarian. Aborting.")

    total = len(conditions) * len(scenarios) * len(seeds)
    log(f"campaign: {total} runs | conditions={conditions} scenarios={scenarios} "
        f"seeds={seeds} | commit={commit[:8]} | key={'yes' if api_key else 'NO'} "
        f"| requery_guard={args.requery_guard} | config={args.config}")
    if llm:
        log(f"LLM profile: {json.dumps(llm)}")
    if already:
        log(f"resume: {len(already)} triples already finalised will be skipped")
    teardown_sim()

    done = 0
    reruns = 0
    t0 = time.time()
    map_cache_dir = args.map_cache or os.path.join(runs_dir, '_map_cache')
    seed_clouds = {}    # seed -> Nx2 obstacle map (deterministic, generated once)
    guard_state = {'zero_ok': 0}
    for scenario in scenarios:
        for seed in seeds:
            if seed not in seed_clouds:
                seed_clouds[seed] = ensure_seed_cloud(seed, map_cache_dir)
            obstacle_xy = seed_clouds[seed]
            for condition in conditions:
                if (scenario, seed, condition) in already:
                    done += 1
                    continue
                # per-attempt provenance (every try recorded as soon as it ends)
                attempts = prior_attempts(attempts_log, scenario, seed, condition)
                if attempts:
                    log(f"  resume: {len(attempts)} recorded attempt(s), continuing")
                final_row = None
                for attempt in range(len(attempts), args.max_retries + 1):
                    res = run_once(condition, scenario, seed, cfg, args.config,
                                   runs_dir, commit, api_key,
                                   args.settle_launch, attempt,
                                   obstacle_xy=obstacle_xy,
                                   requery_guard=args.requery_guard,
                                   llm=llm, llm_timeout=args.llm_timeout)
                    row = compute_metrics(res, args.config)
                    llm_guard(row, condition, llm, guard_state)  # may stop, unrecorded
                    ok, reason = classify_outcome(res, row)
                    rec = {
                        'scenario': scenario, 'seed': seed, 'condition': condition,
                        'attempt': attempt,
                        'terminal_event': (row or {}).get('terminal_event', 'none'),
                        'success': int((row or {}).get('success', 0)),
                        'targets_reached': (row or {}).get('targets_reached', ''),
                        'ok': int(ok), 'reason': reason or '',
                        'rundir': res['rundir'],
                        'llm_model': (llm or {}).get('model', '') if condition != 'B1' else '',
                        'prompt_variant': (llm or {}).get('prompt_variant', '') if condition != 'B1' else '',
                        'final': int(ok or attempt == args.max_retries),
                    }
                    attempts.append(rec)
                    append_attempts(attempts_log, [rec])
                    final_row = row
                    log(f"  attempt {attempt}: terminal={rec['terminal_event']} "
                        f"success={rec['success']} "
                        f"{'OK' if ok else 'FAIL(' + reason + ')'}")
                    if ok or attempt == args.max_retries:
                        break
                    reruns += 1
                    log(f"  -> RETRY (reason={reason}) "
                        f"attempt {attempt + 1}/{args.max_retries}, SAME seed")


                # campaign provenance, kept DISTINCT (never silently merged)
                first_ok = bool(attempts[0]['ok'])
                final_ok = bool(attempts[-1]['ok'])
                n_attempts = len(attempts)
                failed_reasons = [a['reason'] for a in attempts if not a['ok']]
                retry_reasons = ';'.join(failed_reasons)
                success_first_attempt = 1 if first_ok else 0
                success_with_retry = 1 if (final_ok and not first_ok) else 0

                if final_row is not None:
                    final_row['attempt_used'] = attempts[-1]['attempt']
                    final_row['n_attempts'] = n_attempts
                    final_row['success_first_attempt'] = success_first_attempt
                    final_row['success_with_retry'] = success_with_retry
                    final_row['retry_reasons'] = retry_reasons
                    from llm_orchestrator import metrics as M
                    M.append_summary(final_row, run_summary)
                    log(f"  RESULT {condition}_{scenario}_seed{seed}: "
                        f"success={final_row['success']} "
                        f"reached={final_row['targets_reached']}/{final_row['targets_required']} "
                        f"spl={final_row['spl']} makespan={final_row['makespan']} | "
                        f"first_attempt={success_first_attempt} "
                        f"with_retry={success_with_retry} "
                        f"retries={n_attempts - 1} reasons=[{retry_reasons}]")
                else:
                    log(f"  RESULT {condition}_{scenario}_seed{seed}: NO metrics row "
                        f"(all {n_attempts} attempts failed: [{retry_reasons}])")

                done += 1
                log(f"progress {done}/{total} | elapsed {int(time.time()-t0)}s "
                    f"| reruns {reruns}")

    log(f"CAMPAIGN DONE: {done} runs, {reruns} re-runs, "
        f"summary -> {run_summary} | per-attempt -> {attempts_log}")
    teardown_sim()


if __name__ == '__main__':
    main()
