#!/usr/bin/env python3
"""Stage 6 campaign driver: runs the frozen run order block by block, unattended, on the VM.

Run on the VM (ROS 2 Humble, ~/drone_ws built with real_map and llm_orchestrator):
  python3 run_stage6.py --smoke --out ~/drone_ws/stage6_smoke/s1     # 14 smoke runs (section 10; a new
                                                                      # folder under stage6_smoke each time)
  python3 run_stage6.py --vmcheck                                     # VM check: 1 B1 + 1 Proposed run
  python3 run_stage6.py --run-order run_order.csv --freeze freeze.json --freeze-map freeze_map.json
  python3 run_stage6.py --run-order run_order.csv --freeze freeze.json --freeze-map freeze_map.json \
      --blocks 1 2
--freeze-map is a JSON object {freeze key: path of that file on this machine}.
Per attempt it writes <out>/runs/<run_id>/attempt_<k>/ (plan.json, swarm.log, odom.log, orch.log,
events.csv, relay.csv, relay_wp.csv, odom_rate.csv, mem.csv, raw_llm/) and appends one row to <out>/attempts.csv,
which is the source of truth for resuming: the same command started again continues where it
stopped (a run cut by a crash or Ctrl+C is rerun; its folder is kept as attempt_<k>_stale<time>).
--smoke writes the same layout under <out>/smoke/ and ignores the run order and the freeze.
--vmcheck runs one B1 and then one Proposed run (first --models entry, default claude-sonnet-4.6) on
factory_hitech, seed 999, 15 targets, end to end, under <out>/vmcheck/ (same layout; block -1; not
analysed; run order and freeze ignored; outage rule and key scan as in smoke), and ends with a
summary in campaign.log (reason, attempt, elapsed, cost, and whether events.csv, odom_rate.csv,
mem.csv, relay.csv and relay_wp.csv exist and are non-empty).
Proposed/B2 read the OpenRouter key from ~/.openrouter_key and pass it to the orchestrator only
through the environment; B1/B1r never read it and their processes never see it.
LLM-outage rule (design v5 sections 3.7 and 3.8). Checked in this order for every attempt:
HTTP 401/402/403 > prompt_hash mismatch > other HTTP 4xx or an llm_error that cannot be classified
> outage > no-reply streak of 3 > planner_died > outer_timeout > no_events > incomplete_events >
abort > all_calls_failed > ok; the LLM rows are checked only when the attempt has a metrics row.
"Reply" = n_calls_ok + n_parse_fail + n_shape_fail > 0 (a timeout is not a reply and not a
transport error). The kind of each llm_error is read from its PROPOSAL row in events.csv.
  outage: no reply, >= 1 llm_error and every llm_error transient (connection, HTTP 408/409/429/5xx,
    HTTP 200 without choices or with finish_reason error): the attempt is not recorded, the
    campaign pauses 600 s (campaign_lib.OUTAGE_WAIT_S, written to campaign.log) and reruns the same
    run with the same attempt number before any other run. At most 6 pauses in a row without a
    recorded Proposed/B2 attempt with a reply in between; the 7th consecutive outage cut stops
    without pausing (exit 8).
  no-reply streak: recorded Proposed/B2 attempts with >= 1 LLM request and no reply, across
    models in run order; a reply resets it; B1/B1r, attempts without a metrics row and cut attempts
    do not change it. The attempt that would make it 3 is cut and the campaign stops (exit 9).
  per-model streak: the same count per model, checked after recording; the 6th stops the
    campaign after it is recorded (exit 10; all 6 stay as data).
  The three counters live in memory and start at 0 whenever the driver starts; the pause resets
  none of them. Before rerunning after exit 8, 9 or 10, check every model of the stop with
  test_request.py (design 3.8); the STOP message prints the full command with this campaign's
  --out, --freeze, --config and --scene-root.
Every cut attempt (auth, prompt_hash, http4xx, unclassified, outage, no-reply streak, metrics
error) has its cost counted in campaign_state.json and checked against the cost cap, its folder
scanned for the key and kept as attempt_<k>_<tag><time>, and one row appended to
<out>/cut_attempts.csv. The members of a no-reply streak that stopped the campaign (rule 3 or 6)
are appended to <out>/stops.csv (recorded 1 = in attempts.csv, 0 = the cut attempt). At start the
driver finishes a folder rename cut short by a crash (campaign_state.json pending_move) and appends
the missing cut_attempts.csv row of any kept cut folder (times and wait_index then empty).
--smoke applies the same rules except the no-skip rule: a model stopped by the pause cap is
skipped for the rest of that smoke session (it fails the smoke, smoke_check.py) and the other
models go on with all three counters reset to 0, as the campaign's stop and restart would leave
them; the session then ends with exit 8. Smoke has no freeze, so prompt_hash is not checked during
smoke (--vmcheck likewise).
Cost cap (design 8): the campaign uses the freeze manifest's extra cost_cap_usd (a number from 35
to 48, set at freeze from cost_projection.py; any other value fails the freeze check, exit 6) and
$35 when the freeze has none; --smoke and --vmcheck always use $35. The cap in use is logged at start.
Exit codes: 0 done, 2 usage/config error, 3 cost cap reached (the cap in use, see above), 4 'sk-or' found in a run
folder, 5 HTTP 401/402/403 from the API (top up or fix the key, then rerun the same command; the
cut run is rerun with the same attempt number, its folder is kept as attempt_<k>_authcut<time>), 6 freeze
check failed (also when an LLM run's events.csv carries a prompt_hash other than the frozen one:
the attempt is not recorded, its folder is kept as attempt_<k>_hashcut<time>; restore the frozen
orchestrator, then rerun the same command), 7 the metrics code failed on an events.csv that has a COMPLETE/ABORT row (traceback in
campaign.log; the attempt is not recorded, its folder is kept as attempt_<k>_metricserr<time>; fix
the cause, then rerun the same command), 8 outage pause cap: the 7th consecutive outage cut
(attempt_<k>_outagecut<time>), 9 no-reply streak of 3 across models (attempt_<k>_streakcut<time>),
10 per-model no-reply streak of 6 (recorded, nothing cut), 11 another HTTP 4xx (not 401, 402,
403, 408, 409, 429) or an llm_error that cannot be classified (attempt_<k>_http4xxcut<time> or
attempt_<k>_unclasscut<time>; no wait; a fix that changes the request is a deviation; if the same
4xx recurs when rerun unchanged, apply rule (a)/(b) of design 3.8), 130 stopped by Ctrl+C or
SIGTERM (sim torn down, also during an outage pause). After every stop the same command resumes:
the cut run is rerun with the same attempt number.
"""
import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_lib as C  # noqa: E402
import exp_plan  # noqa: E402
import freeze  # noqa: E402
import run_order as RO  # noqa: E402

WS = os.path.expanduser('~/drone_ws')
KEY_FILE = os.path.expanduser('~/.openrouter_key')
KEY_ENV = 'OPENROUTER_API_KEY'
SOURCE = f'source /opt/ros/humble/setup.bash && source {WS}/install/setup.bash'
TEARDOWN = ['ego_planner_node', 'traj_server', 'random_forest', 'quadrotor_simulator', 'so3_control',
            'odom_visualization', 'pcl_render', 'swarm_manual', 'mockamap', 'poscmd_2_odom',
            'swarm_realmap', 'realmap_publisher', 'waypoint_relay', 'scene_markers', 'orchestrator_node',
            'odom_rate_logger']
MEM_PROCS = ['ego_planner_node', 'pcl_render_node', 'traj_server', 'realmap_publisher',
             'waypoint_relay', 'orchestrator_node']
EXIT_USAGE, EXIT_COST, EXIT_KEY, EXIT_AUTH, EXIT_FREEZE, EXIT_METRICS, EXIT_INT = 2, 3, 4, 5, 6, 7, 130
EXIT_PAUSE_CAP, EXIT_STREAK, EXIT_MODEL_STREAK, EXIT_HTTP4XX = 8, 9, 10, 11
CUT_TAGS = {'auth_error': 'authcut', 'prompt_hash': 'hashcut', 'metrics_error': 'metricserr',
            'http4xx': 'http4xxcut', 'unclassified': 'unclasscut', 'outage': 'outagecut',
            'no_reply_streak': 'streakcut'}


class Stop(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class Log:
    def __init__(self, base):
        self.path = os.path.join(base, 'campaign.log')

    def __call__(self, msg):
        line = f"[stage6 {datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(self.path, 'a') as f:
            f.write(line + '\n')


# ----------------------------------------------------------------- process layer (from the pilot)
def popen(args, logfile, env):
    f = open(logfile, 'w')
    p = subprocess.Popen(['bash', '-c', f'{SOURCE} && exec {shlex.join(args)}'], stdout=f,
                         stderr=subprocess.STDOUT, start_new_session=True, env=env)
    p._logf = f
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


def teardown():
    for pat in TEARDOWN:
        subprocess.run(['pkill', '-9', '-f', pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.0)


def used_ram_mb() -> float:
    info = {}
    with open('/proc/meminfo') as f:
        for line in f:
            k, v = line.split(':', 1)
            info[k] = float(v.split()[0])
    return (info['MemTotal'] - info['MemAvailable']) / 1024.0


def rss_by_name(patterns):
    """Sum of resident memory (MB) of processes whose command line contains each pattern."""
    out = {p: 0.0 for p in patterns}
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode(errors='ignore')
            if not cmd or cmd.startswith('bash ') or 'bin/ros2 ' in cmd:
                continue
            with open(f'/proc/{pid}/status') as f:
                rss = next((float(l.split()[1]) for l in f if l.startswith('VmRSS:')), 0.0)
        except OSError:
            continue
        for p in patterns:
            if p in cmd:
                out[p] += rss / 1024.0
    return out


class MemLog:
    """mem.csv: used RAM, 1-min load average and RSS of the main processes, every 5 s."""

    def __init__(self, path):
        self.f = open(path, 'w', newline='')
        self.w = csv.writer(self.f)
        self.w.writerow(['t', 'used_mb', 'load1'] + MEM_PROCS)
        self.t0 = time.time()

    def sample(self):
        used, load1 = used_ram_mb(), os.getloadavg()[0]
        rss = rss_by_name(MEM_PROCS)
        self.w.writerow([round(time.time() - self.t0, 1), round(used, 1), round(load1, 2)] +
                        [round(rss[k], 1) for k in MEM_PROCS])
        self.f.flush()

    def close(self):
        self.f.close()


def wait(seconds, mem, proc=None):
    """Sleep up to `seconds`, sampling memory every 5 s; return True early if `proc` exits."""
    end = time.time() + seconds
    nxt = 0.0
    while time.time() < end:
        if time.time() >= nxt:
            mem.sample()
            nxt = time.time() + 5.0
        if proc is not None and proc.poll() is not None:
            return True
        time.sleep(0.5)
    return False


def pause(seconds):
    """The outage pause, after the simulator was torn down; Ctrl+C/SIGTERM end it (exit 130)."""
    end = time.monotonic() + float(seconds)
    while True:
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(1.0, left))


def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def child_env(api_key=None):
    """Environment for a child process; the key only when given (never inherited)."""
    env = dict(os.environ)
    env.pop(KEY_ENV, None)
    if api_key:
        env[KEY_ENV] = api_key
    return env


def execute(plan, rundir, scene_dir, settle, priority_weight, orch_env):
    """Simulator + odom logger + orchestrator for one attempt. Returns True on outer timeout."""
    j = lambda name: os.path.join(rundir, name)  # noqa: E731
    nd = str(plan['num_drones'])
    max_run = float(plan['run_control']['max_run_seconds'])
    teardown()                                   # nothing left over from an earlier run
    mem = MemLog(j('mem.csv'))
    swarm = odom = orch = None
    finished = False
    try:
        base_env = child_env(None)
        swarm = popen(['ros2', 'launch', 'real_map', 'swarm_realmap.launch.py', f'scene_dir:={scene_dir}',
                       f'num_drones:={nd}', 'show_mesh:=false', f"relay_log:={j('relay.csv')}"],
                      j('swarm.log'), base_env)
        odom = popen(['ros2', 'run', 'real_map', 'odom_rate_logger', '--ros-args', '-p', f'num_drones:={nd}',
                      '-p', f"log_csv:={j('odom_rate.csv')}"], j('odom.log'), base_env)
        wait(settle, mem)
        orch = popen(['ros2', 'run', 'llm_orchestrator', 'orchestrator_node', '--ros-args',
                      '-p', f"stage3_plan:={j('plan.json')}", '-p', f"log_csv:={j('events.csv')}",
                      '-p', f"raw_llm_dir:={j('raw_llm')}", '-p', f'llm_timeout:={C.LLM_TIMEOUT_S}',
                      '-p', 'requery_guard:=true', '-p', f'priority_weight:={float(priority_weight)}'],
                     j('orch.log'), orch_env)
        finished = wait(max_run + 60.0, mem, orch)
    finally:
        kill_group(orch)
        kill_group(odom)
        kill_group(swarm)
        teardown()
        mem.close()
    return not finished


# ----------------------------------------------------------------- config helpers
def read_key():
    if not os.path.exists(KEY_FILE):
        raise Stop(EXIT_USAGE, f"{KEY_FILE} not found; Proposed/B2 need the OpenRouter key there (chmod 600)")
    with open(KEY_FILE) as f:
        key = f.read().strip()
    if not key:
        raise Stop(EXIT_USAGE, f"{KEY_FILE} is empty")
    return key


def load_llm_profile(cfg: dict, slug: str, variant: str = 'P0') -> dict:
    """Model profile from stage5.yaml llm_profiles (same as the pilot's load_llm_profile)."""
    profs = cfg.get('llm_profiles') or {}
    if slug not in profs:
        raise ValueError(f"model {slug!r} not in llm_profiles: {sorted(profs)}")
    p = profs[slug]
    return {'slug': slug, 'model': p['model'], 'prompt_variant': variant,
            'temperature': float(p.get('temperature', 0.0)), 'provider': p.get('provider'),
            'reasoning': p.get('reasoning'), 'max_tokens': p.get('max_tokens')}


def load_compute_run():
    from llm_orchestrator import metrics  # installed Stage 5 package on the VM
    return metrics.compute_run


class Campaign:
    def __init__(self, a, base, rows, log):
        self.base, self.rows, self.log = base, rows, log
        self.smoke = a.smoke
        self.vmcheck = a.vmcheck
        self.scene_root = os.path.expanduser(a.scene_root)
        self.config_path = os.path.expanduser(a.config)
        self.settle = float(a.settle)
        with open(os.path.expanduser(a.config)) as f:
            self.cfg = yaml.safe_load(f)
        self.pw = (self.cfg.get('allocation') or {}).get('priority_weight', 25.0)
        self.attempts = os.path.join(base, 'attempts.csv')
        self.cuts = os.path.join(base, 'cut_attempts.csv')
        self.stops = os.path.join(base, 'stops.csv')
        self.guard = C.OutageGuard()         # in memory: every counter starts at 0 (design 3.7)
        self.smoke_capped = []               # smoke only: models stopped by the pause cap
        self.state_path = os.path.join(base, 'campaign_state.json')
        self.state = C.load_state(self.state_path)
        self.key = None
        self.compute_run = None
        self._scenes = {}
        self.manifest = self.fmap = self.run_order_path = None
        if not (a.smoke or a.vmcheck):
            self.manifest = freeze.load_freeze(os.path.expanduser(a.freeze))
            with open(os.path.expanduser(a.freeze_map)) as f:
                self.fmap = json.load(f)
            self.run_order_path = os.path.expanduser(a.run_order)
        # design v6 section 8: the campaign's cap is frozen (extra cost_cap_usd, 35-48) after smoke;
        # smoke, vmcheck and a freeze without it use the default $35
        self.cost_cap, cap_prob = C.manifest_cost_cap(self.manifest)
        if cap_prob:
            raise Stop(EXIT_FREEZE, f"freeze check failed: {cap_prob} in freeze manifest extra (design 8: "
                                    f"{C.CAP_MIN}..{C.CAP_MAX})")
        self.freeze_path = os.path.expanduser(a.freeze) if self.manifest is not None else None
        self.cost_cap_source = ('freeze extra cost_cap_usd' if self.manifest is not None and
                                'cost_cap_usd' in (self.manifest.get('extra') or {}) else 'default')

    def test_request_cmd(self, models):
        """The test_request.py command (design 3.8) for these models, with this campaign's folder, freeze,
        config and scene root as public paths, so the check is billed to and capped like the campaign."""
        seen = []
        for m in models:
            if m and m not in seen:
                seen.append(m)
        cmd = (f"python3 test_request.py --models {' '.join(seen)} --out {freeze.public_path(self.base)}"
               + (f" --freeze {freeze.public_path(self.freeze_path)}" if self.freeze_path else '')
               + f" --config {freeze.public_path(self.config_path)} --scene-root {freeze.public_path(self.scene_root)}")
        return cmd

    def rel(self, path):
        return os.path.relpath(path, self.base)

    def plan_for(self, row):
        scene = row['scene']
        if scene not in self._scenes:
            with open(os.path.join(self.scene_root, scene, 'scene.yaml')) as f:
                self._scenes[scene] = yaml.safe_load(f)
        llm = load_llm_profile(self.cfg, row['model']) if row['cond'] in C.LLM_CONDS else None
        plan = exp_plan.build_plan(self._scenes[scene], scene, int(row['n']), int(row['seed']),
                                   row['cond'], llm=llm)
        if plan['run_id'] != C.run_id_for(row):
            raise ValueError(f"plan run_id {plan['run_id']} != {C.run_id_for(row)}")
        return plan

    def check_freeze(self, block):
        probs = C.freeze_problems(self.manifest, self.fmap, run_order_path=self.run_order_path,
                                  used=C.used_runtime_files(self.config_path, self.scene_root))
        if probs:
            raise Stop(EXIT_FREEZE, f"freeze check failed before block {block}: " + '; '.join(probs))
        self.log(f"freeze OK before block {block}")

    def save(self):
        C.save_state(self.state_path, self.state)

    def stop_if_cost_cap(self, when):
        if self.state['cost_total'] >= self.cost_cap:
            raise Stop(EXIT_COST, f"cost cap reached {when}: cumulative ${self.state['cost_total']:.4f} "
                                  f">= ${self.cost_cap:.2f}; any further spending must be recorded as a "
                                  f"deviation first")

    def stamp(self, path, tag):
        new, i = f"{path}_{tag}{int(time.time())}", 0
        while os.path.exists(new):
            i += 1
            new = f"{path}_{tag}{int(time.time())}_{i}"
        return new

    def run(self):
        pm = C.finish_pending_move(self.state, self.base)
        if pm:
            self.log(f"finished a folder rename cut short by a crash: {pm['old']} -> {pm['new']}")
        added = C.reconcile_costs(self.state, self.base)
        if added:
            self.log(f"counted {len(added)} attempt folder(s) not in campaign_state.json: {added}")
        self.save()
        self.recover_cut_rows()
        todo = C.next_attempts(self.rows, self.attempts)
        for row, _k in todo:            # fail now, not on day 4, if a plan cannot be built
            self.plan_for(row)
        if todo:
            try:
                self.compute_run = load_compute_run()
            except ImportError as e:
                raise Stop(EXIT_USAGE, f"cannot import llm_orchestrator.metrics ({e}); source "
                                       f"~/drone_ws/install/setup.bash first")
        if any(r['cond'] in C.LLM_CONDS for r, _k in todo):
            self.key = read_key()
        self.log(f"{len(todo)} run(s) to go, cumulative cost ${self.state['cost_total']:.4f}, cost cap "
                 f"${self.cost_cap:.2f} ({self.cost_cap_source})")
        self.log(f"outage rule: pause {C.OUTAGE_WAIT_S:g} s after an outage cut, at most "
                 f"{C.MAX_OUTAGE_PAUSES} in a row; no-reply stops at {C.NO_REPLY_STREAK_STOP} across "
                 f"models and {C.MODEL_NO_REPLY_STOP} per model; counters start at 0")
        try:
            self.loop()
        finally:
            if self.vmcheck:
                self.vm_summary()

    def loop(self):
        verified = None
        while True:
            todo = [t for t in C.next_attempts(self.rows, self.attempts)
                    if t[0].get('model') not in self.smoke_capped]
            if not todo:
                break
            row, k = todo[0]
            self.stop_if_cost_cap('before the next run')
            if self.manifest is not None and row['block'] != verified:
                self.check_freeze(row['block'])
                verified = row['block']
            self.one(row, k)
        if self.smoke_capped:
            raise Stop(EXIT_PAUSE_CAP, f"smoke done for the other models; {', '.join(self.smoke_capped)} "
                                       "stopped by the outage pause cap and fail the smoke (design 10); if no "
                                       "model replied in that period, rerun the smoke later in a fresh --out folder "
                                       "(this folder keeps the cap rows, so smoke_check would fail the model again)")
        self.log(f"all runs done, cumulative cost ${self.state['cost_total']:.4f}")

    def one(self, row, k):
        rid = C.run_id_for(row)
        llm_run = row['cond'] in C.LLM_CONDS
        plan = self.plan_for(row)
        rundir = C.attempt_dir(self.base, rid, k)
        if os.path.exists(rundir):
            stale = self.stamp(rundir, 'stale')
            self.move(rundir, stale)
            self.log(f"kept unrecorded folder of an earlier cut attempt as {self.rel(stale)}")
        if self.rel(rundir) in self.state['runs']:      # counted folder that no longer exists
            C.rename_cost(self.state, self.rel(rundir), self.rel(rundir) + f'_gone{int(time.time())}')
        self.save()
        os.makedirs(rundir)
        with open(os.path.join(rundir, 'plan.json'), 'w') as f:
            json.dump(plan, f, indent=2)
        scene_dir = os.path.join(self.scene_root, row['scene'])
        started = now_iso()
        self.log(f"RUN block {row['block']} #{row['order']} {rid} attempt {k}")
        t0 = time.time()
        timed_out = execute(plan, rundir, scene_dir, self.settle, self.pw,
                            child_env(self.key if llm_run else None))
        wall = time.time() - t0

        ev, sl = os.path.join(rundir, 'events.csv'), os.path.join(rundir, 'swarm.log')
        raw_dir = os.path.join(rundir, 'raw_llm')
        try:
            mrow = C.compute_metrics(ev, self.cfg, C.planner_died(sl), self.compute_run)
            reason, retry = C.classify_attempt(ev, sl, timed_out, mrow)
        except C.MetricsError as e:
            cost = C.run_cost(raw_dir)
            C.add_cost(self.state, self.rel(rundir), cost)
            cut = self.cut(row, k, rundir, 'metrics_error', cost, started)
            self.log(f"  -> metrics error in {rid} attempt {k}: not recorded, folder kept as {self.rel(cut)}\n{e}")
            self.stop_if_key_found(cut)
            self.stop_if_cost_cap('after a cut run')
            raise Stop(EXIT_METRICS, "the metrics code failed on a log with a COMPLETE/ABORT row (see the "
                                     "traceback above); fix it, then rerun the same command") from e
        cost = C.attempt_cost(raw_dir, mrow)
        C.add_cost(self.state, self.rel(rundir), cost)
        self.save()
        terminal = (mrow or {}).get('terminal_event') or 'none'

        if reason == 'auth_error':
            cut = self.cut(row, k, rundir, 'auth_error', cost, started)
            self.log(f"  -> auth_error (HTTP 401/402/403) in {rid} attempt {k}: not recorded, folder kept "
                     f"as {self.rel(cut)}, cost ${cost:.4f}, cumulative ${self.state['cost_total']:.4f}")
            self.stop_if_key_found(cut)
            self.stop_if_cost_cap('after an auth_error run (the cut run will need a deviation)')
            raise Stop(EXIT_AUTH, "HTTP 401/402/403 from the LLM API (key or credit). Top up or fix the "
                                  "key, then rerun the same command; the cut run is rerun as attempt "
                                  f"{k}")

        if llm_run and self.manifest is not None:
            want = self.manifest['extra']['prompt_hash']
            found = C.prompt_hash_mismatch(ev, want)
            if found is not None:
                cut = self.cut(row, k, rundir, 'prompt_hash', cost, started)
                self.log(f"  -> prompt_hash {found} in {rid} attempt {k} differs from the frozen {want}: "
                         f"not recorded, folder kept as {self.rel(cut)}, cost ${cost:.4f}")
                self.stop_if_key_found(cut)
                self.stop_if_cost_cap('after a cut run')
                raise Stop(EXIT_FREEZE, "an LLM run used a prompt other than the frozen one; restore the "
                                        "frozen orchestrator, then rerun the same command; the cut run is "
                                        f"rerun as attempt {k}")

        llm_cut = C.llm_cut_reason(row['cond'], mrow, ev)
        if llm_cut in ('http4xx', 'unclassified'):
            cut = self.cut(row, k, rundir, llm_cut, cost, started)
            self.log(f"  -> {llm_cut} llm_error in {rid} attempt {k} (codes "
                     f"{C.llm_calls(os.path.join(cut, 'events.csv'))['http_codes'] or 'none'}): not recorded, "
                     f"folder kept as {self.rel(cut)}, cost ${cost:.4f}, cumulative "
                     f"${self.state['cost_total']:.4f}")
            self.stop_if_key_found(cut)
            self.stop_if_cost_cap('after a cut run')
            raise Stop(EXIT_HTTP4XX, "an LLM call failed with an HTTP 4xx other than 401/402/403/408/409/429, or "
                                     "with an error that cannot be classified (see the PROPOSAL rows of the cut "
                                     "folder). Check it; a fix that changes the request is a deviation; if the "
                                     "same 4xx recurs when rerun unchanged, apply rule (a)/(b) of design 3.8. "
                                     f"Rerun the same command; the cut run is rerun as attempt {k}")
        if llm_cut == 'outage':
            n = self.guard.on_outage_cut()
            cut = self.cut(row, k, rundir, 'outage', cost, started, wait_index=n)
            self.log(f"  -> outage in {rid} attempt {k}: outage cut {n} in a row (no reply, transient "
                     f"llm_errors only), not recorded, folder kept as {self.rel(cut)}, cost ${cost:.4f}, "
                     f"cumulative ${self.state['cost_total']:.4f}")
            self.stop_if_key_found(cut)
            self.stop_if_cost_cap('after an outage cut')
            if not self.guard.pause_allowed():
                msg = (f"outage pause cap: outage cut {n} in a row after {C.MAX_OUTAGE_PAUSES} pauses without a "
                       f"recorded Proposed/B2 reply in between")
                if self.smoke:
                    self.smoke_capped.append(row['model'])
                    # the campaign would stop here and its restart sets every counter to 0 (3.7); smoke
                    # goes on with the next model instead, so it starts from 0 the same way (design 10)
                    self.guard = C.OutageGuard()
                    self.log(f"  -> smoke: {row['model']} stopped by the outage pause cap ({msg}); it fails the "
                             f"smoke, the other models go on (design 10) with every counter reset to 0, as "
                             f"after a restart")
                    return
                raise Stop(EXIT_PAUSE_CAP, msg + ". Check the provider, then the model with "
                                                 f"`{self.test_request_cmd([row['model']])}` (design 3.8), then "
                                                 f"rerun the same command; the cut run is rerun as attempt {k}")
            self.log(f"  pausing {C.OUTAGE_WAIT_S:g} s (pause {n} of at most {C.MAX_OUTAGE_PAUSES} in a row); "
                     f"then {rid} is rerun as attempt {k}")
            pause(C.OUTAGE_WAIT_S)
            return
        state = C.reply_state(row['cond'], mrow)
        if self.guard.would_stop_streak(state):
            cut = self.cut(row, k, rundir, 'no_reply_streak', cost, started)
            members = self.guard.streak + [self.member(row, k, cut)]
            self.record_stop('no_reply_streak3', members, recorded_upto=len(self.guard.streak))
            names = ', '.join('{} attempt {}'.format(m['run_id'], m['attempt']) for m in members)
            self.log(f"  -> no reply in {rid} attempt {k}: no-reply streak of {C.NO_REPLY_STREAK_STOP} across "
                     f"models ({names}); this attempt is not recorded, folder kept as {self.rel(cut)}, "
                     f"cost ${cost:.4f}")
            self.stop_if_key_found(cut)
            self.stop_if_cost_cap('after a cut run')
            raise Stop(EXIT_STREAK, f"{C.NO_REPLY_STREAK_STOP} attempts in a row without an LLM reply. Check the "
                                    "models and providers, then every model of the streak with "
                                    f"`{self.test_request_cmd([m['model'] for m in members])}` (design 3.8), then "
                                    f"rerun the same command; the cut run is rerun as attempt {k}")

        final = C.is_final(retry, k)
        C.append_attempt(self.attempts, {
            'run_id': rid, 'block': row['block'], 'attempt': k, 'reason': reason, 'retry': int(retry),
            'final': int(final), 'cost': round(cost, 6), 'wall_s': round(wall, 1), 'terminal': terminal,
            'rundir': self.rel(rundir), 'started_at': started})
        self.log(f"  -> {reason} terminal={terminal} retry={int(retry)} final={int(final)} "
                 f"wall {wall:.1f} s cost ${cost:.4f} cumulative ${self.state['cost_total']:.4f}")
        hit = self.guard.on_recorded(row['cond'], row.get('model') or '', state,
                                     self.member(row, k, rundir))
        if hit:          # written before the key and cost checks, which may stop first (as the 3-streak)
            self.record_stop('model_no_reply6', hit, recorded_upto=len(hit))
        self.stop_if_key_found(rundir)
        self.stop_if_cost_cap('after the last run')
        if hit:
            raise Stop(EXIT_MODEL_STREAK, f"{row['model']}: {C.MODEL_NO_REPLY_STOP} recorded attempts of this model in "
                                          "a row without an LLM reply (they stay as data). Check the model's "
                                          f"provider with `{self.test_request_cmd([row['model']])}` (design 3.8), "
                                          "then rerun the same command")

    def member(self, row, k, folder):
        return {'run_id': C.run_id_for(row), 'block': row['block'], 'cond': row['cond'],
                'model': row.get('model') or '', 'attempt': k, 'dir': self.rel(folder)}

    def record_stop(self, rule, members, recorded_upto):
        at = now_iso()
        C.append_stops(self.stops, [{**m, 'stopped_at': at, 'rule': rule,
                                     'recorded': int(i < recorded_upto)} for i, m in enumerate(members)])

    def cut(self, row, k, rundir, reason, cost, started, wait_index=''):
        """Keep the folder of a cut attempt (its cost is already in the state), move its cost key
        with it and append its cut_attempts.csv row. Returns the new folder."""
        ended = now_iso()
        new = self.stamp(rundir, CUT_TAGS[reason])
        self.move(rundir, new)
        calls = C.llm_calls(os.path.join(new, 'events.csv'))
        C.append_cut(self.cuts, {
            'run_id': C.run_id_for(row), 'block': row['block'], 'cond': row['cond'], 'model': row.get('model') or '',
            'attempt': k, 'reason': reason, 'started_at': started, 'ended_at': ended,
            'n_proposals': calls['n_proposals'], 'n_llm_errors': calls['n_llm_errors'],
            'n_timeouts': calls['n_timeouts'], 'http_codes': calls['http_codes'], 'wait_index': wait_index,
            'cost': round(cost, 6), 'cut_dir': self.rel(new)})
        return new

    VM_FILES = ('events.csv', 'odom_rate.csv', 'mem.csv', 'relay.csv', 'relay_wp.csv')

    def vm_summary(self):
        """--vmcheck: one campaign.log line per run (last recorded attempt) for checking the VM."""
        last = {}
        for a in C.read_attempts(self.attempts):
            last[a['run_id']] = a
        ids = [C.run_id_for(r) for r in self.rows]
        self.log(f"vmcheck summary: {sum(1 for i in ids if i in last)} of {len(ids)} run(s) recorded")
        for rid in ids:
            a = last.get(rid)
            if a is None:
                self.log(f"vmcheck summary {rid}: not recorded")
                continue
            folder = os.path.join(self.base, a['rundir'])
            files = []
            for name in self.VM_FILES:
                p = os.path.join(folder, name)
                state = 'missing' if not os.path.isfile(p) else ('empty' if os.path.getsize(p) == 0 else 'ok')
                files.append(f"{name} {state}")
            self.log(f"vmcheck summary {rid}: {a['reason']} attempt {a['attempt']} elapsed {float(a['wall_s']):.1f} s "
                     f"cost ${float(a['cost'] or 0):.4f} | " + ', '.join(files))

    def recover_cut_rows(self):
        """Append the cut_attempts.csv row of every kept cut folder that has none (a crash between
        the cut and its row). Reason from the folder tag, counts from its events.csv, cost from the
        state; started_at, ended_at and wait_index are not known and stay empty."""
        reasons = {tag: reason for reason, tag in CUT_TAGS.items()}
        by_id = {C.run_id_for(r): r for r in self.rows}
        for rel, rid, k, tag in C.cut_folders_without_row(self.base, self.cuts, CUT_TAGS.values()):
            folder = os.path.join(self.base, rel)
            row = by_id.get(rid)
            plan = {}
            try:
                with open(os.path.join(folder, 'plan.json')) as f:
                    plan = json.load(f)
            except (OSError, ValueError):
                pass
            cond = row['cond'] if row else ('B1r' if plan.get('rerun') else plan.get('condition', ''))
            model = (row.get('model') or '') if row else ((plan.get('llm') or {}).get('slug') or '')
            calls = C.llm_calls(os.path.join(folder, 'events.csv'))
            C.append_cut(self.cuts, {
                'run_id': rid, 'block': row['block'] if row else '', 'cond': cond, 'model': model,
                'attempt': k, 'reason': reasons[tag], 'started_at': '', 'ended_at': '',
                'n_proposals': calls['n_proposals'], 'n_llm_errors': calls['n_llm_errors'],
                'n_timeouts': calls['n_timeouts'], 'http_codes': calls['http_codes'], 'wait_index': '',
                'cost': round(float(self.state['runs'].get(rel, 0.0)), 6), 'cut_dir': rel})
            self.log(f"recovered the cut_attempts.csv row of {rel} (lost in a crash; started_at, ended_at and "
                     f"wait_index unknown)")

    def move(self, src, dst):
        """Rename an attempt folder and its cost key; the intent is saved first, so a crash in
        between is finished on restart (finish_pending_move) and the cost is counted once."""
        old, new = self.rel(src), self.rel(dst)
        C.begin_move(self.state, old, new)
        self.save()
        os.rename(src, dst)
        C.rename_cost(self.state, old, new)
        C.end_move(self.state)
        self.save()

    def stop_if_key_found(self, folder):
        hits = C.scan_for_key(folder)
        if hits:
            raise Stop(EXIT_KEY, f"'sk-or' found in {len(hits)} file(s): {[self.rel(h) for h in hits]}. "
                                 "Remove it from these files and find how it was written before running on")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-order', help='frozen run_order.csv')
    ap.add_argument('--freeze', help='freeze.json (sha256 manifest + stop date)')
    ap.add_argument('--freeze-map', help='JSON {freeze key: path on this machine}')
    ap.add_argument('--blocks', nargs='+', type=int, help='block numbers to run (default: all)')
    ap.add_argument('--smoke', action='store_true',
                    help='seeds 901-902, factory_hitech, T15, Proposed, all --models; ignores run order and freeze')
    ap.add_argument('--vmcheck', action='store_true',
                    help='VM check: 1 B1 + 1 Proposed run, factory_hitech, seed 999, T15, not analysed; '
                         'ignores run order and freeze')
    ap.add_argument('--models', nargs='+', default=None,
                    help='models for --smoke (default: all 7) or --vmcheck (first one; default claude-sonnet-4.6)')
    ap.add_argument('--out', default=os.path.join(WS, 'stage6_runs'))
    ap.add_argument('--scene-root', default=os.path.join(WS, 'scenes'))
    ap.add_argument('--config', default=os.path.join(WS, 'src', 'llm_orchestrator', 'config', 'stage5.yaml'))
    ap.add_argument('--settle', type=float, default=25.0, help='seconds between swarm launch and orchestrator')
    a = ap.parse_args(argv)
    if a.vmcheck:
        clash = [o for o, v in (('--smoke', a.smoke), ('--run-order', a.run_order), ('--freeze', a.freeze),
                                ('--freeze-map', a.freeze_map), ('--blocks', a.blocks)) if v]
        if clash:
            ap.error(f"--vmcheck cannot be combined with {', '.join(clash)}")
        a.models = a.models or [C.VMCHECK_MODEL]
        return a
    a.models = a.models or list(RO.DEFAULT_MODELS)
    if not a.smoke:
        missing = [o for o, v in (('--run-order', a.run_order), ('--freeze', a.freeze),
                                  ('--freeze-map', a.freeze_map)) if not v]
        if missing:
            ap.error(f"{', '.join(missing)} required unless --smoke")
    return a


def campaign_rows(a):
    if a.vmcheck:
        return C.vmcheck_rows(a.models)
    if a.smoke:
        return C.smoke_rows(a.models)
    rows = C.read_run_order(os.path.expanduser(a.run_order))
    blocks = a.blocks if a.blocks else sorted({r['block'] for r in rows})
    unknown = sorted(set(blocks) - {r['block'] for r in rows})
    if unknown:
        raise Stop(EXIT_USAGE, f"blocks {unknown} not in the run order")
    return C.select_blocks(rows, blocks)


def _sigterm(_signo, _frame):
    raise KeyboardInterrupt


def main(argv=None) -> int:
    a = parse_args(argv)
    out = os.path.expanduser(a.out)
    base = os.path.join(out, 'smoke') if a.smoke else (os.path.join(out, 'vmcheck') if a.vmcheck else out)
    os.makedirs(base, exist_ok=True)
    log = Log(base)
    old_term = signal.signal(signal.SIGTERM, _sigterm)
    try:
        rows = campaign_rows(a)
        mode = 'smoke' if a.smoke else ('vmcheck' if a.vmcheck else 'campaign')
        log(f"start {mode}: {len(rows)} run(s) selected, "
            f"out {freeze.public_path(base)}")
        Campaign(a, base, rows, log).run()
    except Stop as s:
        log(f"STOP ({s.code}): {s}")
        return s.code
    except ValueError as e:          # inconsistent attempts.csv, unknown model, bad plan
        log(f"STOP ({EXIT_USAGE}): {e}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        log("stopped by Ctrl+C/SIGTERM (sim torn down); rerun the same command to continue")
        return EXIT_INT
    finally:
        signal.signal(signal.SIGTERM, old_term)
    return 0


if __name__ == '__main__':
    sys.exit(main())
