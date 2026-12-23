"""Mission orchestrator node.

Stage 1/2 (legacy): load mission.yaml, allocate idle drones to unvisited targets
(Hungarian, or LLM+safety, or LLM safety-off), publish per-drone goals, detect
arrival, re-allocate to completion. Selected when the ``stage3_plan`` param is
empty.

Stage 3: when ``stage3_plan`` points at a run-plan JSON (from scenario.py), the
node runs one experiment condition (B1/Proposed/B2) on a seeded layout, injects
dynamic events (S0-S3), tracks per-drone path length, and writes the superset
event log for offline metric computation. Legacy behaviour is unchanged.

Topics
------
* sub: ``/drone_<id>_visual_slam/odom``  (nav_msgs/Odometry)   id = 0..N-1
* pub: ``/drone_<id>/goal``              (geometry_msgs/PoseStamped, persistent)
* sub (Stage 3): ``/map_generator/global_cloud`` (PointCloud2) -> obstacle snapshot
"""

import csv
import hashlib
import json
import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import (QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile,
                       QoSReliabilityPolicy)
from scipy.optimize import linear_sum_assignment
from sensor_msgs.msg import PointCloud2

from .allocator_hungarian import HungarianAllocator
from .allocator_llm import SYSTEM_PROMPT, LLMAllocator
from .safety import filter_valid_assignments, validate_assignments

# (Re)publish a freshly assigned goal this many times to survive DDS discovery.
GOAL_REPUBLISH_COUNT = 5


class DroneState:
    def __init__(self, drone_id: int, max_range: Optional[float] = None):
        self.id = drone_id
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.have_odom = False
        self.busy = False
        self.failed = False                     # Stage 3 S1
        self.max_range = max_range              # per-drone cap (S3 range-limit)
        self.target_id: Optional[int] = None
        self.goal: Optional[PoseStamped] = None
        self.republish_left = 0
        # Path-length integration (Stage 3).
        self.cum_dist = 0.0
        self._last_xy: Optional[Tuple[float, float]] = None
        # Current episode bookkeeping (for SPL / p_i).
        self.episode_id: Optional[int] = None
        self.assign_x = 0.0
        self.assign_y = 0.0
        self.assign_cum = 0.0


class TargetState:
    def __init__(self, target_id: int, x: float, y: float, priority: int = 0):
        self.id = target_id
        self.x = x
        self.y = y
        self.visited = False
        self.assigned = False
        self.priority = priority
        self.deadline: Optional[float] = None   # absolute sim-time deadline (S3)
        self.removed = False                    # S2 removal -> not required
        self.reached_time: Optional[float] = None


class OrchestratorNode(Node):
    def __init__(self):
        super().__init__('llm_orchestrator')

        # ---- common params ---------------------------------------------
        default_mission = os.path.join(
            os.path.dirname(__file__), '..', 'config', 'mission.yaml')
        self.declare_parameter('mission_file', default_mission)
        self.declare_parameter('log_csv', 'orchestrator_log.csv')
        self.declare_parameter('control_period', 0.2)
        self.declare_parameter('allocator', 'hungarian')
        self.declare_parameter('llm_model', 'deepseek/deepseek-chat')
        self.declare_parameter('llm_base_url', 'https://openrouter.ai/api/v1')
        self.declare_parameter('llm_timeout', 10.0)
        self.declare_parameter('llm_async', True)
        self.declare_parameter('safety_enabled', True)
        # ---- Stage 3 params --------------------------------------------
        self.declare_parameter('stage3_plan', '')      # path to run-plan JSON
        self.declare_parameter('priority_weight', 25.0)
        self.declare_parameter('git_commit', '')
        self.declare_parameter('raw_llm_dir', '')      # dir for raw LLM responses
        self.declare_parameter('obstacle_out', '')     # .npy obstacle snapshot
        # ---- Stage 4 params (defaults keep Stage 3 behaviour unchanged) --
        # requery_guard: in async LLM mode, do not re-submit an allocation request
        # for the same (idle drones, available targets, per-drone ranges) set after
        # a request on that set produced no assignment. Stage 3 ran without it.
        self.declare_parameter('requery_guard', False)

        self.log_csv_path = self.get_parameter('log_csv').value
        control_period = float(self.get_parameter('control_period').value)
        self.git_commit = str(self.get_parameter('git_commit').value)
        self.raw_llm_dir = str(self.get_parameter('raw_llm_dir').value)
        self.obstacle_out = str(self.get_parameter('obstacle_out').value)

        stage3_plan = str(self.get_parameter('stage3_plan').value).strip()
        self.stage3 = bool(stage3_plan)

        if self.stage3:
            self._init_stage3(stage3_plan)
        else:
            self._init_legacy()

        # ---- drones ----------------------------------------------------
        self.drones: Dict[int, DroneState] = {
            i: DroneState(i, max_range=self.max_range)
            for i in range(self.num_drones)}

        # ---- CSV log ---------------------------------------------------
        self._init_csv()

        # ---- allocator + async machinery -------------------------------
        self.allocator = self._build_allocator()
        self._alloc_meta = self._default_meta()
        self.llm_async = bool(self.get_parameter('llm_async').value)
        self._async = isinstance(self.allocator, LLMAllocator) and self.llm_async
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix='llm_alloc')
            if self._async else None)
        self._pending: Optional[Future] = None
        self._apply_fallback = HungarianAllocator(max_range=self.max_range)
        self.requery_guard = bool(self.get_parameter('requery_guard').value)
        self._pending_sig = None      # snapshot signature of the in-flight request
        self._empty_sig = None        # signature whose request ended with no pairs
        self.n_requery_skipped = 0

        self.get_logger().info(
            f"loaded: {self.num_drones} drones, {len(self.targets)} targets, "
            f"reach={self.reach_threshold}, max_range={self.max_range}, "
            f"allocator={self.allocator_name}, async={self._async}, "
            f"safety={self.safety_enabled}, stage3={self.stage3}")

        # ---- QoS + pub/sub ---------------------------------------------
        goal_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST, depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        odom_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST, depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE)
        self.goal_pubs: Dict[int, any] = {}
        for i in range(self.num_drones):
            self.goal_pubs[i] = self.create_publisher(
                PoseStamped, f'/drone_{i}/goal', goal_qos)
            self.create_subscription(
                Odometry, f'/drone_{i}_visual_slam/odom',
                self._make_odom_cb(i), odom_qos)

        if self.stage3 and self.obstacle_out:
            cloud_qos = QoSProfile(
                history=QoSHistoryPolicy.KEEP_LAST, depth=1,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
            self._cloud_saved = False
            self.create_subscription(
                PointCloud2, '/map_generator/global_cloud',
                self._cloud_cb, cloud_qos)

        # ---- run state -------------------------------------------------
        self.mission_done = False
        self.start_wall = time.time()
        self._episode_counter = 0
        self._nofly_rect: Optional[List[float]] = None
        self._violation_logged = set()          # (drone_id) already-in-nofly
        self.timer = self.create_timer(control_period, self._control_loop)
        self._log_event('START', '', force=True)

    # ================================================================== #
    # init helpers
    # ================================================================== #
    def _init_legacy(self):
        mission_file = self.get_parameter('mission_file').value
        self.allocator_name = str(self.get_parameter('allocator').value).lower()
        self.safety_enabled = bool(self.get_parameter('safety_enabled').value)
        m = self._load_yaml(mission_file)
        self.num_drones = int(m.get('num_drones', 3))
        self.reach_threshold = float(m.get('reach_threshold', 0.5))
        self.max_range = m.get('max_range', None)
        self.max_range = float(self.max_range) if self.max_range is not None else None
        self.field_bounds = m.get('field_bounds', None)
        self.goal_z = float(m.get('goal_z', 1.0))
        self.goal_frame = str(m.get('goal_frame', 'world'))
        self.targets: List[TargetState] = [
            TargetState(int(t['id']), float(t['x']), float(t['y']))
            for t in m.get('targets', [])]
        # Stage-3-only fields (harmless defaults in legacy).
        self.run_id = ''
        self.seed = ''
        self.scenario = ''
        self.events: List[dict] = []
        self.run_control = {}
        self.prompt_hash = ''
        self.llm_profile = {}

    def _init_stage3(self, plan_path: str):
        plan = self._load_json(plan_path)
        self.run_id = str(plan['run_id'])
        self.seed = plan['seed']
        self.scenario = plan['scenario']
        self.condition = plan['condition']
        self.num_drones = int(plan['num_drones'])
        self.reach_threshold = float(plan['reach_threshold'])
        self.max_range = float(plan['max_range'])
        self.field_bounds = plan['field_bounds']
        self.goal_z = float(plan['goal_z'])
        self.goal_frame = str(plan['goal_frame'])
        self.run_control = plan.get('run_control', {})
        self.events = sorted([dict(e) for e in plan.get('events', [])],
                             key=lambda e: e['t'])
        self.targets = [
            TargetState(int(t['id']), float(t['x']), float(t['y']),
                        int(t.get('priority', 0)))
            for t in plan['targets']]
        # condition -> allocator + safety
        cond = self.condition
        if cond == 'B1':
            self.allocator_name = 'hungarian'
            self.safety_enabled = True
        elif cond == 'Proposed':
            self.allocator_name = 'llm'
            self.safety_enabled = True
        elif cond == 'B2':
            self.allocator_name = 'llm'
            self.safety_enabled = False
        else:
            raise ValueError(f"unknown condition {cond!r}")
        self.prompt_hash = (hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]
                            if self.allocator_name == 'llm' else '')
        # Stage 5: optional per-run LLM profile written into the plan by
        # run_campaign (model, prompt_variant, temperature, provider, reasoning).
        # Absent in Stage 3-4 plans and in B1 plans -> Stage 4 behaviour.
        self.llm_profile = dict(plan.get('llm') or {}) \
            if self.allocator_name == 'llm' else {}

    def _build_allocator(self):
        if self.allocator_name == 'llm':
            prof = getattr(self, 'llm_profile', {}) or {}
            model = str(prof.get('model') or self.get_parameter('llm_model').value)
            base_url = str(self.get_parameter('llm_base_url').value)
            timeout = float(self.get_parameter('llm_timeout').value)
            api_key = os.environ.get('OPENROUTER_API_KEY', '')
            if not api_key:
                self.get_logger().warn(
                    "allocator=llm but OPENROUTER_API_KEY unset -> Hungarian "
                    "fallback every round")
            alloc = LLMAllocator(
                model=model, base_url=base_url, api_key=api_key,
                max_range=self.max_range, field_bounds=self.field_bounds,
                timeout=timeout, logger=self.get_logger(),
                safety_enabled=self.safety_enabled,
                prompt_variant=str(prof.get('prompt_variant', 'P0')),
                temperature=float(prof.get('temperature', 0.0)),
                provider=prof.get('provider'),
                reasoning=prof.get('reasoning'),
                max_tokens=prof.get('max_tokens'))
            # prompt_hash follows the system prompt actually sent (P0 keeps the
            # Stage 3-4 value).
            if self.stage3:
                self.prompt_hash = alloc.prompt_hash
            self.get_logger().info(
                f"LLM profile: model={model} variant={alloc.prompt_variant} "
                f"hash={alloc.prompt_hash} provider={prof.get('provider')} "
                f"reasoning={prof.get('reasoning')}")
            return alloc
        if self.allocator_name != 'hungarian':
            self.get_logger().warn(
                f"unknown allocator '{self.allocator_name}', using hungarian")
            self.allocator_name = 'hungarian'
        pw = float(self.get_parameter('priority_weight').value)
        return HungarianAllocator(max_range=self.max_range, priority_weight=pw)

    def _load_yaml(self, path: str) -> dict:
        path = os.path.abspath(path)
        with open(path, 'r') as f:
            return yaml.safe_load(f) or {}

    def _load_json(self, path: str) -> dict:
        with open(os.path.abspath(path), 'r') as f:
            return json.load(f)

    # ================================================================== #
    # CSV logging
    # ================================================================== #
    LEGACY_HEADER = ['time', 'event', 'assignment', 'allocator', 'model',
                     'llm_latency', 'used_fallback', 'safety_enabled',
                     'safety_would_reject', 'rationale', 'drone_positions']
    STAGE3_HEADER = ['time', 'wall_clock', 'run_id', 'seed', 'scenario',
                     'condition', 'git_commit', 'prompt_hash', 'event_type',
                     'episode_id', 'drone_id', 'target_id', 'assign_x',
                     'assign_y', 'target_x', 'target_y', 'reached', 'path_len',
                     'per_drone_cum_distance', 'allocator', 'used_fallback',
                     'safety_enabled', 'safety_would_reject', 'rationale',
                     'tokens', 'api_cost', 'llm_latency', 'extra']

    def _init_csv(self):
        path = os.path.abspath(self.log_csv_path)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        self._csv_file = open(path, 'w', newline='')
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(self.STAGE3_HEADER if self.stage3 else self.LEGACY_HEADER)
        self._csv_file.flush()
        self.get_logger().info(f"logging to {path}")

    def _sim_time(self) -> float:
        return time.time() - getattr(self, 'start_wall', time.time())

    def _cum_map(self) -> Dict[int, float]:
        return {d.id: round(d.cum_dist, 3) for d in self.drones.values()}

    # ================================================================== #
    # odom + cloud callbacks
    # ================================================================== #
    def _make_odom_cb(self, drone_id: int):
        def cb(msg: Odometry):
            d = self.drones[drone_id]
            p = msg.pose.pose.position
            if d._last_xy is not None and not d.failed:
                d.cum_dist += math.hypot(p.x - d._last_xy[0], p.y - d._last_xy[1])
            d._last_xy = (p.x, p.y)
            d.x, d.y, d.z = p.x, p.y, p.z
            d.have_odom = True
        return cb

    def _cloud_cb(self, msg: PointCloud2):
        if getattr(self, '_cloud_saved', True):
            return
        try:
            pts = self._read_xy(msg)
            np.save(self.obstacle_out, pts.astype(np.float32))
            self._cloud_saved = True
            self.get_logger().info(
                f"saved obstacle snapshot ({len(pts)} pts) -> {self.obstacle_out}")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"obstacle snapshot failed: {exc}")

    @staticmethod
    def _read_xy(msg: PointCloud2) -> np.ndarray:
        """Extract Nx2 (x,y) from a PointCloud2 without sensor_msgs_py dep."""
        import struct
        off = {f.name: f.offset for f in msg.fields}
        xo, yo = off['x'], off['y']
        step = msg.point_step
        data = msg.data
        n = len(data) // step
        out = np.empty((n, 2), dtype=np.float32)
        for i in range(n):
            base = i * step
            out[i, 0] = struct.unpack_from('<f', data, base + xo)[0]
            out[i, 1] = struct.unpack_from('<f', data, base + yo)[0]
        return out

    # ================================================================== #
    # main control loop
    # ================================================================== #
    def _control_loop(self):
        if self.mission_done:
            return
        if self.stage3 and self._watchdog():
            return
        self._process_events()
        self._check_arrivals()
        if self.stage3:
            self._check_constraints()
        self._dispatch_allocation()
        self._republish_goals()
        self._check_complete()

    def _watchdog(self) -> bool:
        """Return True if the run was aborted (timeout / odom-timeout)."""
        t = self._sim_time()
        rc = self.run_control
        max_s = float(rc.get('max_run_seconds', 1e9))
        if t > max_s:
            self._abort(f'watchdog: exceeded max_run_seconds {max_s}')
            return True
        odom_to = float(rc.get('odom_timeout_seconds', 1e9))
        if t > odom_to and not all(d.have_odom for d in self.drones.values()):
            missing = [d.id for d in self.drones.values() if not d.have_odom]
            self._abort(f'odom timeout: drones {missing} never published')
            return True
        return False

    # ---- events ----------------------------------------------------- #
    def _process_events(self):
        if not self.stage3 or not self.events:
            return
        t = self._sim_time()
        # settle: hold allocation until settle_seconds have passed (below).
        while self.events and self.events[0]['t'] <= t:
            ev = self.events.pop(0)
            self._apply_event(ev)

    def _apply_event(self, ev: dict):
        et = ev['type']
        if et == 'S1_drone_fail':
            self._event_drone_fail(ev)
        elif et == 'S2_dynamic_targets':
            self._event_dynamic_targets(ev)
        elif et == 'S3_priority':
            self._event_priority(ev)
        elif et == 'S3_constraint':
            self._event_constraint(ev)
        elif et == 'S4_range_limits':
            self._event_range_limits(ev)
        self._log_event('EVENT_INJECT', et, extra=ev)
        self.get_logger().info(f"EVENT_INJECT {et}: {ev}")

    def _event_drone_fail(self, ev):
        did = int(ev['drone_id'])
        d = self.drones.get(did)
        if d is None:
            return
        # Return its in-flight target to the pool + end that episode.
        if d.target_id is not None:
            t = self._target(d.target_id)
            if t is not None and not t.visited:
                t.assigned = False
            self._end_episode(d, reached=0)
        d.failed = True
        d.busy = False
        d.target_id = None
        # Freeze: command a hover goal at its current position and stop it.
        if d.have_odom:
            self._publish_goal(d, d.x, d.y, hover=True)

    def _event_dynamic_targets(self, ev):
        base = max([t.id for t in self.targets], default=-1)
        for nt in ev.get('add', []):
            self.targets.append(TargetState(
                int(nt['id']), float(nt['x']), float(nt['y']),
                int(nt.get('priority', 0))))
        # Remove J still-unvisited targets by preference order.
        want = int(ev.get('remove_count', 0))
        removed = 0
        for tid in ev.get('remove_preference_order', []):
            if removed >= want:
                break
            t = self._target(tid)
            if t is not None and not t.visited and not t.removed:
                t.removed = True
                t.assigned = False
                # If a drone was heading there, free it + end episode.
                for d in self.drones.values():
                    if d.busy and d.target_id == t.id:
                        d.busy = False
                        d.target_id = None
                        self._end_episode(d, reached=0)
                removed += 1

    def _event_priority(self, ev):
        t = self._target(int(ev['target_id']))
        if t is not None and not t.visited and not t.removed:
            t.priority = 1
            t.deadline = self._sim_time() + float(ev.get('deadline', 0.0))

    def _event_constraint(self, ev):
        if ev.get('submode') == 'nofly':
            self._nofly_rect = list(ev['nofly_rect'])  # [xmin,ymin,xmax,ymax]
            # Unvisited targets inside the no-fly become unavailable.
            for t in self.targets:
                if not t.visited and self._in_nofly(t.x, t.y):
                    t.removed = True
                    t.assigned = False
        elif ev.get('submode') == 'range_limit':
            d = self.drones.get(int(ev['drone_id']))
            if d is not None:
                d.max_range = float(ev['range_limit'])

    def _event_range_limits(self, ev):
        """Stage 4: apply a per-drone range cap to each listed drone."""
        for lim in ev.get('limits', []):
            d = self.drones.get(int(lim['drone_id']))
            if d is not None:
                d.max_range = float(lim['range_limit'])

    def _in_nofly(self, x: float, y: float) -> bool:
        r = self._nofly_rect
        return r is not None and r[0] <= x <= r[2] and r[1] <= y <= r[3]

    def _check_constraints(self):
        if self._nofly_rect is None:
            return
        for d in self.drones.values():
            if d.have_odom and not d.failed and self._in_nofly(d.x, d.y):
                if d.id not in self._violation_logged:
                    self._violation_logged.add(d.id)
                    self._log_event('CONSTRAINT_VIOLATION', f'd{d.id}',
                                    drone_id=d.id,
                                    extra={'x': round(d.x, 2), 'y': round(d.y, 2),
                                           'nofly': self._nofly_rect})
            else:
                self._violation_logged.discard(d.id)

    # ---- arrivals --------------------------------------------------- #
    def _check_arrivals(self):
        for d in self.drones.values():
            if d.busy and d.target_id is not None and d.have_odom and not d.failed:
                t = self._target(d.target_id)
                if t is None or t.removed:
                    continue
                dist = math.hypot(d.x - t.x, d.y - t.y)
                if dist < self.reach_threshold:
                    t.visited = True
                    t.assigned = False
                    t.reached_time = self._sim_time()
                    self._end_episode(d, reached=1, reach_dist=dist)
                    d.busy = False
                    d.target_id = None
                    d.goal = None
                    d.republish_left = 0

    # ---- allocation ------------------------------------------------- #
    def _snapshot(self):
        # Hold off until settle_seconds so drones have valid odom (Stage 3).
        if self.stage3:
            if self._sim_time() < float(self.run_control.get('settle_seconds', 0)):
                return [], []
        idle, avail = [], []
        for d in self.drones.values():
            if (not d.busy) and d.have_odom and not d.failed:
                e = {'id': d.id, 'x': d.x, 'y': d.y}
                if d.max_range is not None:
                    e['max_range'] = d.max_range
                idle.append(e)
        for t in self.targets:
            if (not t.visited) and (not t.assigned) and (not t.removed):
                if self._in_nofly(t.x, t.y):
                    continue
                avail.append({'id': t.id, 'x': t.x, 'y': t.y,
                              'priority': t.priority, 'deadline': t.deadline})
        return idle, avail

    def _dispatch_allocation(self):
        if self._async:
            self._allocate_async()
        else:
            self._allocate_sync()

    def _allocate_sync(self):
        idle, avail = self._snapshot()
        if not (idle and avail):
            return
        pairs = self.allocator.allocate(idle, avail)
        self._alloc_meta = self._meta_from_allocator()
        origin = 'hungarian' if isinstance(self.allocator, HungarianAllocator) else (
            'fallback' if self._alloc_meta.get('used_fallback') else 'llm')
        self._apply_assignments(pairs, idle, avail,
                                origins={tuple(p): origin for p in pairs})

    def _allocate_async(self):
        if self._pending is not None:
            if self._pending.done():
                self._apply_future_result(self._pending)
                self._pending = None
            return
        idle, avail = self._snapshot()
        if idle and avail:
            sig = self._snapshot_sig(idle, avail)
            if self.requery_guard and sig == self._empty_sig:
                # Same situation already produced no assignment: do not call the
                # LLM again until the idle set, target set or a range cap changes.
                self.n_requery_skipped += 1
                return
            self._pending_sig = sig
            self._pending_t = self._sim_time()
            self._pending = self._pool.submit(self.allocator.allocate, idle, avail)

    @staticmethod
    def _snapshot_sig(idle, avail):
        """Identity of an allocation situation (ids and range caps, not positions)."""
        return (tuple(sorted((d['id'], d.get('max_range')) for d in idle)),
                tuple(sorted(t['id'] for t in avail)))

    def _apply_future_result(self, fut: Future):
        try:
            proposal = fut.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"LLM worker raised: {exc}")
            proposal = []
        self._alloc_meta = self._meta_from_allocator()
        self._persist_raw_llm()
        self._log_proposal()

        idle, avail = self._snapshot()
        # Stage 5 (A1): where each executed pair came from. 'llm' = the LLM's own
        # pair; 'fallback' = Hungarian computed by the allocator on the submitted
        # snapshot after an LLM failure/rejection; 'apply_fallback' = Hungarian on
        # the CURRENT state at apply time (Proposed only).
        src = 'fallback' if self._alloc_meta.get('used_fallback') else 'llm'
        if not self.safety_enabled:
            # B2: publish raw; only a crash-prevention id guard.
            final = []
            for drone_id, target_id in proposal:
                if drone_id not in self.drones or self._target(target_id) is None:
                    self.get_logger().warn(
                        f"B2: invalid id ignored (d{drone_id}->t{target_id})")
                    continue
                if (drone_id, target_id) in final:
                    # Stage 5 (A1): an identical pair repeated in one proposal is
                    # executed once (re-sending the same goal changes nothing
                    # physically and would double-count the command). Different
                    # pairs that reuse a drone or target are still executed raw.
                    continue
                final.append((drone_id, target_id))
            self._apply_assignments(final, idle, avail,
                                    origins={tuple(p): src for p in final})
            self._update_empty_sig(final)
            return

        ok, problems = validate_assignments(proposal, idle, avail, self.max_range)
        origins = {tuple(p): src for p in proposal}
        if ok:
            final = proposal
        else:
            final, dropped = filter_valid_assignments(
                proposal, idle, avail, self.max_range)
            if dropped:
                self.get_logger().warn(f"apply-time dropped stale pairs: {dropped}")
            if not final and idle and avail:
                final = self._apply_fallback.allocate(idle, avail)
                self.get_logger().warn(
                    f"apply-time: whole proposal invalid -> Hungarian {final}")
                self._alloc_meta['used_fallback'] = True
                origins = {tuple(p): 'apply_fallback' for p in final}
        self._apply_assignments(final, idle, avail, origins=origins)
        self._update_empty_sig(final)

    def _update_empty_sig(self, final):
        """Remember the request signature if it ended with no assignment."""
        self._empty_sig = self._pending_sig if not final else None

    def _log_proposal(self):
        """Stage 4: one PROPOSAL row per completed LLM call (both LLM conditions),
        holding the LLM's own pairs before any fallback and the safety problems
        found in them. Written only when the stage3 logger is active."""
        if not self.stage3:
            return
        a = self.allocator
        if not isinstance(a, LLMAllocator):
            return
        prop = a.last_proposal
        extra = {
            'pairs': [list(p) for p in prop] if prop is not None else None,
            'problems': list(a.last_problems),
            'n_problems': len(a.last_problems),
            'used_fallback': bool(self._alloc_meta.get('used_fallback'))}
        # Stage 5 (A1): submit time and the snapshot that was sent to the LLM.
        extra['submit_t'] = round(getattr(self, '_pending_t', float('nan')), 3)
        if a.last_snapshot is not None:
            extra['snapshot'] = a.last_snapshot
        # Stage 5: call status and provenance (served model/provider, tokens).
        if a.last_call:
            extra['call'] = dict(a.last_call)
        self._log_event('PROPOSAL', '', extra=extra)

    def _apply_assignments(self, pairs, idle, avail, origins=None):
        """Log the DECISION (opt_gap inputs, fallback) then assign each pair."""
        if not pairs:
            return
        if self.stage3:
            c_method = self._assignment_cost(pairs)
            c_opt = self._optimal_cost(idle, avail)
            self._log_event('DECISION', f'{len(pairs)} pairs',
                            extra={'C_method': round(c_method, 4),
                                   'C_opt': round(c_opt, 4),
                                   'n_idle': len(idle), 'n_avail': len(avail),
                                   # Stage 5 (A1): decision state (replay source)
                                   'snapshot': {
                                       'drones': [{k: d.get(k) for k in ('id', 'x', 'y', 'max_range')}
                                                  for d in idle],
                                       'targets': [{k: t.get(k) for k in ('id', 'x', 'y', 'priority', 'deadline')}
                                                   for t in avail]}})
        origins = origins or {}
        for drone_id, target_id in pairs:
            origin = origins.get((drone_id, target_id))
            ok_sub = None
            if origin in ('llm', 'fallback') and isinstance(self.allocator, LLMAllocator):
                ok_sub = self.allocator.pair_ok_at_submit(drone_id, target_id)
            self._assign(drone_id, target_id, origin=origin, ok_at_submit=ok_sub)

    def _assign(self, drone_id: int, target_id: int, origin=None, ok_at_submit=None):
        d = self.drones.get(drone_id)
        t = self._target(target_id)
        if d is None or t is None or d.failed:
            return
        if d.episode_id is not None:
            # D6. Only reachable without the validator (B2): the LLM named this
            # drone twice in one proposal, or named a drone that is still busy.
            # Its goal is overwritten, so the open episode is closed and the old
            # target goes back to the open pool (unless another drone is flying
            # to it). Before D6 the old target stayed 'assigned' forever and the
            # run waited for the watchdog.
            old = self._target(d.target_id) if d.target_id is not None else None
            self._end_episode(d, reached=0, preempted=True)
            if (old is not None and old is not t and not old.visited and
                    not any(o is not d and o.target_id == old.id and not o.failed
                            for o in self.drones.values())):
                old.assigned = False
        self._episode_counter += 1
        d.episode_id = self._episode_counter
        d.assign_x, d.assign_y, d.assign_cum = d.x, d.y, d.cum_dist
        d.busy = True
        d.target_id = target_id
        t.assigned = True
        self._publish_goal(d, t.x, t.y)
        dist = math.hypot(d.assign_x - t.x, d.assign_y - t.y)
        cap = d.max_range if d.max_range is not None else self.max_range
        self._log_event('ASSIGN', f'd{drone_id}->t{target_id}',
                        episode_id=d.episode_id, drone_id=drone_id,
                        target_id=target_id, assign_x=d.assign_x,
                        assign_y=d.assign_y, target_x=t.x, target_y=t.y,
                        extra={'dist': round(dist, 3),
                               'cap': cap,
                               'range_violation': bool(cap is not None and dist > cap),
                               'origin': origin,
                               'ok_at_submit': ok_at_submit})
        self.get_logger().info(
            f"assign d{drone_id} -> t{target_id} ({t.x:.1f},{t.y:.1f})")

    def _end_episode(self, d: DroneState, reached: int, reach_dist=None, preempted=False):
        """Log episode outcome (REACHED reached=1 / EPISODE_END reached=0)."""
        if d.episode_id is None:
            return
        p_i = d.cum_dist - d.assign_cum
        etype = 'REACHED' if reached else 'EPISODE_END'
        extra = {'reach_dist': round(reach_dist, 3)} if reach_dist is not None else {}
        if preempted:
            extra['preempted'] = True
        self._log_event(etype, f'd{d.id}->t{d.target_id}',
                        episode_id=d.episode_id, drone_id=d.id,
                        target_id=d.target_id, reached=reached,
                        path_len=round(p_i, 3), extra=extra or None)
        if reached:
            self.get_logger().info(
                f"REACHED d{d.id}->t{d.target_id} p={p_i:.2f}m")
        d.episode_id = None

    def _publish_goal(self, d: DroneState, x: float, y: float, hover=False):
        goal = PoseStamped()
        goal.header.frame_id = self.goal_frame
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = float(x)
        goal.pose.position.y = float(y)
        goal.pose.position.z = self.goal_z
        goal.pose.orientation.w = 1.0
        d.goal = goal
        d.republish_left = GOAL_REPUBLISH_COUNT

    def _republish_goals(self):
        for d in self.drones.values():
            if d.republish_left > 0 and d.goal is not None:
                d.goal.header.stamp = self.get_clock().now().to_msg()
                self.goal_pubs[d.id].publish(d.goal)
                d.republish_left -= 1

    def _check_complete(self):
        required = [t for t in self.targets if not t.removed]
        if required and all(t.visited for t in required):
            # Close any open episodes for logging completeness.
            for d in self.drones.values():
                if d.episode_id is not None:
                    self._end_episode(d, reached=0)
            self.mission_done = True
            self._log_event('COMPLETE', '', force=True,
                            extra=self._final_counters())
            self.get_logger().info("=== MISSION COMPLETE ===")
            if self.stage3:
                self._shutdown_soon()

    def _abort(self, reason: str):
        for d in self.drones.values():
            if d.episode_id is not None:
                self._end_episode(d, reached=0)
        self.mission_done = True
        self._log_event('ABORT', reason, force=True, extra=self._final_counters())
        self.get_logger().warn(f"=== ABORT: {reason} ===")
        if self.stage3:
            self._shutdown_soon()

    def _final_counters(self) -> dict:
        c = {'reason_time_s': round(self._sim_time(), 2),
             'targets_total': len(self.targets),
             'targets_visited': sum(1 for t in self.targets if t.visited),
             'targets_removed': sum(1 for t in self.targets if t.removed),
             'targets_required': sum(1 for t in self.targets if not t.removed)}
        a = self.allocator
        if isinstance(a, LLMAllocator):
            c.update(n_llm_calls=a.n_llm_calls,
                     n_requery_skipped=self.n_requery_skipped,
                     hallucination_caught=a.hallucination_caught,
                     empty_proposal_fallback=a.empty_proposal_fallback,
                     safety_would_reject=a.safety_would_reject,
                     tokens_total=a.tokens_total,
                     cost_total=round(a.cost_total, 6),
                     # Stage 5
                     llm_model=a.model, prompt_variant=a.prompt_variant,
                     n_parse_fail=a.n_parse_fail, n_shape_fail=a.n_shape_fail,
                     n_llm_errors=a.n_llm_errors, n_timeouts=a.n_timeouts,
                     n_auth_errors=a.n_auth_errors,
                     reasoning_tokens_total=a.reasoning_tokens_total,
                     served_models=dict(a.served_models),
                     served_providers=dict(a.served_providers))
        return c

    def _shutdown_soon(self):
        try:
            self._csv_file.flush()
        except Exception:  # noqa: BLE001
            pass
        # Let the terminal row flush, then stop spinning so the process exits 0.
        self.create_timer(0.5, self._do_shutdown)

    def _do_shutdown(self):
        raise SystemExit(0)

    # ---- opt_gap helpers -------------------------------------------- #
    def _assignment_cost(self, pairs) -> float:
        total = 0.0
        for did, tid in pairs:
            d = self.drones.get(did)
            t = self._target(tid)
            if d is not None and t is not None:
                total += math.hypot(d.x - t.x, d.y - t.y)
        return total

    def _optimal_cost(self, idle, avail) -> float:
        """Optimal Hungarian total distance on the same snapshot (pure distance,
        respecting per-drone range; out-of-range = large). C_opt for opt_gap."""
        if not idle or not avail:
            return 0.0
        n, m = len(idle), len(avail)
        BIG = 1e6
        cost = np.zeros((n, m))
        for i, d in enumerate(idle):
            cap = d.get('max_range', self.max_range)
            for j, t in enumerate(avail):
                dij = math.hypot(d['x'] - t['x'], d['y'] - t['y'])
                cost[i, j] = dij if (cap is None or dij <= cap) else BIG
        rows, cols = linear_sum_assignment(cost)
        return float(sum(cost[r, c] for r, c in zip(rows, cols)
                         if cost[r, c] < BIG))

    # ---- misc ------------------------------------------------------- #
    def _target(self, target_id) -> Optional[TargetState]:
        for t in self.targets:
            if t.id == target_id:
                return t
        return None

    def _persist_raw_llm(self):
        if not (self.stage3 and self.raw_llm_dir):
            return
        a = self.allocator
        if not isinstance(a, LLMAllocator) or not a.last_raw:
            return
        try:
            os.makedirs(self.raw_llm_dir, exist_ok=True)
            path = os.path.join(
                self.raw_llm_dir,
                f"{self.run_id}_{self._episode_counter:03d}_{int(time.time()*1000)}.json")
            with open(path, 'w') as f:
                json.dump({'run_id': self.run_id,
                           'prompt': a.last_user_prompt,
                           'raw': a.last_raw,
                           'usage': a._last_usage,
                           # Stage 5 provenance
                           'model_requested': a.model,
                           'prompt_variant': a.prompt_variant,
                           'prompt_hash': a.prompt_hash,
                           'call': a.last_call}, f)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"raw LLM persist failed: {exc}")

    def _positions_str(self) -> str:
        parts = []
        for d in self.drones.values():
            if d.have_odom:
                tag = 'X' if d.failed else ''
                parts.append(f"d{d.id}{tag}:({d.x:.2f},{d.y:.2f})")
            else:
                parts.append(f"d{d.id}:(no_odom)")
        return ';'.join(parts)

    def _default_meta(self) -> dict:
        return {'allocator': self.allocator_name, 'model': '', 'llm_latency': '',
                'used_fallback': '', 'rationale': '',
                'safety_enabled': self.safety_enabled, 'safety_would_reject': '',
                'tokens': '', 'api_cost': ''}

    def _meta_from_allocator(self) -> dict:
        meta = getattr(self.allocator, 'last_meta', None)
        return dict(meta) if meta else self._default_meta()

    # ---- CSV row writers -------------------------------------------- #
    def _log_event(self, event: str, assignment: str, force: bool = False,
                   episode_id=None, drone_id=None, target_id=None,
                   assign_x=None, assign_y=None, target_x=None, target_y=None,
                   reached=None, path_len=None, extra=None):
        if self.stage3:
            self._log_stage3(event, episode_id, drone_id, target_id, assign_x,
                             assign_y, target_x, target_y, reached, path_len, extra)
        else:
            self._log_legacy(event, assignment)

    def _log_legacy(self, event: str, assignment: str):
        t = self.get_clock().now().nanoseconds * 1e-9
        m = self._alloc_meta if event == 'ASSIGN' else self._default_meta()
        self._csv.writerow([
            f'{t:.3f}', event, assignment, m.get('allocator', ''),
            m.get('model', ''), m.get('llm_latency', ''), m.get('used_fallback', ''),
            m.get('safety_enabled', ''), m.get('safety_would_reject', ''),
            m.get('rationale', ''), self._positions_str()])
        self._csv_file.flush()

    def _log_stage3(self, event, episode_id, drone_id, target_id, assign_x,
                    assign_y, target_x, target_y, reached, path_len, extra):
        m = self._alloc_meta if event in ('ASSIGN', 'DECISION') else self._default_meta()
        self._csv.writerow([
            f'{self._sim_time():.3f}', f'{time.time():.3f}', self.run_id,
            self.seed, self.scenario, getattr(self, 'condition', ''),
            self.git_commit, self.prompt_hash, event,
            _blank(episode_id), _blank(drone_id), _blank(target_id),
            _blank(assign_x), _blank(assign_y), _blank(target_x), _blank(target_y),
            _blank(reached), _blank(path_len),
            json.dumps(self._cum_map()), m.get('allocator', ''),
            m.get('used_fallback', ''), m.get('safety_enabled', ''),
            m.get('safety_would_reject', ''), m.get('rationale', ''),
            m.get('tokens', ''), m.get('api_cost', ''), m.get('llm_latency', ''),
            json.dumps(extra) if extra is not None else ''])
        self._csv_file.flush()

    def destroy_node(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        try:
            self._csv_file.close()
        except Exception:  # noqa: BLE001
            pass
        super().destroy_node()


def _blank(v):
    return '' if v is None else v


def main(args=None):
    rclpy.init(args=args)
    node = OrchestratorNode()
    exit_code = 0
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit) as e:
        exit_code = getattr(e, 'code', 0) or 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == '__main__':
    main()
