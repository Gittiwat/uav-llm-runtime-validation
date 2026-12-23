"""Mission orchestrator node (Stage 1: plumbing + Hungarian baseline).

Responsibilities
----------------
* Load the mission (targets, field bounds, thresholds) from a YAML file.
* Track each drone's position and idle/busy status from its odometry.
* Repeatedly allocate idle drones to unvisited targets (Hungarian) and publish
  per-drone goals via persistent publishers.
* Detect arrival (< reach_threshold), mark targets visited, free the drone, and
  re-allocate until every target is visited -> then announce mission complete.
* Append a CSV event log: time, event, assignment, drone positions.

Topics
------
* sub: ``/drone_<id>_visual_slam/odom``  (nav_msgs/Odometry)   id = 0..N-1
* pub: ``/drone_<id>/goal``              (geometry_msgs/PoseStamped, persistent)
"""

import csv
import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, List, Optional

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

from .allocator_hungarian import HungarianAllocator
from .allocator_llm import LLMAllocator
from .safety import filter_valid_assignments, validate_assignments


# How many times to (re)publish a freshly assigned goal. The ego-planner goal
# subscriber can miss a single message during DDS discovery, so we repeat a few
# times from a persistent publisher rather than relying on one shot.
GOAL_REPUBLISH_COUNT = 5


class DroneState:
    def __init__(self, drone_id: int):
        self.id = drone_id
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.have_odom = False
        self.busy = False
        self.target_id: Optional[int] = None   # target currently assigned
        self.goal: Optional[PoseStamped] = None  # cached goal to (re)publish
        self.republish_left = 0


class TargetState:
    def __init__(self, target_id: int, x: float, y: float):
        self.id = target_id
        self.x = x
        self.y = y
        self.visited = False
        self.assigned = False  # currently owned by a busy drone


class OrchestratorNode(Node):
    def __init__(self):
        super().__init__('llm_orchestrator')

        # --- parameters --------------------------------------------------
        default_mission = os.path.join(
            os.path.dirname(__file__), '..', 'config', 'mission.yaml')
        self.declare_parameter('mission_file', default_mission)
        self.declare_parameter('log_csv', 'orchestrator_log.csv')
        self.declare_parameter('control_period', 0.2)  # seconds (5 Hz)
        # Stage 2: allocator selection + LLM settings.
        self.declare_parameter('allocator', 'hungarian')  # hungarian | llm
        self.declare_parameter('llm_model', 'deepseek/deepseek-chat')
        self.declare_parameter('llm_base_url', 'https://openrouter.ai/api/v1')
        self.declare_parameter('llm_timeout', 10.0)
        # Run the (slow) LLM call off the timer thread so the 5 Hz loop never
        # blocks. Only relevant when allocator=llm.
        self.declare_parameter('llm_async', True)
        # Safety layer toggle. True (default) = safety net active. False =
        # Baseline B2 (LLM-only): publish raw LLM output, no safety filter/fallback.
        self.declare_parameter('safety_enabled', True)

        mission_file = self.get_parameter('mission_file').value
        self.log_csv_path = self.get_parameter('log_csv').value
        control_period = float(self.get_parameter('control_period').value)
        self.allocator_name = str(self.get_parameter('allocator').value).lower()
        # Read before _build_allocator / _default_meta, both of which use it.
        self.safety_enabled = bool(self.get_parameter('safety_enabled').value)

        # --- load mission ------------------------------------------------
        mission = self._load_mission(mission_file)
        self.num_drones = int(mission.get('num_drones', 3))
        self.reach_threshold = float(mission.get('reach_threshold', 0.5))
        self.max_range = mission.get('max_range', None)
        if self.max_range is not None:
            self.max_range = float(self.max_range)
        self.field_bounds = mission.get('field_bounds', None)
        self.goal_z = float(mission.get('goal_z', 1.0))
        self.goal_frame = str(mission.get('goal_frame', 'world'))

        self.targets: List[TargetState] = []
        for t in mission.get('targets', []):
            ts = TargetState(int(t['id']), float(t['x']), float(t['y']))
            if not self._within_bounds(ts.x, ts.y):
                self.get_logger().warn(
                    f"target {ts.id} ({ts.x},{ts.y}) is outside field_bounds "
                    f"{self.field_bounds} — keeping it but it may be unreachable")
            self.targets.append(ts)

        self.allocator = self._build_allocator()
        # CSV metadata for the most recent allocation round (filled per ASSIGN).
        self._alloc_meta = self._default_meta()

        # --- async allocation machinery ---------------------------------
        # A single-worker pool serialises LLM calls; the Future is the
        # single-flight token (at most one call in flight). Only armed for the
        # LLM allocator with llm_async=True; otherwise allocation stays inline.
        self.llm_async = bool(self.get_parameter('llm_async').value)
        self._async = isinstance(self.allocator, LLMAllocator) and self.llm_async
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix='llm_alloc')
            if self._async else None)
        self._pending: Optional[Future] = None
        # Deterministic fallback used by the timer thread when an LLM proposal
        # is stale/invalid at apply time.
        self._apply_fallback = HungarianAllocator(max_range=self.max_range)

        self.get_logger().info(
            f"mission loaded: {self.num_drones} drones, {len(self.targets)} targets, "
            f"reach_threshold={self.reach_threshold}, max_range={self.max_range}, "
            f"allocator={self.allocator_name}, async={self._async}, "
            f"safety_enabled={self.safety_enabled}")

        # --- drones ------------------------------------------------------
        self.drones: Dict[int, DroneState] = {
            i: DroneState(i) for i in range(self.num_drones)}

        # --- CSV log -----------------------------------------------------
        self._init_csv()

        # --- QoS ---------------------------------------------------------
        # Goal publisher: keep last, RELIABLE, and TRANSIENT_LOCAL so a
        # late-joining planner still receives the most recent goal.
        goal_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        odom_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
        )

        # --- pub/sub (persistent) ---------------------------------------
        self.goal_pubs: Dict[int, any] = {}
        for i in range(self.num_drones):
            self.goal_pubs[i] = self.create_publisher(
                PoseStamped, f'/drone_{i}/goal', goal_qos)
            self.create_subscription(
                Odometry, f'/drone_{i}_visual_slam/odom',
                self._make_odom_cb(i), odom_qos)

        self.mission_done = False
        self.timer = self.create_timer(control_period, self._control_loop)
        self._log_event('START', '', force=True)

    # ------------------------------------------------------------------ #
    # setup helpers
    # ------------------------------------------------------------------ #
    def _build_allocator(self):
        """Instantiate the allocator selected by the 'allocator' param."""
        if self.allocator_name == 'llm':
            model = str(self.get_parameter('llm_model').value)
            base_url = str(self.get_parameter('llm_base_url').value)
            timeout = float(self.get_parameter('llm_timeout').value)
            api_key = os.environ.get('OPENROUTER_API_KEY', '')  # never hard-coded
            if not api_key:
                self.get_logger().warn(
                    "allocator=llm but OPENROUTER_API_KEY is not set — "
                    "the LLM allocator will fall back to Hungarian every round")
            return LLMAllocator(
                model=model, base_url=base_url, api_key=api_key,
                max_range=self.max_range, field_bounds=self.field_bounds,
                timeout=timeout, logger=self.get_logger(),
                safety_enabled=self.safety_enabled)
        if self.allocator_name != 'hungarian':
            self.get_logger().warn(
                f"unknown allocator '{self.allocator_name}', using hungarian")
            self.allocator_name = 'hungarian'
        return HungarianAllocator(max_range=self.max_range)

    def _load_mission(self, path: str) -> dict:
        path = os.path.abspath(path)
        try:
            with open(path, 'r') as f:
                data = yaml.safe_load(f) or {}
            self.get_logger().info(f"loaded mission file: {path}")
            return data
        except Exception as exc:  # noqa: BLE001 - surface any load failure clearly
            self.get_logger().error(f"failed to load mission file {path}: {exc}")
            raise

    def _within_bounds(self, x: float, y: float) -> bool:
        b = self.field_bounds
        if not b:
            return True
        return (b['x_min'] <= x <= b['x_max']) and (b['y_min'] <= y <= b['y_max'])

    def _init_csv(self):
        path = os.path.abspath(self.log_csv_path)
        self._csv_file = open(path, 'w', newline='')
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow([
            'time', 'event', 'assignment',
            'allocator', 'model', 'llm_latency', 'used_fallback',
            'safety_enabled', 'safety_would_reject', 'rationale',
            'drone_positions'])
        self._csv_file.flush()
        self.get_logger().info(f"logging mission events to {path}")

    # ------------------------------------------------------------------ #
    # callbacks
    # ------------------------------------------------------------------ #
    def _make_odom_cb(self, drone_id: int):
        def cb(msg: Odometry):
            d = self.drones[drone_id]
            p = msg.pose.pose.position
            d.x, d.y, d.z = p.x, p.y, p.z
            d.have_odom = True
        return cb

    # ------------------------------------------------------------------ #
    # main control loop
    # ------------------------------------------------------------------ #
    def _control_loop(self):
        # Runs on the timer (main) thread at 5 Hz. It NEVER blocks on the LLM:
        # in async mode the LLM runs on a worker thread and only its *result* is
        # applied here, where all rclpy publishing must happen.
        if self.mission_done:
            return
        self._check_arrivals()
        self._dispatch_allocation()
        self._republish_goals()
        self._check_complete()

    # --- control-loop steps ------------------------------------------- #
    def _check_arrivals(self):
        """Mark targets reached (< reach_threshold) and free their drones."""
        for d in self.drones.values():
            if d.busy and d.target_id is not None and d.have_odom:
                t = self._target(d.target_id)
                if t is not None:
                    dist = math.hypot(d.x - t.x, d.y - t.y)
                    if dist < self.reach_threshold:
                        t.visited = True
                        t.assigned = False
                        d.busy = False
                        d.target_id = None
                        d.goal = None
                        d.republish_left = 0
                        self._log_event('REACHED', f'd{d.id}->t{t.id}@{dist:.2f}m')
                        self.get_logger().info(
                            f"drone {d.id} reached target {t.id} ({dist:.2f} m)")

    def _snapshot(self):
        """Current idle drones and available (unvisited+unassigned) targets."""
        idle = [
            {'id': d.id, 'x': d.x, 'y': d.y}
            for d in self.drones.values()
            if (not d.busy) and d.have_odom
        ]
        avail = [
            {'id': t.id, 'x': t.x, 'y': t.y}
            for t in self.targets
            if (not t.visited) and (not t.assigned)
        ]
        return idle, avail

    def _dispatch_allocation(self):
        if self._async:
            self._allocate_async()
        else:
            self._allocate_sync()

    def _allocate_sync(self):
        """Inline allocation (Hungarian, or LLM with llm_async=false)."""
        idle, avail = self._snapshot()
        if not (idle and avail):
            return
        pairs = self.allocator.allocate(idle, avail)
        self._alloc_meta = self._meta_from_allocator()
        for drone_id, target_id in pairs:
            self._assign(drone_id, target_id)

    def _allocate_async(self):
        """Non-blocking allocation: submit to the worker, apply when ready.

        Single-flight: while a Future is pending we keep the loop running but do
        NOT submit another call. When it completes, the result is applied here on
        the timer thread (see _apply_future_result), then we wait for the next
        tick so the next submission sees a fresh snapshot.
        """
        if self._pending is not None:
            if self._pending.done():
                self._apply_future_result(self._pending)
                self._pending = None
            return  # in-flight or just-applied -> never submit twice
        idle, avail = self._snapshot()
        if idle and avail:
            # Worker ONLY computes; it touches no ROS state.
            self._pending = self._pool.submit(self.allocator.allocate, idle, avail)

    def _apply_future_result(self, fut: Future):
        """Apply a finished LLM proposal — on the timer thread.

        Critically re-validates against the CURRENT world: a drone may have
        REACHED its target while the LLM was thinking. Stale pairs are dropped;
        if nothing valid survives we fall back to Hungarian on the live snapshot.
        """
        try:
            proposal = fut.result()
        except Exception as exc:  # noqa: BLE001 - worker failure
            self.get_logger().error(f"LLM worker raised: {exc}")
            proposal = []
        # Metadata (latency/rationale/used_fallback) was set by the worker.
        self._alloc_meta = self._meta_from_allocator()

        if not self.safety_enabled:
            # Baseline B2: publish raw LLM assignments. No apply-time
            # revalidation / filtering / Hungarian fallback. Only a minimal
            # crash-prevention id guard (NOT the safety layer).
            for drone_id, target_id in proposal:
                if drone_id not in self.drones or self._target(target_id) is None:
                    self.get_logger().warn(
                        f"B2: invalid id ignored (d{drone_id}->t{target_id})")
                    continue
                self._assign(drone_id, target_id)
            return

        idle, avail = self._snapshot()  # live snapshot, not the stale one
        ok, problems = validate_assignments(proposal, idle, avail, self.max_range)
        if ok:
            final = proposal
        else:
            final, dropped = filter_valid_assignments(
                proposal, idle, avail, self.max_range)
            if dropped:
                self.get_logger().warn(
                    f"apply-time revalidation dropped stale pairs: {dropped}")
            if not final and idle and avail:
                final = self._apply_fallback.allocate(idle, avail)
                self.get_logger().warn(
                    f"apply-time: whole proposal invalid -> Hungarian {final}")
                self._alloc_meta['used_fallback'] = True
                self._alloc_meta['rationale'] = (
                    (self._alloc_meta.get('rationale', '')
                     + ' | apply-time revalidation failed -> hungarian').strip(' |'))

        for drone_id, target_id in final:
            self._assign(drone_id, target_id)

    def _republish_goals(self):
        """(Re)publish cached goals to survive DDS discovery drops."""
        for d in self.drones.values():
            if d.republish_left > 0 and d.goal is not None:
                d.goal.header.stamp = self.get_clock().now().to_msg()
                self.goal_pubs[d.id].publish(d.goal)
                d.republish_left -= 1

    def _check_complete(self):
        if all(t.visited for t in self.targets) and self.targets:
            self.mission_done = True
            self._log_event('COMPLETE', '', force=True)
            self.get_logger().info("=== MISSION COMPLETE: all targets visited ===")

    # --- metadata helpers --------------------------------------------- #
    def _default_meta(self) -> dict:
        return {
            'allocator': self.allocator_name, 'model': '', 'llm_latency': '',
            'used_fallback': '', 'rationale': '',
            'safety_enabled': self.safety_enabled, 'safety_would_reject': '',
        }

    def _meta_from_allocator(self) -> dict:
        """Snapshot the allocator's last_meta (LLM exposes it; else defaults)."""
        meta = getattr(self.allocator, 'last_meta', None)
        return dict(meta) if meta else self._default_meta()

    def _assign(self, drone_id: int, target_id: int):
        d = self.drones.get(drone_id)  # .get: unknown id -> None, never KeyError
        t = self._target(target_id)
        if d is None or t is None:
            return
        goal = PoseStamped()
        goal.header.frame_id = self.goal_frame
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = t.x
        goal.pose.position.y = t.y
        goal.pose.position.z = self.goal_z
        goal.pose.orientation.w = 1.0

        d.busy = True
        d.target_id = target_id
        d.goal = goal
        d.republish_left = GOAL_REPUBLISH_COUNT
        t.assigned = True

        self._log_event('ASSIGN', f'd{drone_id}->t{target_id}')
        self.get_logger().info(
            f"assigned drone {drone_id} -> target {target_id} ({t.x},{t.y})")

    # ------------------------------------------------------------------ #
    # utilities
    # ------------------------------------------------------------------ #
    def _target(self, target_id: int) -> Optional[TargetState]:
        for t in self.targets:
            if t.id == target_id:
                return t
        return None

    def _positions_str(self) -> str:
        parts = []
        for d in self.drones.values():
            if d.have_odom:
                parts.append(f"d{d.id}:({d.x:.2f},{d.y:.2f})")
            else:
                parts.append(f"d{d.id}:(no_odom)")
        return ';'.join(parts)

    def _log_event(self, event: str, assignment: str, force: bool = False):
        t = self.get_clock().now().nanoseconds * 1e-9
        # Allocator columns are meaningful for ASSIGN rows; for other events we
        # still record the active allocator name and leave LLM fields blank.
        if event == 'ASSIGN':
            m = self._alloc_meta
        else:
            m = self._default_meta()
        self._csv.writerow([
            f'{t:.3f}', event, assignment,
            m.get('allocator', ''), m.get('model', ''), m.get('llm_latency', ''),
            m.get('used_fallback', ''),
            m.get('safety_enabled', ''), m.get('safety_would_reject', ''),
            m.get('rationale', ''),
            self._positions_str()])
        self._csv_file.flush()

    def destroy_node(self):
        # Stop accepting new LLM work; a call already in flight is left to
        # finish (its blocking HTTP cannot be cancelled) but we don't wait.
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        try:
            self._csv_file.close()
        except Exception:  # noqa: BLE001
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = OrchestratorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
