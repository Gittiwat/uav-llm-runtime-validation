"""Per-drone waypoint relay state machine (no ROS), used by waypoint_relay.py.

on_goal() takes the goal sent by the orchestrator and on_odom() the drone position. Each returns
the waypoint to publish to the planner now, or None when nothing new has to be sent.
"""
import csv
import math
import os
import time
from typing import List, Optional, Tuple

from .global_path import Grid2D, path_length, plan_path, segment_free

CSV_COLS = ['t_ros', 'drone', 'goal_x', 'goal_y', 'goal_z', 'start_x', 'start_y',
            'straight_m', 'path_m', 'n_wp', 'plan_ms', 'found']
REACHED_M = 0.5   # at a waypoint: switch even if the next leg starts inside the margin
# relay_wp.csv (diagnosis only, next to relay.csv): one row per waypoint event and a status row
# every few seconds per drone with an active goal. relay.csv keeps one row per plan.
WP_COLS = ['t_ros', 'drone', 'event', 'wp_index', 'n_wp', 'wp_x', 'wp_y', 'drone_x', 'drone_y',
           'dist_to_wp', 'since_switch_s', 'goal_x', 'goal_y']
_SENT = ('wp_sent', 'wp_switch_reached', 'wp_switch_early')


def plan_row(t: float, drone: int, lp: dict) -> list:
    """The relay.csv row of one plan (CSV_COLS), as waypoint_relay has always written it."""
    g, s = lp['goal'], lp['start']
    return [f'{t:.3f}', drone, g[0], g[1], g[2], round(s[0], 3), round(s[1], 3),
            round(lp['straight_m'], 3), round(lp['path_m'], 3), lp['n_wp'],
            round(lp['plan_ms'], 1), int(lp['found'])]


def wp_log_path(relay_csv: str) -> str:
    """relay_wp.csv next to relay.csv: '<dir>/relay.csv' -> '<dir>/relay_wp.csv' ('' stays '')."""
    if not relay_csv:
        return ''
    root, ext = os.path.splitext(relay_csv)
    return f'{root}_wp{ext or ".csv"}'


def open_wp_log(path: str):
    return open_log(path, WP_COLS)


def open_log(path: str, cols=None):
    """Open the relay CSV for appending, creating its folder and writing the header once."""
    cols = CSV_COLS if cols is None else cols
    path = os.path.expanduser(path)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    f = open(path, 'a', newline='')
    w = csv.writer(f)
    if new:
        w.writerow(cols)
        f.flush()
    return f, w

XYZ = Tuple[float, float, float]


class DroneRelay:
    def __init__(self, grid: Grid2D, switch_radius: float = 3.0, goal_tol: float = 0.1):
        self.grid = grid
        self.switch_radius = float(switch_radius)
        self.goal_tol = float(goal_tol)
        self.pos: Optional[Tuple[float, float]] = None
        self.goal: Optional[XYZ] = None
        self.path: List[XYZ] = []
        self.idx = 0
        self.pending = False
        self.last_plan: Optional[dict] = None
        self.events: List[str] = []    # for WpLogger only (diagnosis); never read by the relay itself

    def on_goal(self, goal: XYZ) -> Optional[XYZ]:
        goal = (float(goal[0]), float(goal[1]), float(goal[2]))
        if (self.goal is not None and goal[2] == self.goal[2]
                and math.hypot(goal[0] - self.goal[0], goal[1] - self.goal[1]) <= self.goal_tol):
            self.events.append('goal_duplicate')
            return None
        self.goal = goal
        self.events.append('goal_received')
        if self.pos is None:
            self.pending = True
            self.events.append('goal_held')
            return None
        return self._plan()

    def on_odom(self, pos: Tuple[float, float]) -> Optional[XYZ]:
        self.pos = (float(pos[0]), float(pos[1]))
        if self.pending:
            self.pending = False
            return self._plan()
        if self.path and self.idx < len(self.path) - 1:
            w, nxt = self.path[self.idx], self.path[self.idx + 1]
            d = math.hypot(self.pos[0] - w[0], self.pos[1] - w[1])
            # switch early only when the straight leg to the next waypoint keeps the clearance,
            # otherwise the drone would cut the corner towards the obstacle
            if d < REACHED_M or (d < self.switch_radius and
                                 segment_free(self.grid, self.pos, (nxt[0], nxt[1]))):
                self.events.append('wp_switch_reached' if d < REACHED_M else 'wp_switch_early')
                self.idx += 1
                return self.path[self.idx]
        return None

    def _plan(self) -> XYZ:
        t0 = time.perf_counter()
        start, (gx, gy, gz) = self.pos, self.goal
        straight = math.hypot(gx - start[0], gy - start[1])
        found = True
        if straight < self.switch_radius:
            wp = [(gx, gy)]
        else:
            wp = plan_path(self.grid, start, (gx, gy))
            if wp is None:
                found, wp = False, [(gx, gy)]
        self.path = [(x, y, gz) for x, y in wp]
        self.idx = 0
        self.last_plan = {'goal': self.goal, 'start': start, 'straight_m': straight,
                          'path_m': path_length(start, wp), 'n_wp': len(wp),
                          'plan_ms': (time.perf_counter() - t0) * 1000.0, 'found': found}
        self.events.append('wp_sent')
        return self.path[0]


class WpLogger:
    """relay_wp.csv rows of one drone from its DroneRelay (diagnosis only; reads, never changes the
    relay's decisions). drain() after every relay call turns the relay's events into rows, adds
    final_wp_sent when the waypoint sent is the last one, and goal_reached once when the drone is
    within REACHED_M of the final waypoint. status() gives the periodic row of an active goal."""

    def __init__(self, drone: int):
        self.drone = int(drone)
        self.t_switch: Optional[float] = None
        self.reached = False

    def _row(self, t: float, event: str, r: DroneRelay) -> list:
        wp = r.path[r.idx] if (r.path and not r.pending) else None
        pos, goal = r.pos, r.goal
        dist = round(math.hypot(pos[0] - wp[0], pos[1] - wp[1]), 3) if (wp and pos) else ''
        since = round(t - self.t_switch, 3) if (self.t_switch is not None and wp) else ''
        return [f'{t:.3f}', self.drone, event, r.idx if wp else '', len(r.path) if wp else '',
                round(wp[0], 3) if wp else '', round(wp[1], 3) if wp else '',
                round(pos[0], 3) if pos else '', round(pos[1], 3) if pos else '', dist, since,
                round(goal[0], 3) if goal else '', round(goal[1], 3) if goal else '']

    def drain(self, t: float, r: DroneRelay) -> list:
        rows = []
        for ev in r.events:
            if ev == 'goal_received':
                self.reached = False
            if ev in _SENT:
                self.t_switch = t
            rows.append(self._row(t, ev, r))
            if ev in _SENT and r.idx == len(r.path) - 1:
                rows.append(self._row(t, 'final_wp_sent', r))
        r.events.clear()
        if (not self.reached and r.goal is not None and r.path and not r.pending and r.pos is not None
                and r.idx == len(r.path) - 1):
            w = r.path[r.idx]
            if math.hypot(r.pos[0] - w[0], r.pos[1] - w[1]) < REACHED_M:
                self.reached = True
                rows.append(self._row(t, 'goal_reached', r))
        return rows

    def status(self, t: float, r: DroneRelay):
        """The status row of a drone with an active goal (set, not yet reached), else None."""
        if r.goal is None or self.reached:
            return None
        return self._row(t, 'status', r)
