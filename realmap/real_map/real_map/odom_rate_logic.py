"""Odometry message counting for odom_rate_logger.py (no ROS)."""
import csv
import os
from typing import List, Optional, Tuple

POS_COLS = ['x', 'y', 'z']                    # latest odom position (diagnosis only), after hz
CSV_COLS = ['t_wall', 'drone', 'hz'] + POS_COLS


class OdomRateCounter:
    """Counts odometry messages per drone and turns the counts into one hz row per drone."""

    def __init__(self, num_drones: int, period: float):
        self.num_drones = int(num_drones)
        self.period = float(period)
        self.counts = [0] * self.num_drones
        self.pos: List[Optional[Tuple[float, float, float]]] = [None] * self.num_drones

    def on_msg(self, drone: int, pos=None) -> None:
        if 0 <= drone < self.num_drones:
            self.counts[drone] += 1
            if pos is not None:
                self.pos[drone] = (float(pos[0]), float(pos[1]), float(pos[2]))

    def positions(self) -> list:
        """Latest odom position (x, y, z) per drone, None before its first message; kept across
        periods, so a silent drone shows hz 0 with its last known position."""
        return list(self.pos)

    def rows(self, now: float) -> List[list]:
        """One [t_wall, drone, hz] row per drone (0.0 when silent); resets the counts."""
        out = [[now, i, c / self.period] for i, c in enumerate(self.counts)]
        self.counts = [0] * self.num_drones
        return out


def csv_row(t: float, drone: int, hz: float, pos) -> list:
    """One odom_rate.csv row: t_wall, drone, hz, then x, y, z (empty when no odom yet)."""
    xyz = [round(float(v), 3) for v in pos] if pos is not None else ['', '', '']
    return [f'{t:.3f}', drone, round(hz, 3)] + xyz


def open_rate_log(path: str):
    """Open the rate CSV for appending, creating its folder and writing the header once."""
    path = os.path.expanduser(path)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    f = open(path, 'a', newline='')
    w = csv.writer(f)
    if new:
        w.writerow(CSV_COLS)
        f.flush()
    return f, w
