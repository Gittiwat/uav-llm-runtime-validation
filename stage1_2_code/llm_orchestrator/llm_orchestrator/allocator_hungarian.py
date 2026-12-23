"""Hungarian (optimal) allocator: minimises total Euclidean travel distance."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .allocator_base import AllocatorBase


class HungarianAllocator(AllocatorBase):
    """Optimal one-to-one assignment via ``scipy.optimize.linear_sum_assignment``.

    Cost is the Euclidean (x, y) distance between a drone and a target. Pairs
    whose distance exceeds ``max_range`` are dropped from the result so a drone
    is never sent to an unreachable target.
    """

    def __init__(self, max_range: Optional[float] = None):
        self.max_range = max_range

    def allocate(
        self,
        drones: List[Dict],
        targets: List[Dict],
    ) -> List[Tuple[int, int]]:
        if not drones or not targets:
            return []

        cost = np.zeros((len(drones), len(targets)), dtype=float)
        for i, d in enumerate(drones):
            for j, t in enumerate(targets):
                cost[i, j] = math.hypot(d['x'] - t['x'], d['y'] - t['y'])

        rows, cols = linear_sum_assignment(cost)

        assignments: List[Tuple[int, int]] = []
        for r, c in zip(rows, cols):
            if self.max_range is not None and cost[r, c] > self.max_range:
                continue  # too far — leave this drone idle for now
            assignments.append((drones[r]['id'], targets[c]['id']))
        return assignments
