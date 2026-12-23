"""Hungarian (optimal) allocator: minimises total Euclidean travel distance."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .allocator_base import AllocatorBase

_BIG = 1e6  # effective cost for an unreachable (out-of-range) pair


class HungarianAllocator(AllocatorBase):
    """Optimal one-to-one assignment via ``scipy.optimize.linear_sum_assignment``.

    Cost is the Euclidean (x, y) distance between a drone and a target. Pairs
    beyond range are dropped so a drone is never sent to an unreachable target.

    Stage 3 extensions (both no-ops unless present, so Stage 1/2 behaviour is
    unchanged):
      * per-drone range: a drone dict may carry its own ``max_range`` (used for
        the S3 range-limit constraint); falls back to the global cap.
      * priority bias: a target dict may carry ``priority`` (>0); its effective
        cost is reduced by ``priority_weight * priority`` so the optimiser
        prefers assigning high-priority targets (S3 priority event).
    """

    def __init__(self, max_range: Optional[float] = None,
                 priority_weight: float = 0.0):
        self.max_range = max_range
        self.priority_weight = float(priority_weight)

    def _cap(self, d: Dict) -> Optional[float]:
        return d.get('max_range', self.max_range)

    def allocate(
        self,
        drones: List[Dict],
        targets: List[Dict],
    ) -> List[Tuple[int, int]]:
        if not drones or not targets:
            return []

        n, m = len(drones), len(targets)
        dist = np.zeros((n, m), dtype=float)
        cost = np.zeros((n, m), dtype=float)
        for i, d in enumerate(drones):
            cap = self._cap(d)
            for j, t in enumerate(targets):
                dij = math.hypot(d['x'] - t['x'], d['y'] - t['y'])
                dist[i, j] = dij
                c = dij - self.priority_weight * float(t.get('priority', 0) or 0)
                if cap is not None and dij > cap:
                    c = _BIG  # unreachable -> optimiser avoids it
                cost[i, j] = c

        rows, cols = linear_sum_assignment(cost)

        assignments: List[Tuple[int, int]] = []
        for r, c in zip(rows, cols):
            cap = self._cap(drones[r])
            if cap is not None and dist[r, c] > cap:
                continue  # too far — leave this drone idle for now
            assignments.append((drones[r]['id'], targets[c]['id']))
        return assignments
