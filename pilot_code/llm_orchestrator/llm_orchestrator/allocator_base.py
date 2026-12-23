"""Pluggable allocator interface.

Stage 1 ships a Hungarian (optimal assignment) allocator. Later stages can drop
in an LLM-driven allocator by implementing the same ``allocate`` contract, so the
orchestrator node never needs to change.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple


class AllocatorBase(ABC):
    """Assigns idle drones to unvisited targets.

    Implementations are stateless w.r.t. the mission: they receive the current
    snapshot of idle drones and available targets and return pairings.
    """

    @abstractmethod
    def allocate(
        self,
        drones: List[Dict],
        targets: List[Dict],
    ) -> List[Tuple[int, int]]:
        """Return a list of ``(drone_id, target_id)`` assignments.

        Args:
            drones:  idle drones, each ``{'id': int, 'x': float, 'y': float}``.
            targets: unvisited & unassigned targets, same dict shape.

        Returns:
            Pairings. Not every drone/target needs to be paired (e.g. counts
            differ, or a candidate is out of range). The orchestrator treats the
            returned pairs as authoritative for this allocation round.
        """
        raise NotImplementedError
