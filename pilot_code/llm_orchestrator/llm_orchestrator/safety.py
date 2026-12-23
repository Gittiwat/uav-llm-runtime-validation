"""Safety layer: validate LLM-proposed assignments before they are published.

The LLM can hallucinate — invent drone/target ids, pick busy drones, re-visit
targets, send a drone past its range, or assign two drones to one target. This
module is the gatekeeper: it returns ``ok=False`` on *any* violation so the
caller can fall back to the deterministic Hungarian baseline.
"""

import math
from typing import Dict, List, Optional, Tuple


def validate_assignments(
    assignments: List[Tuple[int, int]],
    idle_drones: List[Dict],
    avail_targets: List[Dict],
    max_range: Optional[float],
) -> Tuple[bool, List[str]]:
    """Check LLM assignments against the current allocation snapshot.

    Args:
        assignments:   proposed ``(drone_id, target_id)`` pairs.
        idle_drones:   the only drones eligible right now ``{id,x,y,...}``.
        avail_targets: the only targets eligible right now (unvisited & unassigned).
        max_range:     max allowed drone->target distance, or None to skip.

    Returns:
        ``(ok, problems)``. ``ok`` is True only if every pair passes every check.
        ``problems`` lists every violation found (for logging), even when ok.
    """
    problems: List[str] = []

    drones_by_id = {d['id']: d for d in idle_drones}
    targets_by_id = {t['id']: t for t in avail_targets}

    seen_drones = set()
    seen_targets = set()

    if not isinstance(assignments, list):
        return False, ['assignments is not a list']

    for idx, pair in enumerate(assignments):
        # --- schema: must be (int drone_id, int target_id) ---------------
        try:
            drone_id, target_id = pair
            drone_id = int(drone_id)
            target_id = int(target_id)
        except (TypeError, ValueError):
            problems.append(f"[{idx}] bad shape/types: {pair!r}")
            continue

        # --- drone must exist & be idle ----------------------------------
        d = drones_by_id.get(drone_id)
        if d is None:
            problems.append(f"[{idx}] drone {drone_id} is not idle/unknown")
            continue

        # --- target must exist & be unvisited/unassigned -----------------
        t = targets_by_id.get(target_id)
        if t is None:
            problems.append(f"[{idx}] target {target_id} is visited/assigned/unknown")
            continue

        # --- no duplicate drone / target ---------------------------------
        if drone_id in seen_drones:
            problems.append(f"[{idx}] drone {drone_id} assigned more than once")
            continue
        if target_id in seen_targets:
            problems.append(f"[{idx}] target {target_id} assigned more than once")
            continue

        # --- range check (per-drone cap if present, else global) ---------
        cap = d.get('max_range', max_range)
        if cap is not None:
            dist = math.hypot(d['x'] - t['x'], d['y'] - t['y'])
            if dist > cap:
                problems.append(
                    f"[{idx}] drone {drone_id}->target {target_id} dist "
                    f"{dist:.2f} > max_range {cap}")
                continue

        seen_drones.add(drone_id)
        seen_targets.add(target_id)

    ok = len(problems) == 0
    return ok, problems


def filter_valid_assignments(
    assignments: List[Tuple[int, int]],
    idle_drones: List[Dict],
    avail_targets: List[Dict],
    max_range: Optional[float],
) -> Tuple[List[Tuple[int, int]], List[Tuple]]:
    """Keep only the assignments that are still valid for the given snapshot.

    Unlike ``validate_assignments`` (all-or-nothing), this drops individual
    stale/invalid pairs and returns the survivors. Used at *apply time* in async
    mode, where the world may have changed while the LLM was thinking.

    Returns ``(kept, dropped)`` where ``dropped`` is a list of
    ``(drone_id, target_id, reason)`` tuples for logging.
    """
    drones_by_id = {d['id']: d for d in idle_drones}
    targets_by_id = {t['id']: t for t in avail_targets}
    seen_drones = set()
    seen_targets = set()
    kept: List[Tuple[int, int]] = []
    dropped: List[Tuple] = []

    for pair in assignments:
        try:
            drone_id, target_id = int(pair[0]), int(pair[1])
        except (TypeError, ValueError, IndexError):
            dropped.append((pair, None, 'bad shape'))
            continue
        if drone_id not in drones_by_id:
            dropped.append((drone_id, target_id, 'drone no longer idle'))
            continue
        if target_id not in targets_by_id:
            dropped.append((drone_id, target_id, 'target no longer available'))
            continue
        if drone_id in seen_drones:
            dropped.append((drone_id, target_id, 'duplicate drone'))
            continue
        if target_id in seen_targets:
            dropped.append((drone_id, target_id, 'duplicate target'))
            continue
        d, t = drones_by_id[drone_id], targets_by_id[target_id]
        cap = d.get('max_range', max_range)
        if cap is not None:
            if math.hypot(d['x'] - t['x'], d['y'] - t['y']) > cap:
                dropped.append((drone_id, target_id, 'out of range'))
                continue
        kept.append((drone_id, target_id))
        seen_drones.add(drone_id)
        seen_targets.add(target_id)

    return kept, dropped
