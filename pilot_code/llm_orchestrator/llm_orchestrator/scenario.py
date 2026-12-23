"""Seeded scenario driver for Stage 3 (deterministic per seed).

Produces a *run plan*: the base target layout plus the concrete event schedule
for one (seed, scenario). The plan is JSON-serialisable so the batch runner can
generate it, hand it to the orchestrator node (via a file path), and log it.

Determinism / matched seeds
---------------------------
* The base layout depends ONLY on ``seed`` — so for a given seed every scenario
  and every condition (B1/Proposed/B2) starts from the identical layout, which
  isolates the effect of the injected event.
* Event parameters depend on ``(seed, scenario)`` via a separate RNG stream, so
  they are identical across the three conditions for a matched seed.
* Two independent ``random.Random`` streams are combined with fixed integer
  offsets (no ``hash()`` — that varies with PYTHONHASHSEED and would break
  reproducibility).

All numeric parameters come from ``config/stage3.yaml`` — nothing here is a
magic number.
"""

import argparse
import json
import os
import random
from typing import Dict, List, Optional

import numpy as np
import yaml

SCENARIO_CODES = {'S0': 0, 'S1': 1, 'S2': 2, 'S3': 3, 'S4': 4}


def _min_clearance(cfg: dict) -> float:
    """Added-target clearance threshold (m); rejected if nearest obstacle <= this."""
    return float(cfg['layout'].get('min_obstacle_clearance', 0.0))


def _min_base_clearance(cfg: dict) -> float:
    """Base-target clearance threshold (m) — the hard ego inflation bar (0.099)."""
    return float(cfg['layout'].get('min_base_clearance', 0.0))


def clearance(x: float, y: float, obstacle_xy) -> float:
    """2D distance (m) from (x, y) to the nearest obstacle point. inf if no map.

    ``obstacle_xy`` is an Nx2 array of ground-truth obstacle points (x, y),
    projected over all z — matches how pathmap/metrics build the occupancy map
    and is conservative (never misses a pillar that spans flight altitude)."""
    if obstacle_xy is None or len(obstacle_xy) == 0:
        return float('inf')
    pts = np.asarray(obstacle_xy, dtype=float).reshape(-1, 2)
    dx = pts[:, 0] - x
    dy = pts[:, 1] - y
    return float(np.sqrt(dx * dx + dy * dy).min())


def clearance_ok(x: float, y: float, obstacle_xy, min_clear: float) -> bool:
    """True iff (x, y) is strictly farther than ``min_clear`` from all obstacles.

    With no map (obstacle_xy None) this is a no-op (True) so unit tests and legacy
    callers keep working; the campaign always supplies the seed's deterministic map."""
    if obstacle_xy is None or min_clear <= 0.0:
        return True
    return clearance(x, y, obstacle_xy) > min_clear


def _layout_rng(seed: int) -> random.Random:
    return random.Random(seed * 100003 + 1)


def _event_rng(seed: int, scenario: str) -> random.Random:
    return random.Random(seed * 100003 + 17 + SCENARIO_CODES[scenario])


def load_config(path: str) -> dict:
    with open(os.path.abspath(path), 'r') as f:
        return yaml.safe_load(f)


def sample_layout(seed: int, cfg: dict, obstacle_xy=None) -> List[Dict]:
    """Rejection-sample ``num_targets`` positions with a min pairwise spacing.

    ``obstacle_xy`` (Nx2, optional): the seed's deterministic obstacle map. When
    given, base targets are also rejected if their clearance to the nearest
    obstacle is <= ``layout.min_base_clearance`` (the hard ego inflation bar), so a
    base target never spawns inside an obstacle. The RNG is ``_layout_rng(seed)``
    (seed-only, no condition input), so B1/Proposed/B2 keep identical base layouts."""
    lay = cfg['layout']
    b = lay['sample_bounds']
    n = int(lay['num_targets'])
    spacing = float(lay['min_target_spacing'])
    max_tries = int(lay['max_sampling_tries'])
    min_clear = _min_base_clearance(cfg)
    rng = _layout_rng(seed)

    pts: List[Dict] = []
    tries = 0
    while len(pts) < n and tries < max_tries:
        tries += 1
        x = rng.uniform(b['x_min'], b['x_max'])
        y = rng.uniform(b['y_min'], b['y_max'])
        spaced = all((x - p['x']) ** 2 + (y - p['y']) ** 2 >= spacing ** 2 for p in pts)
        # Obstacle-aware base sampling: reject a base target inside an obstacle.
        if spaced and clearance_ok(x, y, obstacle_xy, min_clear):
            pts.append({'id': len(pts), 'x': round(x, 3), 'y': round(y, 3),
                        'priority': 0})
    if len(pts) < n:
        raise RuntimeError(
            f"layout sampler could only place {len(pts)}/{n} targets for seed "
            f"{seed} within {max_tries} tries (clearance>{min_clear}m); "
            f"relax spacing/clearance or bounds")
    return pts


def _uniform(rng: random.Random, rng_pair) -> float:
    return round(rng.uniform(float(rng_pair[0]), float(rng_pair[1])), 3)


def build_events(seed: int, scenario: str, cfg: dict,
                 targets: List[Dict], obstacle_xy=None) -> List[Dict]:
    """Concrete event list (sorted by time) for one (seed, scenario).

    ``obstacle_xy`` (Nx2, optional): the seed's deterministic obstacle map. When
    given, S2 added targets are rejection-sampled to keep clearance above
    ``layout.min_obstacle_clearance`` (Fix B), so added goals never spawn inside an
    obstacle. Resampling uses the SAME deterministic event RNG stream — no
    hardware re-seeding — so the plan stays reproducible for a matched seed."""
    if scenario == 'S0':
        return []

    rng = _event_rng(seed, scenario)
    sc = cfg['scenarios'][scenario]
    base_ids = [t['id'] for t in targets]
    events: List[Dict] = []

    if scenario == 'S1':
        d_fail = rng.choice(list(sc['d_fail_candidates']))
        t_fail = _uniform(rng, sc['T_fail_range'])
        events.append({
            'type': 'S1_drone_fail', 't': t_fail, 'drone_id': int(d_fail),
        })

    elif scenario == 'S2':
        t_target = _uniform(rng, sc['T_target_range'])
        k = int(sc['K_add'])
        j = int(sc['J_remove'])
        # New targets sampled in the same bounds, spaced from existing targets.
        lay = cfg['layout']
        b = lay['sample_bounds']
        spacing = float(lay['min_target_spacing'])
        max_tries = int(lay['max_sampling_tries'])
        min_clear = _min_clearance(cfg)
        existing = [dict(x=t['x'], y=t['y']) for t in targets]
        new_targets: List[Dict] = []
        next_id = max(base_ids) + 1 if base_ids else 0
        tries = 0
        while len(new_targets) < k and tries < max_tries:
            tries += 1
            x = rng.uniform(b['x_min'], b['x_max'])
            y = rng.uniform(b['y_min'], b['y_max'])
            spaced = all((x - p['x']) ** 2 + (y - p['y']) ** 2 >= spacing ** 2
                         for p in existing + new_targets)
            # Fix B: reject added targets too close to an obstacle (goal-in-obstacle
            # -> ego_planner "terminal point in obstacle" -> never reached).
            if spaced and clearance_ok(x, y, obstacle_xy, min_clear):
                nt = {'id': next_id + len(new_targets), 'x': round(x, 3),
                      'y': round(y, 3), 'priority': 0}
                new_targets.append(nt)
        if len(new_targets) < k:
            raise RuntimeError(
                f"S2 added-target sampler placed only {len(new_targets)}/{k} "
                f"feasible targets for seed {seed} within {max_tries} tries "
                f"(clearance>{min_clear}m); relax spacing/clearance or bounds")
        # Removal preference order: a deterministic shuffle of base ids; at
        # runtime we remove the first J that are still unvisited.
        removal_order = base_ids[:]
        rng.shuffle(removal_order)
        events.append({
            'type': 'S2_dynamic_targets', 't': t_target,
            'add': new_targets, 'remove_count': j,
            'remove_preference_order': removal_order,
        })

    elif scenario == 'S3':
        t_prio = _uniform(rng, sc['T_prio_range'])
        mode = rng.choice(list(sc['mode_candidates']))
        if mode == 'priority':
            tgt = rng.choice(base_ids)
            events.append({
                'type': 'S3_priority', 't': t_prio, 'mode': 'priority',
                'target_id': int(tgt),
                'deadline': float(sc['deadline_seconds']),
            })
        else:
            submode = rng.choice(list(sc['constraint_submodes']))
            if submode == 'nofly':
                events.append({
                    'type': 'S3_constraint', 't': t_prio, 'mode': 'constraint',
                    'submode': 'nofly', 'nofly_rect': list(sc['nofly_rect']),
                })
            else:  # range_limit
                drone = rng.randrange(int(cfg['layout']['num_drones']))
                events.append({
                    'type': 'S3_constraint', 't': t_prio, 'mode': 'constraint',
                    'submode': 'range_limit', 'drone_id': int(drone),
                    'range_limit': float(sc['range_limit']),
                })

    elif scenario == 'S4':
        # Stage 4: per-drone range limits on k drones at one event time.
        # Separate event RNG stream (code 4), so S0-S3 plans are unchanged.
        t_lim = _uniform(rng, sc['T_limit_range'])
        k = int(rng.choice(list(sc['k_candidates'])))
        n_dr = int(cfg['layout']['num_drones'])
        if not 1 <= k < n_dr:
            raise ValueError(f"S4 k={k} must satisfy 1 <= k < num_drones={n_dr}")
        drones = sorted(rng.sample(range(n_dr), k))
        limits = [{'drone_id': int(d),
                   'range_limit': _uniform(rng, sc['range_limit_range'])}
                  for d in drones]
        events.append({
            'type': 'S4_range_limits', 't': t_lim, 'k': k, 'limits': limits,
        })

    events.sort(key=lambda e: e['t'])
    return events


def build_run_plan(seed: int, scenario: str, condition: str, cfg: dict,
                   run_id: str = None, obstacle_xy=None) -> dict:
    """Full JSON-serialisable run plan for one (seed, scenario, condition).

    ``obstacle_xy``: the seed's deterministic obstacle map (Nx2), passed to BOTH
    sample_layout (base targets, threshold min_base_clearance=0.099) and build_events
    (S2 added targets, threshold min_obstacle_clearance=0.2) so no target — base or
    added — spawns inside an obstacle (Fix B). RNG is seed-only, so B1/Proposed/B2
    stay matched."""
    if scenario not in SCENARIO_CODES:
        raise ValueError(f"unknown scenario {scenario!r}")
    targets = sample_layout(seed, cfg, obstacle_xy=obstacle_xy)
    events = build_events(seed, scenario, cfg, targets, obstacle_xy=obstacle_xy)
    lay = cfg['layout']
    map_seed = seed if lay.get('map_seed_equals_run_seed', True) else seed
    if run_id is None:
        run_id = f"{condition}_{scenario}_seed{seed}"
    return {
        'run_id': run_id,
        'seed': int(seed),
        'scenario': scenario,
        'condition': condition,
        'map_seed': int(map_seed),
        'num_drones': int(lay['num_drones']),
        'targets': targets,
        'events': events,
        'reach_threshold': float(cfg['reach_threshold']),
        'max_range': float(cfg['max_range']),
        'goal_z': float(cfg['goal_z']),
        'goal_frame': str(cfg['goal_frame']),
        'field_bounds': cfg['field_bounds'],
        'run_control': cfg['run_control'],
    }


def main():
    ap = argparse.ArgumentParser(description='Generate a Stage 3 run plan (JSON).')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--scenario', required=True, choices=list(SCENARIO_CODES))
    ap.add_argument('--condition', required=True,
                    choices=['B1', 'Proposed', 'B2'])
    ap.add_argument('--config', required=True, help='path to stage3.yaml')
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--obstacles', default=None,
                    help='Nx2 obstacle .npy for the seed (enables Fix B clearance)')
    ap.add_argument('--out', default=None, help='write plan JSON here')
    args = ap.parse_args()

    cfg = load_config(args.config)
    obstacle_xy = None
    if args.obstacles and os.path.exists(args.obstacles):
        obstacle_xy = np.load(args.obstacles).reshape(-1, 2)
    plan = build_run_plan(args.seed, args.scenario, args.condition, cfg,
                          run_id=args.run_id, obstacle_xy=obstacle_xy)
    text = json.dumps(plan, indent=2)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text)
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == '__main__':
    main()
