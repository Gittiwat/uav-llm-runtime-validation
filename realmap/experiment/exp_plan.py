"""Stage 6 experiment plan builder (no ROS): per-run plan JSON read by the Stage 5 orchestrator."""
import random

CAP_SCALE = 400.0 / 30.0     # real-map scene width / S4 field width, applied to range caps only
RUN_CONTROL = {'settle_seconds': 3.0, 'max_run_seconds': 1800.0, 'odom_timeout_seconds': 30.0}
LLM_KEYS = ('model', 'prompt_variant', 'temperature', 'provider', 'reasoning', 'max_tokens', 'slug')
CONDITIONS = ('B1', 'B1r', 'Proposed', 'B2')
LEVELS = (5, 10, 15)
SEEDS = {'factory_hitech': range(301, 311), 'farm_nonmuang': range(311, 321)}


def targets_nested(scene: dict, seed: int, n: int) -> list:
    """First n of a 15-target sample, so the T5 set is a prefix of T10, which is a prefix of T15."""
    picked = random.Random(seed).sample(scene['targets'], 15)[:n]
    return [{'id': i, 'x': round(float(t['x']), 3), 'y': round(float(t['y']), 3), 'priority': 0}
            for i, t in enumerate(picked)]


def rm_event(seed: int, num_drones: int = 3) -> dict:
    """One range-limit event, onset U(5, 20) s (not scaled); depends only on the seed."""
    rng = random.Random(seed * 1009 + 4)
    t = rng.uniform(5, 20)
    k = int(rng.choice((1, 2)))
    drones = sorted(rng.sample(range(num_drones), k))
    limits = [{'drone_id': d, 'range_limit': round(rng.uniform(10, 15) * CAP_SCALE, 3)} for d in drones]
    return {'type': 'S4_range_limits', 't': round(t, 3), 'k': k, 'limits': limits}


def build_plan(scene: dict, scene_name: str, n: int, seed: int, cond: str, llm: dict = None) -> dict:
    """Stage 5 run-plan JSON for one run. B1r is a rerun of B1: condition stays 'B1', rerun flag set."""
    if cond not in CONDITIONS:
        raise ValueError(f"cond must be one of {CONDITIONS}, got {cond!r}")
    needs_llm = cond in ('Proposed', 'B2')
    if needs_llm and not llm:
        raise ValueError(f"condition {cond} needs an llm profile")
    scenario = f"RM6_{scene_name}_T{n}"
    run_id = f"{cond}_{scenario}_s{seed}"
    if needs_llm:
        run_id += f"__{llm['slug']}"
    hx, hy = float(scene['map_size_x']) / 2.0, float(scene['map_size_y']) / 2.0
    plan = {
        'run_id': run_id,
        'seed': seed,
        'scenario': scenario,
        'condition': 'B1' if cond == 'B1r' else cond,
        'scene': scene_name,
        'num_drones': 3,
        'targets': targets_nested(scene, seed, n),
        'events': [rm_event(seed, 3)],
        'reach_threshold': 0.5,
        'max_range': 666.7,
        'goal_z': float(scene['flight_alt']),
        'goal_frame': 'world',
        'field_bounds': {'x_min': -hx, 'x_max': hx, 'y_min': -hy, 'y_max': hy},
        'run_control': dict(RUN_CONTROL),
    }
    if cond == 'B1r':
        plan['rerun'] = True
    if needs_llm:
        plan['llm'] = {k: llm.get(k) for k in LLM_KEYS}
    return plan
