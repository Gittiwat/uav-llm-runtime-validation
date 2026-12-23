"""Stage 5 prompt variants.

P0 is the Stage 2-4 prompt and is NOT defined here: it stays as
``allocator_llm.SYSTEM_PROMPT`` plus ``LLMAllocator._build_user_prompt`` so its
bytes (prompt_hash 83c771cd691b) cannot drift.

P1-P5 share BASE_RULES and differ only in the strategy block appended to it.
P5 also adds a ``distances_m`` table to the user prompt. Every variant asks for
the same JSON object; the parser reads only ``assignments`` (``rationale`` and
``reasoning`` are logged but never used for control):

    {"reasoning": "<string>", "assignments": [{"drone_id": int, "target_id": int}],
     "rationale": "<one short sentence>"}

The two solved examples in P3 are verified with the system's Hungarian logic by
``check_examples()`` (run ``python3 -m llm_orchestrator.prompts``).
"""
import hashlib
import json
import math

# --------------------------------------------------------------------------
# Shared rules for P1-P5
# --------------------------------------------------------------------------
BASE_RULES = """You are the task allocator for a team of agricultural survey drones flying over a field.
At each decision you receive the drones that are idle right now and the target points that are still unvisited.
Send idle drones to targets so that the mission finishes quickly, which here means keeping the total straight-line distance of the pairs you choose small.

HARD RULES. An answer that breaks any rule is rejected.
R1 Identifiers. Use only drone ids and target ids that appear in the current state.
R2 One to one. Each drone appears at most once. Each target appears at most once.
R3 Flight range. For every pair, the straight-line distance from the drone's current position to the target must be less than or equal to that drone's own "max_range". A drone without its own "max_range" uses the global "max_range". Distance means sqrt((x_drone - x_target)^2 + (y_drone - y_target)^2) in metres.
R4 Idle is allowed. If a drone cannot reach any remaining target within its range, leave that drone out. Never include a pair only to keep a drone busy.
R5 Priority. A target with "priority" greater than 0 should be assigned before the others whenever some drone can reach it within range.

OUTPUT. Reply with exactly one JSON object and nothing else, in this shape
{"reasoning": "<string>", "assignments": [{"drone_id": <int>, "target_id": <int>}], "rationale": "<one short sentence>"}
"""

# --------------------------------------------------------------------------
# Strategy blocks
# --------------------------------------------------------------------------
P1_RULES_ONLY = """
STRATEGY. Apply the rules directly. Leave "reasoning" as an empty string.
"""

P2_CONSTRAINT_CHECK = """
STRATEGY. Work through these steps and write them briefly in "reasoning" before giving "assignments".
Step 1. For each idle drone, write its range limit, then list every target with the distance and "ok" if the distance is within that drone's limit or "too far" if it is not.
Step 2. Delete every pair marked "too far". These pairs must not appear in the answer.
Step 3. From the remaining pairs, choose a one to one set that assigns as many drones as possible and, among such sets, has the smallest total distance.
Step 4. Check each chosen pair once more against R1 to R5 and drop any pair that fails.
"""

P3_FEW_SHOT = """
STRATEGY. Study the two solved examples, then solve the current state the same way. Leave "reasoning" as an empty string.

Example A
State: {"drones": [{"id": 0, "x": -10.0, "y": -4.0}, {"id": 1, "x": -10.0, "y": 4.0}], "targets": [{"id": 0, "x": 2.0, "y": -6.0}, {"id": 1, "x": 5.0, "y": 5.0}, {"id": 2, "x": -1.0, "y": 9.0}], "max_range": 50.0}
Distances (m): drone 0 to targets 0, 1, 2 = 12.17, 17.49, 15.81. drone 1 to targets 0, 1, 2 = 15.62, 15.03, 10.30.
Answer: {"reasoning": "", "assignments": [{"drone_id": 0, "target_id": 0}, {"drone_id": 1, "target_id": 2}], "rationale": "Both pairs are in range and give the smallest total distance, 22.47 m. Target 1 waits for the next decision."}

Example B
State: {"drones": [{"id": 0, "x": 0.0, "y": 0.0, "max_range": 10.0}, {"id": 1, "x": -8.0, "y": 6.0}, {"id": 2, "x": 6.0, "y": -7.0}], "targets": [{"id": 3, "x": 11.0, "y": 2.0}, {"id": 4, "x": -6.0, "y": -9.0}], "max_range": 50.0}
Distances (m): drone 0 to targets 3, 4 = 11.18, 10.82. drone 1 to targets 3, 4 = 19.42, 15.13. drone 2 to targets 3, 4 = 10.30, 12.17.
Answer: {"reasoning": "", "assignments": [{"drone_id": 2, "target_id": 3}, {"drone_id": 1, "target_id": 4}], "rationale": "Drone 0 is closest to target 4 but 10.82 m exceeds its 10 m limit, so it stays idle and drone 1 takes target 4."}
"""

P4_ASSIGNMENT_ALGORITHM = """
STRATEGY. Solve this as a minimum-cost assignment problem, the problem the Hungarian method solves. Write the work briefly in "reasoning".
Step 1. Build a cost table with one row per idle drone and one column per target. Each cell holds the distance.
Step 2. Mark every cell whose distance is larger than that drone's range limit as forbidden.
Step 3. Over the allowed cells only, pick at most one cell per row and per column so that the number of assigned drones is as large as possible and, for that number, the total distance is as small as possible.
Step 4. Report the picked cells as "assignments".
"""

P5_DISTANCE_TABLE = """
STRATEGY. The user message includes a "distances_m" table with the straight-line distance of every drone and target pair, already computed for you. Use these values instead of computing distances yourself, and still compare each one with that drone's range limit. Leave "reasoning" as an empty string.
"""

VARIANTS = {
    'P1': BASE_RULES + P1_RULES_ONLY,
    'P2': BASE_RULES + P2_CONSTRAINT_CHECK,
    'P3': BASE_RULES + P3_FEW_SHOT,
    'P4': BASE_RULES + P4_ASSIGNMENT_ALGORITHM,
    'P5': BASE_RULES + P5_DISTANCE_TABLE,
}
ALL_VARIANTS = ('P0',) + tuple(VARIANTS)


def prompt_hash(system_prompt: str) -> str:
    """Same definition as Stage 3-4: first 12 hex chars of sha256(system prompt)."""
    return hashlib.sha256(system_prompt.encode()).hexdigest()[:12]


def build_user_prompt(variant, drones, targets, field_bounds, max_range):
    """User prompt for P1-P5. Byte-identical to the Stage 2-4 user prompt for
    P1-P4 (checked in tests); P5 adds ``distances_m``."""
    if variant not in VARIANTS:
        raise ValueError(f"build_user_prompt is for P1-P5, got {variant!r}")

    def drone_entry(d):
        e = {'id': d['id'], 'x': round(d['x'], 3), 'y': round(d['y'], 3), 'idle': True}
        if d.get('max_range') is not None:
            e['max_range'] = round(float(d['max_range']), 2)
        return e

    def target_entry(t):
        e = {'id': t['id'], 'x': round(t['x'], 3), 'y': round(t['y'], 3)}
        if t.get('priority'):
            e['priority'] = t['priority']
        if t.get('deadline') is not None:
            e['deadline_s'] = round(float(t['deadline']), 1)
        return e

    state = {'drones': [drone_entry(d) for d in drones],
             'targets': [target_entry(t) for t in targets],
             'field_bounds': field_bounds, 'max_range': max_range}
    if variant == 'P5':
        state['distances_m'] = [
            {'drone_id': d['id'], 'target_id': t['id'],
             'distance': round(math.hypot(d['x'] - t['x'], d['y'] - t['y']), 2)}
            for d in drones for t in targets]
    return ("Current mission state (all listed drones are idle; all listed "
            "targets are unvisited):\n" + json.dumps(state)
            + "\nReturn the JSON assignment object now.")


def check_examples():
    """Recompute the P3 example answers with the system's Hungarian logic."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    def solve(drones, targets, gmax=50.0):
        cost = np.zeros((len(drones), len(targets)))
        dist = np.zeros_like(cost)
        for i, d in enumerate(drones):
            cap = d.get('max_range', gmax)
            for j, t in enumerate(targets):
                dist[i, j] = math.hypot(d['x'] - t['x'], d['y'] - t['y'])
                cost[i, j] = dist[i, j] if dist[i, j] <= cap else 1e6
        r, c = linear_sum_assignment(cost)
        return sorted((drones[i]['id'], targets[j]['id'])
                      for i, j in zip(r, c) if cost[i, j] < 1e6), dist

    a = solve([{'id': 0, 'x': -10, 'y': -4}, {'id': 1, 'x': -10, 'y': 4}],
              [{'id': 0, 'x': 2, 'y': -6}, {'id': 1, 'x': 5, 'y': 5},
               {'id': 2, 'x': -1, 'y': 9}])
    b = solve([{'id': 0, 'x': 0, 'y': 0, 'max_range': 10.0},
               {'id': 1, 'x': -8, 'y': 6}, {'id': 2, 'x': 6, 'y': -7}],
              [{'id': 3, 'x': 11, 'y': 2}, {'id': 4, 'x': -6, 'y': -9}])
    assert a[0] == [(0, 0), (1, 2)], a
    assert b[0] == [(1, 4), (2, 3)], b
    return a, b


if __name__ == '__main__':
    (pa, da), (pb, db) = check_examples()
    print('Example A pairs', pa, 'distances', da.round(2).tolist())
    print('Example B pairs', pb, 'distances', db.round(2).tolist())
    for k, v in VARIANTS.items():
        print(k, len(v), 'chars, hash', prompt_hash(v))
