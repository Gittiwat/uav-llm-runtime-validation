# llm_orchestrator

Mission orchestrator for the EGO-Swarm simulation (ROS 2 Humble, rclpy).

It assigns **idle drones** to **unvisited targets**, publishes per-drone goals to
the ego-planner, watches odometry for arrival, and re-allocates until all targets
are visited — then announces *mission complete*.

**Stage 1** ships a **Hungarian** (optimal assignment) baseline. The allocator is
a pluggable interface (`AllocatorBase`), so a future LLM-driven allocator can drop
in without touching the node.

## Architecture

```
llm_orchestrator/
├── llm_orchestrator/
│   ├── orchestrator_node.py    # main node: odom tracking, allocation loop, goal pub, CSV log
│   ├── allocator_base.py       # AllocatorBase interface (swappable)
│   ├── allocator_hungarian.py  # Hungarian baseline (scipy.linear_sum_assignment, euclidean cost)
│   ├── allocator_llm.py        # Stage 2: LLM allocator (OpenRouter) + Hungarian safety net
│   ├── llm_client.py           # OpenAI-compatible client (openai SDK if present, else requests)
│   └── safety.py               # validates LLM proposals before publish
├── config/mission.yaml         # targets, field_bounds, thresholds, num_drones
├── launch/orchestrator.launch.py
├── package.xml / setup.py / setup.cfg
└── README.md
```

## Choosing the allocator (Stage 2)

The allocator is selected at launch via a ROS param; Hungarian remains the
default and the deterministic fallback.

```bash
# Hungarian (default, offline, optimal)
ros2 launch llm_orchestrator orchestrator.launch.py

# LLM allocator via OpenRouter
export OPENROUTER_API_KEY=sk-or-...          # read from env, NEVER hard-coded
ros2 launch llm_orchestrator orchestrator.launch.py allocator:=llm \
     llm_model:=deepseek/deepseek-chat
```

| param | default | meaning |
|---|---|---|
| `allocator` | `hungarian` | `hungarian` \| `llm` |
| `llm_model` | `deepseek/deepseek-chat` | OpenRouter model id |
| `llm_base_url` | `https://openrouter.ai/api/v1` | OpenAI-compatible endpoint |
| `llm_timeout` | `10.0` | per-call timeout (s) |

**How the LLM allocator behaves**
1. Sends current state — idle drones `[{id,x,y,idle}]`, remaining targets
   `[{id,x,y}]`, `field_bounds`, `max_range` — and forces a JSON reply
   `{"assignments":[{"drone_id","target_id"}],"rationale"}`.
2. The **safety layer** (`safety.py`) checks the proposal before publishing:
   schema, drone is idle, target unvisited, distance ≤ `max_range`, no duplicate
   drone/target.
3. **Any** failure — bad JSON, timeout/error (~10 s), or a safety violation —
   falls back to Hungarian for that round and increments `hallucination_caught`.
4. **No `OPENROUTER_API_KEY`?** The node still runs — it falls back to Hungarian
   every round (logged), so nothing breaks without credentials.

`llm_client.py` uses the `openai` SDK if it is installed, otherwise the already
present `requests`. No `pip install` is strictly required.

### Interface with ego-planner-swarm

| Direction | Topic | Type | Notes |
|---|---|---|---|
| **out** (goal) | `/drone_<id>/goal` | `geometry_msgs/PoseStamped` | `frame_id='world'`, `z=1.0`. **Persistent** publisher, republished a few times to survive DDS discovery. **Never** `--once`. |
| **in** (state) | `/drone_<id>_visual_slam/odom` | `nav_msgs/Odometry` | position → idle/busy + arrival detection. Note the `_visual_slam` suffix (string prefix, not a namespace). |

`<id>` runs `0 .. num_drones-1`.

## mission.yaml

Loaded directly with PyYAML (not as ROS params), so nested lists of dicts work:

```yaml
num_drones: 3
reach_threshold: 0.5     # arrival distance (m)
max_range: 50.0          # skip assignments farther than this (m)
field_bounds: {x_min: -15.0, x_max: 15.0, y_min: -15.0, y_max: 15.0}
targets:
  - {id: 0, x: 8.0, y: 3.0}
  - {id: 1, x: -5.0, y: -6.0}
  # ...
```

More targets than drones is fine — freed drones get re-allocated.

## CSV log

Written to `log_csv` (default `orchestrator_log.csv` in the cwd). Columns:

```
time, event, assignment, drone_positions
```

Events: `START`, `ASSIGN` (`d0->t1`), `REACHED` (`d0->t1@0.42m`), `COMPLETE`.
`drone_positions` looks like `d0:(8.01,3.02);d1:(-5.00,-6.0);d2:(no_odom)`.

Stage 2 adds columns (filled on `ASSIGN` rows): `allocator`, `model`,
`llm_latency`, `used_fallback`, `rationale`. Full header:

```
time, event, assignment, allocator, model, llm_latency, used_fallback, rationale, drone_positions
```

## Build

```bash
cd ~/drone_ws
colcon build --packages-select llm_orchestrator
source install/setup.bash
```
> `scipy` / `numpy` / `pyyaml` are already present on this machine — no `pip install` needed.

## Run — 3 terminals

All terminals: `source /opt/ros/humble/setup.bash && source ~/drone_ws/install/setup.bash`

```bash
# Terminal 1 — RViz
./run_rviz.sh        # (your existing RViz launcher in ~/drone_ws)

# Terminal 2 — the swarm in manual mode (accepts per-drone /drone_<id>/goal)
ros2 launch ego_planner swarm_manual.launch.py num_drones:=3

# Terminal 3 — the orchestrator
ros2 launch llm_orchestrator orchestrator.launch.py
# optional: mission_file:=/abs/path/mission.yaml log_csv:=/abs/path/run.csv
```

The orchestrator waits for each drone's odom before assigning, then dispatches
goals, logs `REACHED` on arrival, re-allocates, and prints
`=== MISSION COMPLETE ===` when every target is visited.

## Roadmap

- **Stage 1 (this):** plumbing + Hungarian baseline.
- **Stage 2+:** swap in an LLM allocator behind `AllocatorBase` (natural-language
  mission → assignments), keeping the same node and topics.
