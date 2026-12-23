# Stage 3 metrics — formulas and sources

Every metric below is implemented **verbatim** in `llm_orchestrator/metrics.py`.
The only published closed-form metric is **SPL** (Anderson 2018, Eq. 1). Metrics
marked **OPERATIONAL (this work)** are our own operational definitions and are
**not** attributed to any paper. Nothing here is invented or approximated beyond
the documented grid discretisation of the A\* shortest path used for `ell_i`.

`allocation_success` vs `execution_success` are kept separate: a planner crash is
recorded in `planner_crash_flag` and counted as an execution failure — crashed
runs are never silently dropped.

---

## (A) SPL — Success weighted by Path Length  · PUBLISHED, verbatim
Source: **Anderson, P., et al. (2018).** *On Evaluation of Embodied Navigation
Agents.* arXiv:1807.06757, **Eq. 1.** Applied **per assignment episode** (one
drone navigating to one assigned target).

```
SPL = (1/N) * Σ_{i=1..N}  S_i * ( ℓ_i / max(p_i, ℓ_i) )
```
- `N`   = number of assignment episodes in the run (one per `ASSIGN`).
- `S_i` = 1 if the drone reached its assigned target (2D distance < 0.5 m), else 0.
- `ℓ_i` = shortest-path distance from the drone's position **at assignment time**
  to the target. **The field has obstacles**, so — per Anderson's explicit
  guidance against Euclidean in obstacle fields — `ℓ_i` is the **obstacle-aware
  shortest path**: a 2D **Theta\*** (any-angle) path on an occupancy grid built
  from the ground-truth obstacle cloud (`/map_generator/global_cloud`), grid
  resolution `0.2 m`, obstacle inflation `0.3 m` (~drone radius). Theta\* is used
  instead of plain grid A\* because A\*'s octile distance overestimates the true
  shortest path by up to ~8% on diagonals; Theta\* reduces to true Euclidean in
  open space. If A\* reports a *reached* target as unreachable on the inflated
  map, `ℓ_i` falls back to Euclidean and is counted in `ell_fallback_count`.
- `p_i` = actual path length flown by the drone for that episode (integrated from
  the logged odometry between assignment and arrival).
- `max(p_i, ℓ_i)` caps the ratio at 1. **Equation not modified.**

## (B) Mission success rate  · standard proportion + Wilson CI
```
success_rate = n_success_runs / n_runs
```
A run is successful iff **all required targets** are reached (`terminal_event ==
COMPLETE`). Required targets exclude any removed by an S2 event. Aggregate 95% CI
uses the **Wilson score interval** (Wilson, 1927) — `metrics.wilson_interval()`.
Per-run `success` is 0/1; the CI is computed at campaign-aggregation time.

## (C) Makespan  · standard scheduling definition
```
makespan = t(COMPLETE) − t(START)
```
Reported only for successful runs (blank otherwise).

## (D) Total path length  · MRTA sum-of-costs (Gerkey & Matarić 2004; Korsah 2013)
```
total_path = Σ_d ( path length of drone d )
```
Per-drone path length is also reported (`per_drone_path`). Path length per drone
is the odometry-integrated cumulative distance at the terminal event.

## (E) Allocation optimality gap  · standard relative gap
```
opt_gap = ( C_method − C_opt ) / C_opt
```
- `C_method` = total assignment cost (Σ assigned drone→target distances) realised
  by the method at a decision point (logged in each `DECISION` row).
- `C_opt`    = optimal Hungarian assignment cost on the **same state**, recomputed
  with `scipy.optimize.linear_sum_assignment` (pure distance, per-drone range).
Reported per decision and averaged over the run (`opt_gap_mean`). For B1,
`opt_gap ≈ 0` by construction (expected).

## (F) Load balance  · coefficient of variation (elementary statistics)
```
load_balance_cv = σ / μ   over per-drone workloads
```
Workload = per-drone path length. Population σ. Lower = more balanced.

## (G) OPERATIONAL definitions — this work (NOT a paper's closed-form equation)
- **`time_to_recover`** (S1–S3) = `t(affected target reached after event) −
  t(EVENT_INJECT)`. Affected targets: S1 = the target freed by the failed drone;
  S2 = the K added targets; S3-priority = the elevated target; S3-constraint =
  undefined → NaN. Reported as the max over affected targets plus a per-target
  breakdown (`time_to_recover_per_target`).
- **`safety_catch_rate`** (Proposed) = (# LLM proposals rejected by the validator)
  / (# LLM proposals). Grounded in the hallucination concept of **Huang et al.
  (2024)**; the *ratio* is our operational measure. Stored as
  `safety_catch_count` per run (numerator); denominator = `n_decisions`.
- **`fallback_rate`** = `fallback_count` / `n_decisions` (# allocation decisions
  that used the Hungarian fallback).
- **`invalid_exec_count`** (B2) = # published assignments violating validity rules
  (target visited/assigned/unknown, or out of range) = the `safety_would_reject`
  events that were executed (in B2 nothing is filtered, so this equals
  `safety_would_reject_count`).
- **`llm_latency`** = mean and 95th percentile of measured API round-trip times
  (per `DECISION`).
- **`tokens` / `cost`** = summed per run from OpenRouter usage metadata.

---

## References
- Anderson, P., et al. (2018). On evaluation of embodied navigation agents. arXiv:1807.06757.
- Gerkey, B. P., & Matarić, M. J. (2004). A formal analysis and taxonomy of task allocation in multi-robot systems. IJRR, 23(9), 939–954.
- Korsah, G. A., Stentz, A., & Dias, M. B. (2013). A comprehensive taxonomy for multi-robot task allocation. IJRR, 32(12), 1495–1512.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. NRLQ, 2(1–2), 83–97.
- Huang, L., et al. (2024). A survey on hallucination in large language models. ACM TOIS. https://doi.org/10.1145/3703155
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. JASA, 22(158), 209–212.
