# Stage 3 Results (raw numbers for Chapter 4)

Raw values only — no interpretation. Every table cites its exact source as
`Source: <script> @ <commit> -> <output csv>`. Analysis followed the pre-registered
plan in `docs/ANALYSIS_PLAN_stage3.md` (+ Addenda 1–3); see the Deviations section.

Conditions: **B1** = Hungarian (optimal baseline), **Proposed** = LLM + safety layer,
**B2** = LLM-only (no safety). Scenarios: **S0** control, **S1** drone failure,
**S2** dynamic targets, **S3** priority/constraint. n = 20 seeds × 3 conditions × 4
scenarios = 240 runs.

## Campaign

Source: runs_full/run_summary.csv + runs_full/attempts_log.csv (campaign @ 04c35a1); counts computed inline (read-only), no intermediate CSV.

| quantity | value |
|---|---|
| total runs | 240 (20 seeds × 3 conditions × 4 scenarios) |
| campaign commit | 04c35a1 |
| final success | 239 / 240 |
| first-attempt success | 219 / 240 |
| recovered by retry | 20 |
| final fail | 1 (B2_S1_seed6) |
| nested-executor SIGABRT (crash b) | 0 / 240 |

Per-condition final success: B1 80/80, Proposed 80/80, B2 79/80. The single final
fail (B2_S1_seed6) aborted on all 3 attempts (retry_reasons = watchdog_abort×3,
targets_reached 4/5).

### Attempts and retry reasons

Source: runs_full/attempts_log.csv (campaign @ 04c35a1); counts computed inline (read-only), no intermediate CSV.

| quantity | value |
|---|---|
| total attempts logged | 265 (240 runs + 25 retries) |
| ok=1 attempts | 239 |
| failed attempts (ok=0) | 26 |

Failed attempts by reason:

| reason | count |
|---|---|
| watchdog_abort | 25 |
| planner_crash | 1 |

The single `planner_crash` attempt = **B1_S3_seed2 attempt 0**. Confirmed via kernel
log (pid-exact match) to be an **OOM SIGKILL (exit −9)** — a resource kill on the
5.7 GB VM — **not** the nested-executor SIGABRT (exit −6). nested-executor SIGABRT =
0 across all 265 attempts (grep "already been added to an executor" = 0).
