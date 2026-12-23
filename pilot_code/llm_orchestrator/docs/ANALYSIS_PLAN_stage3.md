# Stage 3 Analysis Plan (pre-specified)
Data: runs_full/run_summary.csv, 240 runs, campaign commit 04c35a1.
Disclosure: before this plan was written, the following were already viewed:
aggregate (all scenarios pooled) success counts, mean makespan and mean SPL per
condition, and success/retry counts per condition. No per-scenario metric,
no safety/would_reject count and no LLM latency value had been viewed.

## Step 0 (descriptive, read-only checks)
- Count runs per scenario label (S0, S1, S2, S3_priority, S3_constraint).
- Document how allocator_hungarian.py handles S3 constraints (no-fly, range limit).
- Check whether the 20 retried runs share the same (scenario, seed) across conditions.

## Primary outcome: allocation integrity of the LLM without safety
- B2: number of runs with safety_would_reject_count > 0, out of 80, Wilson 95% CI.
- B2: total safety_would_reject_count and invalid_exec_count.
- Proposed: safety_catch_count and fallback_count totals.
- If all are 0, report that the safety layer was not exercised under the tested
  scenarios. This is not evidence that the layer is unnecessary.

## Secondary outcome: efficiency cost (Proposed vs B1, B2 vs B1, Proposed vs B2)
- Unit: matched pair (scenario, seed). Pairs with a failed run (makespan NaN) are
  excluded and the number of pairs used is reported.
- Per scenario: median paired difference, bootstrap 95% CI (10,000 resamples,
  fixed RNG seed 0), Wilcoxon signed-rank test.
- Multiple comparisons: Holm correction across scenarios within each metric.
- Metrics: makespan (primary of this group), SPL, total_path, load_balance_cv.

## LLM latency decomposition
- Per run: n_decisions x llm_latency_mean as an estimate of total LLM wait.
- Report makespan with and without this estimate for Proposed and B2.

## Recovery (operational metric, defined in this work)
- time_to_recover for S1, S2, S3_priority. S3_constraint is NaN by design.

## Not tested inferentially
- success_rate: near ceiling, reported descriptively with Wilson CI only.
- opt_gap: B1 is 0 by construction; reported for LLM conditions only, with the
  known artifact when the target set changes mid-run.

## Exploratory (labelled as such)
- S3_constraint violation counts extracted from per-run event logs.
- Any analysis not listed above.

## Addendum 1 (after Step 0, before any primary or secondary outcome was viewed)
- The CSV has scenario labels S0, S1, S2, S3 only. S3 priority versus constraint
submode is chosen per seed (stage3.yaml mode_candidates). Recovery analysis
  will report S3 as one scenario, and the submode split is moved to exploratory.
- B1 encodes range_limit and priority in its cost matrix. No-fly targets are
  removed by orchestrator_node before any allocator sees them, in all
conditions. S3 is therefore not treated as a scenario with a structural
  advantage for the LLM.
- safety.py performs 7 structural checks. would_reject counts structural
  errors only, not assignment quality.
- Retries did not share (scenario, seed) across all 3 conditions. Exploratory:
  compare the plan of failed and successful attempts of retried B1 runs.

## Addendum 2 (after the primary outcome counts were viewed, before any secondary outcome)
- Disclosure: this addendum was written after the primary counts were seen.
- The three safety counters use different units. safety_catch_count counts rejected LLM calls (allocator_llm.py L130, L160). safety_would_reject_count
  counts problems (L148). fallback_count counts applied decisions
  (metrics.py L152-153). Raw totals are therefore not comparable.
- Primary unit for reporting: number of decisions in which the first LLM
  proposal failed a structural check, and the number of runs containing one.
  The raw counters are reported alongside, with their units stated.
- Fallbacks caused by apply-time staleness in async mode (filter_valid_assignments,
  orchestrator_node.py L566) are reported separately and are not counted as
  LLM errors.
- The simulator does not enforce range limits physically. A range violation
  executed by B2 is reported as a constraint violation, not as a mission failure.

## Addendum 3 (after diagnosing S1 NaN, before any corrected value was computed)
- Defect: metrics.py L286 selects the failed drone's affected target from the
first EPISODE_END with time >= t_ev. The fail handler logs this EPISODE_END
  at t_ev - 0.001 s in 20 of 60 S1 runs and at t_ev in the other 39 runs
(one run had an idle drone at failure). The 20 runs therefore received NaN
  although the affected target existed. The NaN pattern reflects log ordering,
  not whether recovery occurred.
- metrics.py and runs_full/run_summary.csv are not modified. A corrected value
  is computed in a separate analysis script from the events.csv of the attempt
  used for the summary row (attempts_log.csv, last attempt).
- Corrected definition of the S1 affected target: the target released by the
  failed drone at failure, identified as the EPISODE_END with reached=0 for that
drone at the failure instant, matched to its last ASSIGN before t_ev. No time
  tolerance parameter is introduced. A drone with no target at failure keeps NaN.
- Validation criterion, fixed before computing: for the 39 runs whose original
  value is not NaN, the corrected value must equal the original value exactly.
  If any differs, the corrected values are not used.
- Both original and corrected S1 recovery results are reported. The S2 and S3
  recovery code paths are checked for the same boundary pattern before use.
- The S1 recovery numbers reported earlier in this session are superseded.
