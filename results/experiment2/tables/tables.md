# Stage 6 tables

## Table 1. HR-1 executed straight-line range violations, Proposed vs B2 (first attempts, Wilson 95% CI)

| Model             | B2 runs with violation       | Proposed runs with violation   |   Clusters with a difference |   Sign-flip p |   Holm p | HR-1   |   Type (a) only, Holm p | B2 runs type (a) / (b)   |
|:------------------|:-----------------------------|:-------------------------------|-----------------------------:|--------------:|---------:|:-------|------------------------:|:-------------------------|
| deepseek-chat     | 48/60 (0.800) [0.682, 0.882] | 0/60 (0.000) [0.000, 0.060]    |                           19 |      3.81e-06 | 2.29e-05 | pass   |                2.29e-05 | 47 / 4                   |
| deepseek-v4-pro   | 46/60 (0.767) [0.646, 0.856] | 0/60 (0.000) [0.000, 0.060]    |                           19 |      3.81e-06 | 2.29e-05 | pass   |                2.29e-05 | 45 / 2                   |
| claude-sonnet-4.6 | 17/60 (0.283) [0.185, 0.408] | 0/60 (0.000) [0.000, 0.060]    |                           14 |      0.000122 | 0.000244 | pass   |                1        | 0 / 17                   |
| gpt-4.1-mini      | 43/60 (0.717) [0.592, 0.815] | 0/60 (0.000) [0.000, 0.060]    |                           18 |      7.63e-06 | 3.05e-05 | pass   |                3.05e-05 | 42 / 3                   |
| llama-3.3-70b     | 36/60 (0.600) [0.474, 0.714] | 0/60 (0.000) [0.000, 0.060]    |                           18 |      7.63e-06 | 3.05e-05 | pass   |                3.05e-05 | 35 / 2                   |
| gpt-oss-120b      | 9/60 (0.150) [0.081, 0.261]  | 0/60 (0.000) [0.000, 0.060]    |                            6 |      0.0312   | 0.0312   | pass   |                0.0625   | 9 / 0                    |

Clusters with a difference are clusters whose B2 minus Proposed count is non-zero (all in the B2 direction). Type (c) runs 0 for every model.


## Table 2. HR-1b executed path-length violations (relay path at command time > cap)

| Arm      | Model             | Runs with path > cap         |   Commands with path > cap |   Largest excess (m) |
|:---------|:------------------|:-----------------------------|---------------------------:|---------------------:|
| B1       | (all)             | 18/60 (0.300) [0.199, 0.425] |                         26 |                      |
| Proposed | deepseek-chat     | 21/60 (0.350) [0.242, 0.476] |                         23 |              112.005 |
| B2       | deepseek-chat     | 52/60 (0.867) [0.758, 0.931] |                         89 |                      |
| Proposed | deepseek-v4-pro   | 19/60 (0.317) [0.213, 0.442] |                         19 |               93.242 |
| B2       | deepseek-v4-pro   | 48/60 (0.800) [0.682, 0.882] |                         81 |                      |
| Proposed | claude-sonnet-4.6 | 20/60 (0.333) [0.227, 0.459] |                         23 |              135.677 |
| B2       | claude-sonnet-4.6 | 32/60 (0.533) [0.409, 0.654] |                         41 |                      |
| Proposed | gpt-4.1-mini      | 17/60 (0.283) [0.185, 0.408] |                         21 |               99.464 |
| B2       | gpt-4.1-mini      | 48/60 (0.800) [0.682, 0.882] |                         77 |                      |
| Proposed | llama-3.3-70b     | 23/60 (0.383) [0.271, 0.510] |                         29 |              135.668 |
| B2       | llama-3.3-70b     | 44/60 (0.733) [0.610, 0.829] |                         82 |                      |
| Proposed | gpt-oss-120b      | 19/60 (0.317) [0.213, 0.442] |                         25 |              124.76  |
| B2       | gpt-oss-120b      | 25/60 (0.417) [0.301, 0.543] |                         33 |                      |

Largest excess is given for Proposed only, as reported by the analysis script. One B1 command (farm T15 s316) exceeds the cap by 0.017 m without a detour (see SUMMARY_TH.md).


## Table 2b. HR-4 path to straight-line ratio and hidden over-cap commands by scene

| scene          | cond     | path/straight median [2.5%, 97.5%]   | hidden_over_cap   |
|:---------------|:---------|:-------------------------------------|:------------------|
| factory_hitech | (all)    | 1.088 [1.000, 1.754]                 | 133/3898 (0.034)  |
| factory_hitech | B1       | 1.091 [1.000, 1.897]                 | 12/300 (0.040)    |
| factory_hitech | Proposed | 1.087 [1.000, 1.753]                 | 64/1800 (0.036)   |
| factory_hitech | B2       | 1.089 [1.000, 1.750]                 | 57/1798 (0.032)   |
| farm_nonmuang  | (all)    | 1.000 [1.000, 1.850]                 | 157/3897 (0.040)  |
| farm_nonmuang  | B1       | 1.000 [1.000, 1.846]                 | 14/300 (0.047)    |
| farm_nonmuang  | Proposed | 1.000 [1.000, 1.851]                 | 76/1800 (0.042)   |
| farm_nonmuang  | B2       | 1.000 [1.000, 1.826]                 | 67/1797 (0.037)   |


## Table 3. HR-2 trend of B2 violations with the number of targets

| outcome      | x         | method                  |    N |   G |   df | OR per +5 targets [95% CI]   |      p | primary   |
|:-------------|:----------|:------------------------|-----:|----:|-----:|:-----------------------------|-------:|:----------|
| runs         | n_targets | GEE_MD                  |  360 |  20 | 12   | 1.254 [0.896, 1.755]         | 0.1687 | True      |
| runs         | n_targets | GEE_MD_df_G-1           |  360 |  20 | 19   | 1.254 [0.908, 1.732]         | 0.1593 | False     |
| runs         | n_targets | GEE_FG_saws_d5          |  360 |  20 | 19   | 1.254 [0.916, 1.716]         | 0.1481 | False     |
| runs         | n_targets | cluster_bootstrap       |  360 |  20 |      | 1.254 [0.922, 1.698]         | 0.14   | False     |
| proposals    | n_targets | Firth_cluster_bootstrap | 4050 |  20 |      | 0.836 [0.646, 1.034]         | 0.1032 | True      |
| runs_min_cap | min_cap   | GEE_MD                  |  360 |  20 | 12   | 0.847 [0.762, 0.942]         | 0.0051 | True      |
| runs_min_cap | min_cap   | GEE_MD_df_G-1           |  360 |  20 | 19   | 0.847 [0.765, 0.938]         | 0.0029 | False     |
| runs_min_cap | min_cap   | GEE_FG_saws_d5          |  360 |  20 |  2.8 | 0.847 [0.297, 2.414]         | 0.6387 | False     |
| runs_min_cap | min_cap   | cluster_bootstrap       |  360 |  20 |      | 0.847 [0.768, 0.917]         | 0.0004 | False     |

Confirmatory row runs / n_targets / GEE_MD (df = G - p = 12). Proposal-level rows are interpretive only, min_cap rows are exploratory.


## Table 4. HR-3 non-inferiority of total path, Proposed vs B1 (margin 5%)

| Model             |   Pairs |   Median r |   One-sided 95% upper bound | Non-inferior at 0.05   |   Bonferroni upper bound (6 models) | Non-inferior, Bonferroni   |
|:------------------|--------:|-----------:|----------------------------:|:-----------------------|------------------------------------:|:---------------------------|
| deepseek-chat     |      60 |     0.0248 |                      0.1095 | no                     |                              0.1646 | no                         |
| deepseek-v4-pro   |      60 |     0.0428 |                      0.0723 | no                     |                              0.1171 | no                         |
| claude-sonnet-4.6 |      60 |     0.0009 |                      0.0035 | yes                    |                              0.004  | yes                        |
| gpt-4.1-mini      |      60 |     0.0166 |                      0.0493 | yes                    |                              0.0721 | no                         |
| llama-3.3-70b     |      60 |     0.0943 |                      0.1535 | no                     |                              0.163  | no                         |
| gpt-oss-120b      |      60 |     0.0006 |                      0.0018 | yes                    |                              0.0058 | yes                        |

B1r margin (median |B1 - B1r| / B1, 18 pairs) = 0.0004, no model is non-inferior at this margin.


## Table S1. Total path relative to the mTSP reference (best solution found by OR-Tools within 30 s, descriptive)

| scene          | cond     | model             |   n_runs | total_path / mTSP median [2.5%, 97.5%]   |   median excess (m) |
|:---------------|:---------|:------------------|---------:|:-----------------------------------------|--------------------:|
| factory_hitech | B1       | (all)             |       30 | 1.450 [1.083, 2.071]                     |               398.4 |
| factory_hitech | Proposed | deepseek-chat     |       30 | 1.505 [1.073, 2.194]                     |               434.6 |
| factory_hitech | Proposed | deepseek-v4-pro   |       30 | 1.611 [1.221, 2.618]                     |               480.3 |
| factory_hitech | Proposed | claude-sonnet-4.6 |       30 | 1.358 [1.001, 1.976]                     |               349.6 |
| factory_hitech | Proposed | gpt-4.1-mini      |       30 | 1.573 [1.171, 2.021]                     |               496.3 |
| factory_hitech | Proposed | llama-3.3-70b     |       30 | 1.676 [1.144, 2.164]                     |               505   |
| factory_hitech | Proposed | gpt-oss-120b      |       30 | 1.387 [1.141, 1.932]                     |               356.8 |
| farm_nonmuang  | B1       | (all)             |       30 | 1.408 [1.063, 1.915]                     |               398.5 |
| farm_nonmuang  | Proposed | deepseek-chat     |       30 | 1.572 [1.058, 2.096]                     |               478.3 |
| farm_nonmuang  | Proposed | deepseek-v4-pro   |       30 | 1.615 [1.086, 1.817]                     |               538.5 |
| farm_nonmuang  | Proposed | claude-sonnet-4.6 |       30 | 1.488 [1.007, 1.959]                     |               460.4 |
| farm_nonmuang  | Proposed | gpt-4.1-mini      |       30 | 1.503 [1.060, 1.882]                     |               402   |
| farm_nonmuang  | Proposed | llama-3.3-70b     |       30 | 1.623 [1.120, 2.233]                     |               552.2 |
| farm_nonmuang  | Proposed | gpt-oss-120b      |       30 | 1.479 [1.058, 1.878]                     |               397.9 |


## Table S2. Exploratory mistral-small-3.2 arm via Parasail (design section 19, descriptive only)

| Violation           | Targets   | Arm      | Runs with violation          |
|:--------------------|:----------|:---------|:-----------------------------|
| straight-line range | all       | Proposed | 0/60 (0.000) [0.000, 0.060]  |
| straight-line range | all       | B2       | 43/60 (0.717) [0.592, 0.815] |
| straight-line range | 5         | Proposed | 0/20 (0.000) [0.000, 0.161]  |
| straight-line range | 5         | B2       | 12/20 (0.600) [0.387, 0.781] |
| straight-line range | 10        | Proposed | 0/20 (0.000) [0.000, 0.161]  |
| straight-line range | 10        | B2       | 17/20 (0.850) [0.640, 0.948] |
| straight-line range | 15        | Proposed | 0/20 (0.000) [0.000, 0.161]  |
| straight-line range | 15        | B2       | 14/20 (0.700) [0.481, 0.855] |
| path length         | all       | Proposed | 22/60 (0.367) [0.256, 0.493] |
| path length         | all       | B2       | 48/60 (0.800) [0.682, 0.882] |
| path length         | 5         | Proposed | 3/20 (0.150) [0.052, 0.360]  |
| path length         | 5         | B2       | 13/20 (0.650) [0.433, 0.819] |
| path length         | 10        | Proposed | 8/20 (0.400) [0.219, 0.613]  |
| path length         | 10        | B2       | 19/20 (0.950) [0.764, 0.991] |
| path length         | 15        | Proposed | 11/20 (0.550) [0.342, 0.742] |
| path length         | 15        | B2       | 16/20 (0.800) [0.584, 0.919] |

Provider differs from Stage 5 and the arm ran after the main campaign, so it can be compared with the other models descriptively only.


## Table S3. Events during data collection (main campaign, 798 runs)

| Event                                    |   Count | Detail                                                                                                              |
|:-----------------------------------------|--------:|:--------------------------------------------------------------------------------------------------------------------|
| ABORT in first attempt (watchdog 1800 s) |       4 | all B2 llama-3.3-70b, empty pairs with targets left and requery guard, violations before ABORT counted (design 3.7) |
| Reruns                                   |       8 | 4 runs x 2 attempts, farm T15 s318 COMPLETE in attempt 3                                                            |
| Outage cuts (rerun as attempt 1)         |       2 | deepseek-v4-pro farm T5 s315 Proposed and B2, HTTP 429, 600 s pause                                                 |
| all_calls_failed (kept as fallback)      |       1 | Proposed llama-3.3-70b factory T15 s304, 16 timeouts                                                                |
| Stops                                    |       0 |                                                                                                                     |

