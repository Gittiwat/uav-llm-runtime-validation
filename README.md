# Runtime validation of LLM target allocation for multi-UAV missions

Code, registered designs, run data and analysis results for the study

> G. Thananta and S. Sukpancharoen, "Runtime Validation of Large Language Model Target Allocation for
> Multi-UAV Missions: Stale States and Path-Length Limits" (manuscript under review).

A large language model (LLM) proposes which drone serves which target. A two-stage safety layer checks each
proposal on the state sent to the model (Check 1) and again on the current state just before execution
(Check 2), with the Hungarian method as fallback. Everything was run in simulation (ROS 2 Humble,
EGO-Swarm). No real drone was flown.

The raw run logs and model replies are in `data_archives/`, described in `data_archives/README_DATA.md`.

## Names used in the code

| In the paper | In this repository |
|---|---|
| Experiment 1 (random obstacle field, replay) | Stage 5, `stage5_code/`, `results/experiment1/` |
| Experiment 2 (OpenStreetMap scenes) | Stage 6, `realmap/`, `results/experiment2/` |
| Single-model pilot study | Stage 4, `pilot_code/`, `results/pilot/` |
| H1-1, H1-2, H1-3 | H5-1, H5-2, H5-3 |
| H2-1, H2-2, H2-3, H2-4 | HR-1, HR-2, HR-3, HR-4 |
| Closed-loop campaign / open-loop replay of Experiment 1 | Part A / Part B |

Conditions: `B1` is the Hungarian method with the safety layer, `Proposed` is the LLM with the safety layer and
the fallback, `B2` is the LLM without the layer.

## Contents

| Path | Contents |
|---|---|
| `stage5_code/llm_orchestrator/` | ROS 2 package: orchestrator, allocators, safety layer, prompts P0 to P5 (`llm_orchestrator/prompts.py`), campaign and replay scripts, analysis, tests |
| `stage5_code/llm_orchestrator/docs/PREREG_stage5.md` | Analysis plan of Experiment 1 with its amendment and deviations (in Thai) |
| `realmap/real_map/` | ROS 2 package: scene publisher, A* waypoint relay, loggers, launch files |
| `realmap/experiment/` | Campaign driver, run order, freeze and smoke-test tools of Experiment 2 |
| `realmap/analysis/` | Registered analysis of Experiment 2 (Python and R) |
| `realmap/docs/` | Registered design document of Experiment 2 (in Thai, OSF registration P86m7) |
| `realmap/registration/` | `freeze.json` (SHA-256 of every registered file) and the frozen run order |
| `realmap/scenes/` | Scene definitions; the point cloud maps are in `data_archives/experiment2_scenes.zip` |
| `data_archives/` | Run logs, model replies, frozen states and scenes (7 zip files, 54 MB) |
| `results/` | Tables and text reports that the paper cites |
| `figures/` | Plotting scripts |
| `third_party/ego_swarm/` | Original and patched EGO-Swarm files and the launch files used |

## Reproduce the analysis

Unpack the archives into `data/`. On Windows use a short folder path, because some file names are long.

```bash
mkdir data && (cd data && for f in ../data_archives/*.zip; do unzip -q "$f"; done)
pip install -r requirements.txt
P=stage5_code/llm_orchestrator

# Experiment 1, closed loop (about half a minute)
python $P/analysis/analyze_stage5.py --config $P/config/stage5.yaml \
    --runs data/experiment1_runs/runs_s5 --stage4-b1 data/pilot_runs/runs_s4_full \
    --out out/exp1 --skip-replay

# Experiment 1, open-loop replay
python $P/analysis/analyze_stage5.py --config $P/config/stage5.yaml \
    --runs data/experiment1_replay/runs_s5 --out out/exp1_replay --skip-partA

# Experiment 2 (about half a minute)
python realmap/analysis/stage6_analysis.py --runs data/experiment2_runs/stage6_runs \
    --run-order realmap/registration/run_order.csv --config $P/config/stage5.yaml --stage5-pkg $P \
    --mtsp results/experiment2/mtsp/mtsp_reference.csv --out out/exp2

# Experiment 2, number of targets (R with geepack, logistf, saws, clubSandwich)
Rscript realmap/analysis/hr2.R out/exp2
```

These Python commands were run on this release with Python 3.13.5, NumPy 2.3.5, SciPy 1.16.1 and pandas 2.3.3.
All tables of Experiment 2 and the replay matched the files in `results/`. For the closed-loop runs of
Experiment 1 the outcomes, tests and margins matched. Two latency columns differed by at most 0.0001 s, and
the `cluster bootstrap by run` intervals in the text report differed slightly, because they depend on the order
in which the operating system lists the run folders. The R step was not rerun for this release. The versions
used for the paper are given in the paper.

## Run the simulation

This needs Ubuntu 22.04, ROS 2 Humble and [EGO-Swarm](https://github.com/ZJU-FAST-Lab/ego-planner-swarm) with the
files in `third_party/ego_swarm/patched/`, and an OpenRouter key in the environment variable
`OPENROUTER_API_KEY`. No key is included. `stage5_code/llm_orchestrator/HOWTO_stage5.md` gives the original
steps (in Thai). Hosted models change, so new calls may not repeat the published replies.

## What is withheld or changed

- The name and coordinates of the industrial site are withheld. Its scene is given in local coordinates.
  Therefore `realmap/scenes/factory_hitech/scene.yaml` does not match its registered checksum; the values that the
  simulation uses are unchanged.
- The two compiled EGO-Swarm programs listed in `freeze.json` are not distributed.
  The other 45 registered files match their registered checksums.
- Local folder names in logs and scripts were replaced with `/home/user` and `/mnt/share`, except in registered files.
- Contributor names were removed from the OpenStreetMap extract of the agricultural site.
- Pilot, smoke and system-check runs of Experiment 2 are not included, nor are the planner console logs of the campaigns.
- The `mistral-small-3.2` arm of Experiment 2 is descriptive only and is not part of H2-1 to H2-3.

## Cite

Please cite the paper and the release of this repository archived on Zenodo. See also `CITATION.cff`.

## License

Code: MIT (`LICENSE`). `third_party/ego_swarm/` and the launch files in `realmap/real_map/launch/`, which derive from
EGO-Swarm: GPL-3.0. Results, documents and run data: CC BY 4.0. Scene data derived from OpenStreetMap: ODbL 1.0,
© OpenStreetMap contributors. See `NOTICE.md`.
