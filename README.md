# Runtime validation of LLM target allocation for multi-UAV missions

Code, registered designs, run data and analysis results for the study

> G. Thananta and S. Sukpancharoen, "Runtime Validation of Large Language Model Target Allocation for
> Multi-UAV Missions: Stale States and Path-Length Limits" (manuscript under review).

A large language model (LLM) proposes which drone serves which target. A two-stage safety layer checks each
proposal on the state sent to the model (Check 1) and again on the current state just before execution
(Check 2), with the Hungarian method as fallback. Everything was run in simulation (ROS 2 Humble,
EGO-Swarm). No real drone was flown.

The raw run logs and model replies are in `data_archives/`, described in `data_archives/README_DATA.md`.
**`REPRODUCE.md` gives the commands for every stage, from the archived data and from new simulations.**

## Stages of the study

| Stage | Purpose | In the paper | Code | Data | Results |
|---|---|---|---|---|---|
| 1 | Hungarian baseline, one mission | No (development) | `stage1_2_code/` | `results/stage1_2/` | the same files |
| 2 | First LLM missions with and without the safety layer | No (development) | `stage1_2_code/` | `results/stage1_2/` | the same files |
| 3 | Unexpected events S0 to S3, one model, 240 runs | No (development) | `stage3_code/` | `stage3_runs.zip` | `results/stage3/` |
| 4 | Range limits (S4), one model, 180 runs | Pilot study | `pilot_code/` | `pilot_runs.zip` | `results/pilot/` |
| 5 | Seven models, 2,100 runs, and replay | Experiment 1 | `stage5_code/` | `experiment1_*.zip` | `results/experiment1/` |
| 6 | Two OpenStreetMap scenes, 798 runs | Experiment 2 | `realmap/`, `stage5_code/` | `experiment2_*.zip` | `results/experiment2/` |

## Names used in the code

| In the paper | In this repository |
|---|---|
| Experiment 1 (random obstacle field, replay) | Stage 5, `stage5_code/`, `results/experiment1/` |
| Experiment 2 (OpenStreetMap scenes) | Stage 6, `realmap/`, `results/experiment2/` |
| Single-model pilot study | Stage 4, `pilot_code/`, `results/pilot/` |
| H1-1, H1-2, H1-3 | H5-1, H5-2, H5-3 |
| H2-1, H2-2, H2-3, H2-4 | HR-1, HR-2, HR-3, HR-4 |
| Closed-loop campaign / open-loop replay of Experiment 1 | Part A / Part B |

Conditions: `B1` is the Hungarian method alone, `Proposed` is the LLM with the safety layer and
the fallback, `B2` is the LLM without the layer.

## Contents

| Path | Contents |
|---|---|
| `REPRODUCE.md` | Commands, software versions, run times and expected differences |
| `stage1_2_code/`, `stage3_code/`, `pilot_code/` | The versions of the ROS 2 package used in Stages 1 to 4, with their analysis scripts |
| `stage5_code/llm_orchestrator/` | ROS 2 package: orchestrator, allocators, safety layer, prompts P0 to P5 (`llm_orchestrator/prompts.py`), campaign and replay scripts, analysis, tests |
| `stage5_code/llm_orchestrator/docs/PREREG_stage5.md` | Analysis plan of Experiment 1 with its amendment and deviations (in Thai) |
| `realmap/real_map/` | ROS 2 package: scene publisher, A* waypoint relay, loggers, launch files |
| `realmap/experiment/` | Campaign driver, run order, freeze and smoke-test tools of Experiment 2 |
| `realmap/analysis/` | Registered analysis of Experiment 2 (Python and R) |
| `realmap/docs/` | Registered design document of Experiment 2 (in Thai, OSF registration P86m7) |
| `realmap/registration/` | `freeze.json` (SHA-256 of every registered file) and the frozen run order |
| `realmap/raw/`, `realmap/osm2scene.py` | Map extracts and the script that builds the scenes from them |
| `realmap/scenes/` | Scene definitions; the point cloud maps are in `data_archives/experiment2_scenes.zip` |
| `data_archives/` | Run logs, model replies, frozen states and scenes (9 zip files, 61 MB) |
| `results/` | Tables and text reports that the paper cites |
| `figures/` | Plotting scripts |
| `third_party/ego_swarm/` | Patches for EGO-Swarm, the changed planner files of each experiment and the launch files used |
| `tools/` | Helper that prepares Experiment 2 on a new machine |

## Quick check

These commands repeat the main tables of both experiments from the archived runs in about two minutes. No simulator
and no API key are needed. On Windows use Git Bash and a short folder path, because some file names are long.

```bash
pip install -r requirements.txt
mkdir -p data && for f in data_archives/*.zip; do unzip -q -o "$f" -d data; done
P=stage5_code/llm_orchestrator
python $P/analysis/analyze_stage5.py --config $P/config/stage5.yaml --runs data/experiment1_runs/runs_s5 \
    --stage4-b1 data/pilot_runs/runs_s4_full --out out/exp1 --skip-replay
python realmap/analysis/stage6_analysis.py --runs data/experiment2_runs/stage6_runs \
    --run-order realmap/registration/run_order.csv --config $P/config/stage5.yaml --stage5-pkg $P \
    --mtsp results/experiment2/mtsp/mtsp_reference.csv --out out/exp2
```

Compare (`diff --strip-trailing-cr`) `out/exp1` with `results/experiment1/` and `out/exp2` with `results/experiment2/analysis/`. `REPRODUCE.md` covers
the other stages, the R test, the figures, the simulation and the small differences that can appear.

New simulations need Ubuntu 22.04, ROS 2 Humble and EGO-Swarm with the patches in `third_party/ego_swarm/patches/`. New model
calls need an OpenRouter key; none is included. Hosted models change, so new calls may not repeat the published replies.

## What is withheld or changed

- The name and coordinates of the industrial site are withheld. Its scene is given in local coordinates, and its map extract
  (`realmap/raw/hitech.json`) holds only the site outline and buildings, moved to a local origin.
  Therefore `realmap/scenes/factory_hitech/scene.yaml` does not match its registered checksum; the values that the
  simulation uses are unchanged.
- The two compiled EGO-Swarm programs listed in `freeze.json` are not distributed.
  The other 45 registered files match their registered checksums.
- Local folder names in logs and scripts were replaced with `/home/user` and `/mnt/share`, and the maintainer entry of the ROS packages
  of Stages 1 to 4 was made neutral. Registered files were not changed.
- Contributor names were removed from the OpenStreetMap extract of the agricultural site.
- The planner console logs (`swarm.log`) of the campaigns are not included.
- The `mistral-small-3.2` arm of Experiment 2 is descriptive only and is not part of H2-1 to H2-3.

## Cite

Please cite the paper and this repository (see `CITATION.cff`). The design of Experiment 2 was registered on the Open Science
Framework before data collection: https://osf.io/p86m7. A permanent archive with a DOI will be added with the final version of the paper.

## License

Code: MIT (`LICENSE`). `third_party/ego_swarm/` and the launch files in `realmap/real_map/launch/`, which derive from
EGO-Swarm: GPL-3.0. Results, documents and run data: CC BY 4.0. Scene data derived from OpenStreetMap: ODbL 1.0,
© OpenStreetMap contributors. See `NOTICE.md`.
