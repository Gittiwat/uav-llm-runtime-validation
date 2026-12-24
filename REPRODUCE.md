# How to reproduce the study, Stage 1 to Stage 6

There are three levels. Level 1 needs no simulator and no API key.

| Level | What it gives | Needs | Time |
|---|---|---|---|
| 1. Analysis | All numbers and data figures of the paper from the archived runs | Python, R for one test | Minutes; the reference tours about 35 min; R about 15 min |
| 2. Simulation without a language model | New B1 (Hungarian) missions of Stages 1 to 6 | Ubuntu 22.04, ROS 2 Humble, EGO-Swarm | 1 to 13 min per mission |
| 3. Full campaign | New Proposed and B2 missions and the replay | Level 2 and an OpenRouter key | Days, see section 3 |

What to expect: Level 1 repeats the published results. In Level 2 the mission plans (targets, events, range caps) and
the obstacle maps are fixed by the seed, but flight times and paths vary between runs because the simulator runs in
real time. In Level 3 the replies also change, because hosted models change. The archived replies are the record of the study.

## 1. Analysis

`python reproduce.py` runs the Python commands of Stages 3 to 6 below and compares the results with `results/`. With `--slow`
it also runs the reference tours and the sensitivity analyses (Linux or macOS). The rest of this section gives the single commands.

`python tools/simulator_checks.py` repeats the verification of the simulation on the logs (output in `results/verification/`).

On a new Ubuntu system, first run `sudo apt install git python3-pip python3-venv unzip` (and `r-base` for the R test).

```bash
git clone https://github.com/Gittiwat/uav-llm-runtime-validation.git && cd uav-llm-runtime-validation
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p data && for f in data_archives/*.zip; do unzip -q -o "$f" -d data; done
P=stage5_code/llm_orchestrator
```

On Windows, use Git Bash, a short folder path (some file names are long) and `export PYTHONUTF8=1`.
Compare files with `diff --strip-trailing-cr`, because Windows writes other line ends.

### Stage 1 and Stage 2 (development, not reported in the paper)

One mission per condition. The logs are in `results/stage1_2/` and are read directly. There is no statistical analysis.
The mission without the safety layer (`run_llm_b2.csv`) ended after four of the five targets because the planner program crashed.
The crash is fixed by `experiment1.patch`.

### Stage 3 (development, not reported in the paper)

```bash
mkdir -p out/stage3 && cd out/stage3 && A=../../stage3_code/analysis && D=../../data/stage3_runs
python $A/analyze.py $D
python $A/recompute.py $D
python $A/latency_decomposition.py --csv $D/runs_full/run_summary.csv --out latency_decomposition.csv
python $A/secondary_outcome.py --csv $D/runs_full/run_summary.csv --out secondary_outcome.csv
python $A/s1_recovery_corrected.py --root $D --summary $D/runs_full/run_summary.csv \
    --attempts $D/runs_full/attempts_log.csv --out s1_ttr_corrected.csv
python $A/recovery.py --summary $D/runs_full/run_summary.csv --s1corr s1_ttr_corrected.csv --out recovery.csv
python $A/s3_priority.py $D s3_priority.csv
cd ../..      # compare with results/stage3/
```

Two known limits of the Stage 3 logs: `opt_gap` is not valid for the 67 decisions in which the allocator assigned fewer drones than
it could, and the run totals of rejected proposals (15) are higher than the decision rows marked `safety reject` (3); the reason
was not found.

### Stage 4 (pilot study)

`analyze_s4.py` reads its two input tables from its own folder.

```bash
mkdir -p out/stage4 && cp pilot_code/analyze_s4.py data/pilot_runs/runs_s4_full/{run_summary,attempts_log}.csv out/stage4/
(cd out/stage4 && python analyze_s4.py ../../data/pilot_runs)
python pilot_code/decompose_b2.py data/pilot_runs/runs_s4_full out/stage4/b2_violation_decomposition.csv
# compare with results/pilot/
```

### Stage 5 = Experiment 1

```bash
# closed loop (Tables 2 and 3)
python $P/analysis/analyze_stage5.py --config $P/config/stage5.yaml --runs data/experiment1_runs/runs_s5 \
    --stage4-b1 data/pilot_runs/runs_s4_full --out out/exp1 --skip-replay
# replay (Table 4, Section S13)
python $P/analysis/analyze_stage5.py --config $P/config/stage5.yaml --runs data/experiment1_replay/runs_s5 \
    --out out/exp1_replay --skip-partA
# attempts, Table S5, overlap of the decision lag, S0 to S3 (Sections S10 to S12)
python stage5_code/supplement_exp1.py --runs data/experiment1_runs/runs_s5 \
    --partA results/experiment1/partA_runs.csv --out out/exp1_supplement > out/supplement_exp1.txt
# compare with results/experiment1/; the report results_stage5.txt is stored there as results_partA.txt and results_replay.txt
```

### Stage 6 = Experiment 2

```bash
# scenes from the map data
(cd realmap && python osm2scene.py scene_farm_nonmuang.yaml --osm raw/nonmuang.json --out ../out/scenes \
            && python osm2scene.py scene_factory_hitech.yaml --osm raw/hitech.json --out ../out/scenes)
# reference tours (about 35 min; Linux or macOS only, the script uses fork)
python realmap/analysis/mtsp_reference.py --out out/mtsp --workers 8
# tests H2-1 and H2-3, path length, Tables 5 to 8
python realmap/analysis/stage6_analysis.py --runs data/experiment2_runs/stage6_runs \
    --run-order realmap/registration/run_order.csv --config $P/config/stage5.yaml --stage5-pkg $P \
    --mtsp results/experiment2/mtsp/mtsp_reference.csv --out out/exp2
# number of targets, H2-2 (Table S8)
Rscript realmap/analysis/hr2.R out/exp2
# building heights, tree spacing, caps (Section S17; Linux or macOS only)
python realmap/analysis/offline_sensitivity.py --runs data/experiment2_runs/stage6_runs \
    --run-order realmap/registration/run_order.csv --out out/offline --workers 8
# smoke-test rule that excluded mistral-small-3.2 (decision R1)
# (the command ends with "SMOKE CHECK FAIL"; that is the expected result)
python realmap/experiment/smoke_check.py data/experiment2_prechecks/smoke_runs/s1/smoke --config $P/config/stage5.yaml
# compare with results/experiment2/
```

R 4.3.3 with geepack 1.3.10, logistf 1.26.1, saws 0.9.7.0, clubSandwich 0.5.10 and gee 4.13.26 was used for the paper.

### Figures

```bash
python figures/plot_stage5.py --analysis results/experiment1 --out out/fig
python figures/tables_stage5.py --analysis results/experiment1 --out out/fig
python figures/make_figures_nature.py --analysis results/experiment2/analysis \
    --mtsp results/experiment2/mtsp/mtsp_reference.csv --scenes realmap/scenes --raw data/experiment2_runs/stage6_runs \
    --maps data/experiment2_scenes/scenes --freeze realmap/registration/freeze.json --out out/fig
python figures/make_scene_3d_figure.py --scenes data/experiment2_scenes/scenes \
    --freeze realmap/registration/freeze.json --out out/fig
```

| Figure in the paper | Output |
|---|---|
| 3, 5, S1 | `fig_s5_safety`, `fig_s5_performance`, `fig_s5_replay` |
| 6, 7, 8, 9 | `Fig4-11_conditions`, `Fig4-12_trajectories`, `Fig4-13_targets`, `Fig4-14_total_path` |
| S2 | `Fig3-7_scenes_3d` |

Figures 1 and 2 are diagrams and Figure 4 shows RViz screenshots; no script makes them.

### Tests

Run them on Linux. On Windows six tests about home-folder paths fail, and check 6 of the R test cannot start R.

```bash
(cd $P && python -m pytest -q test)
(cd realmap/real_map && python -m pytest -q test)
(cd realmap/experiment && python -m pytest -q .)
(cd realmap/analysis && python -m pytest -q . && Rscript test_hr2_synthetic.R)
```

### Differences seen when this was checked

The commands above were run on a copy of this repository on 23 December 2026, with Python 3.13 on Windows and Python 3.10 on Ubuntu.
The published values were repeated except for the following.

- `llm_latency_mean`, `call_latency_mean` and `lag` can differ in the last digit (at most 0.0001 s), because Python 3.12
  and later add decimal numbers more exactly.
- The intervals named `cluster bootstrap by run` in the text report of Experiment 1 depend on the order in which the
  operating system lists the run folders.
- `partA_runs.csv` and `b2_violation_decomposition.csv` can have the same rows in another order. In the pilot study, `s4_results.txt` ends with
  an exploratory block that was written by hand; `decompose_b2.py` gives its violation counts.
- The text reports name the local folders and software versions.
- The scene file of the factory differs in the lines about the withheld site, not in the values used.
- The cluster-bootstrap p value of H2-2 was 0.144 instead of 0.140. In 181 of the 9,999 resamples the slope is exactly
  zero, and rounding decides on which side of zero it counts. The possible range is 0.124 to 0.160. The primary test
  (p = 0.169) and all intervals are the same.

## 2. Simulation

### Install

Ubuntu 22.04 with ROS 2 Humble. The scripts expect the workspace at `~/drone_ws`.

```bash
sudo apt install ros-humble-desktop python3-colcon-common-extensions git build-essential \
    ros-humble-pcl-ros ros-humble-pcl-conversions ros-humble-cv-bridge ros-humble-image-transport \
    ros-humble-laser-geometry ros-humble-tf2-geometry-msgs libarmadillo-dev libeigen3-dev libpcl-dev libopencv-dev libdw-dev
pip3 install --user numpy==2.2.6 scipy==1.15.3 pandas==2.3.1 openai==2.43.0

REPO=~/uav-llm-runtime-validation            # this repository
mkdir -p ~/drone_ws/src && cd ~/drone_ws/src
git clone -b ros2_version https://github.com/ZJU-FAST-Lab/ego-planner-swarm.git
cd ego-planner-swarm && git checkout 23a8d5a191711dd65633df689bd00f55d4dea8f9
git apply $REPO/third_party/ego_swarm/patches/experiment1.patch      # all stages
git apply $REPO/third_party/ego_swarm/patches/experiment2.patch      # needed for Stage 6 only, harmless for the others
cp -r $REPO/stage5_code/llm_orchestrator $REPO/realmap/real_map ~/drone_ws/src/
cd ~/drone_ws && source /opt/ros/humble/setup.bash
colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release && source install/setup.bash
```

The upstream branch must be `ros2_version`; the default branch is for ROS 1. `git apply` prints whitespace warnings, which are harmless. All packages named `llm_orchestrator` in
this repository are versions of one package. Keep only one of them in the workspace.

| Stage | Package to copy to `~/drone_ws/src/` | Version |
|---|---|---|
| 1 and 2 | `stage1_2_code/llm_orchestrator` | commit acb2737 |
| 3 | `stage3_code/llm_orchestrator` | commit 04c35a1 |
| 4 | `pilot_code/llm_orchestrator` | commit 2abeb78 |
| 5 and 6 | `stage5_code/llm_orchestrator` | commit d6b2ffd |

To change the stage, replace the package and run `colcon build --packages-select llm_orchestrator`.
For new model calls, put the OpenRouter key in `~/.openrouter_key` (`chmod 600`). B1 needs no key.

### Stage 1 and Stage 2

```bash
ros2 launch ego_planner swarm_manual.launch.py num_drones:=3                          # terminal 1, then wait about 25 s
ros2 launch llm_orchestrator orchestrator.launch.py log_csv:=$HOME/run_b1.csv         # terminal 2, Stage 1, Hungarian
# Stage 2, terminal 2, after: export OPENROUTER_API_KEY=$(cat ~/.openrouter_key)
ros2 launch llm_orchestrator orchestrator.launch.py allocator:=llm llm_timeout:=25.0 log_csv:=$HOME/run_llm.csv
```

To watch the flight, run `ros2 launch ego_planner rviz.launch.py` in a third terminal. Start terminal 2 only when the simulator is
ready. A goal sent before a planner is ready is lost, and that drone
then stays on the ground. Stop both terminals with Ctrl+C when the log shows `COMPLETE`. Run one simulation at a time.

The archived missions of Stages 1 and 2 were flown before the obstacle map was tied to a seed, so their maps cannot be
repeated. Add `safety:=off` for the LLM without the safety layer.

### Stage 3 and Stage 4

```bash
cd ~/drone_ws && S=src/llm_orchestrator
# Stage 3, 240 runs. Without a key: --conditions B1
python3 $S/scripts/run_campaign.py --config $S/config/stage3.yaml --conditions B1,Proposed,B2 \
    --scenarios S0,S1,S2,S3 --seeds $(seq -s, 1 20) --runs-dir ~/drone_ws/runs_full
# Stage 4, 180 runs (package of Stage 4)
python3 $S/scripts/run_campaign.py --config $S/config/stage4.yaml --conditions B1,Proposed,B2 \
    --scenarios S4 --seeds $(seq -s, 1 60) --requery-guard --runs-dir ~/drone_ws/runs_s4_full
```

Use a new `--runs-dir` for every campaign, because the runner replaces an existing summary table.

### Stage 5 = Experiment 1

A short test without a key:

```bash
cd ~/drone_ws && S=src/llm_orchestrator
python3 $S/scripts/run_campaign.py --config $S/config/stage5.yaml --requery-guard --max-retries 2 --resume \
    --map-cache ~/drone_ws/maps --llm-timeout 25 --conditions B1 --scenarios S4 --seeds 1,2,3 --runs-dir ~/drone_ws/test_s5
```

The full experiment. The script needs the package under git with no uncommitted change, so that each result belongs to one version.

```bash
(cd $S && git init -q && git add -A && git commit -qm "Stage 5 code")
bash $S/scripts/run_stage5.sh A         # 2,100 closed-loop runs
bash $S/scripts/run_stage5.sh states    # freeze the replay states
bash $S/scripts/run_stage5.sh replay    # 11,785 requests, no simulator
```

### Stage 6 = Experiment 2

Use 12 processor cores and 12 GB of memory, and close other programs. With 6 cores some runs stalled (Section S16).

```bash
mkdir -p ~/drone_ws/scenes ~/drone_ws/stage6
cp -r $REPO/data/experiment2_scenes/scenes/* ~/drone_ws/scenes/        # from section 1
cp -r $REPO/realmap/{experiment,analysis,docs,registration} ~/drone_ws/stage6/
# test: two B1 missions with 5 targets, no key
python3 $REPO/tools/make_local_freeze.py --stop-date 2027-12-31 --conditions B1 --targets 5 --seeds 301 311
# full experiment: the same command without --conditions, --targets and --seeds
```

`make_local_freeze.py` prints the command that starts the campaign. The driver stops when a file differs from the freeze.
The registered `freeze.json` cannot be used on another machine, because the two EGO-Swarm programs are compiled there, one
scene file has the site coordinates withheld and the registered stop date has passed. The script lists every difference.

### What a new simulation gives

Test on 23 December 2026 with a new build on Ubuntu 22.04 under WSL 2 (16 processor threads). These missions reached all targets.

| Mission (B1) | Assignments | Time, new / archived (s) | Logged path, new / archived (m) |
|---|---|---|---|
| Experiment 1, seed 1 | same | 36.8 / 37.6 | 93.9 / 95.4 |
| Experiment 1, seed 2 | same | 31.8 / 31.6 | 90.3 / 84.4 |
| Experiment 1, seed 3 | same | 33.2 / 50.4 | 89.5 / 93.0 |
| Experiment 2, agricultural site, 5 targets, seed 311 | same | 328.4 / 328.6 | 766.8 / 714.3 |
| Experiment 2, industrial site, 5 targets, seed 301 | same | 416.6 / 416.8 | 1205.9 / 1141.7 |

The plans were identical. In Stage 3, three missions gave identical plans, and one of them differed in the last assignment, because
the arrival times differed.

Use a native Ubuntu system or a virtual machine, not WSL 2, for distances. The simulator follows the system clock. On the test
machine the WSL 2 clock stepped back by about 1.2 s every 25 s or so, which probably made the drones repeat short parts of their paths:
in Experiment 2 the logged path was 5 to 7% longer than the path through the positions stored every 5 s. In the archived
runs of Experiment 2 this difference is 0.5% (median) and at most 1.4%.

## 3. Time and cost of the original campaigns

| Campaign | Runs | Duration | API cost (USD) |
|---|---|---|---|
| Stage 4 | 180 | about 4 h | 0.07 |
| Stage 5, closed loop | 2,100 | 2 to 5 November 2026 | 14.00 |
| Stage 5, replay | 11,785 requests | 4 to 10 h | 35.44 |
| Stage 6 | 798 | 30 November to 6 December 2026 | 16.81 |

Costs are those of the analyzed runs.
