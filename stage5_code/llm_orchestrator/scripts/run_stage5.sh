#!/usr/bin/env bash
# Stage 5 campaign driver (docs/PREREG_stage5.md, Amendment A1; docs/HOWTO_stage5.md).
#
#   bash src/llm_orchestrator/scripts/run_stage5.sh smoke    # ROS smoke, seeds 61-62
#   bash src/llm_orchestrator/scripts/run_stage5.sh A        # Part A: B1 + 7 models, closed loop
#   bash src/llm_orchestrator/scripts/run_stage5.sh states   # after A: freeze the replay state set
#   bash src/llm_orchestrator/scripts/run_stage5.sh replay   # after states: Part B replay (API only)
#
# Safe to stop (Ctrl+C) and start again with the same command: campaign calls
# use --resume (every attempt is recorded as it ends) and the replay skips
# finished requests. Part A runs seeds in blocks of 10; in each block B1 runs
# first, then the models in an order rotated per block, so slow drift in the
# simulator or in provider behaviour is spread over conditions and models. The
# replay runs AFTER Part A so that its API traffic cannot change Part A
# latencies. Refuses to run on a dirty git tree, so every result maps to one
# commit.
set -euo pipefail

WS="${WS:-$HOME/drone_ws}"
PKG="$WS/src/llm_orchestrator"
CFG="$PKG/config/stage5.yaml"
OUT="${OUT:-$WS/runs_s5}"
MAPC="$OUT/_map_cache"
read -r -a MODELS <<< "${MODELS:-deepseek-chat deepseek-v4-pro claude-sonnet-4.6 gpt-4.1-mini mistral-small-3.2 llama-3.3-70b gpt-oss-120b}"   # D1, D5: gemini -> qwen (failed smoke) -> mistral
PART="${1:?usage: run_stage5.sh smoke|A|states|replay}"

if [ -n "$(git -C "$PKG" status --porcelain)" ]; then
  echo "STOP: uncommitted changes in $PKG (git status). Commit or restore them first."
  git -C "$PKG" status --short
  exit 3
fi
# ros2 run executes the INSTALLED package, so it must match the committed source
# (the module path is resolved the way the node resolves it, so --symlink-install works too)
INST=$(cd / && bash -c "source /opt/ros/humble/setup.bash >/dev/null 2>&1; source '$WS/install/setup.bash' >/dev/null 2>&1; python3 -c 'import os, llm_orchestrator; print(os.path.dirname(os.path.realpath(llm_orchestrator.__file__)))'" 2>/dev/null || true)
if [ -z "$INST" ]; then
  INST=$(find "$WS/install/llm_orchestrator" -type d -path '*site-packages/llm_orchestrator' 2>/dev/null | head -1)
fi
if [ -z "$INST" ]; then
  echo "STOP: llm_orchestrator is not built. Run: cd $WS && colcon build --packages-select llm_orchestrator"
  exit 4
fi
for f in "$PKG"/llm_orchestrator/*.py; do
  if ! cmp -s "$f" "$INST/$(basename "$f")"; then
    echo "STOP: installed $(basename "$f") differs from the committed source."
    echo "      Run: cd $WS && colcon build --packages-select llm_orchestrator && source install/setup.bash"
    exit 4
  fi
done

mkdir -p "$OUT"
LOG="$OUT/campaign_${PART}.log"
RC=(python3 "$PKG/scripts/run_campaign.py" --config "$CFG" --requery-guard
    --max-retries 2 --resume --map-cache "$MAPC" --llm-timeout 25)

echo "=== $(date -Is) part=$PART commit=$(git -C "$PKG" rev-parse HEAD) models=${MODELS[*]}" \
  >> "$OUT/provenance.txt"
pip3 freeze > "$OUT/pip_freeze_$(date +%Y%m%d_%H%M%S).txt"

rotate() {   # rotate MODELS left by $1 positions -> ROT array
  local k=$(( $1 % ${#MODELS[@]} ))
  ROT=("${MODELS[@]:$k}" "${MODELS[@]:0:$k}")
}

run() { echo ">>> $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

# Part A call; an outage stop (exit 75, attempt left unrecorded) is rerun after
# a 10 min pause, at most 6 times. Every other stop ends the script.
run_retry() {
  local tries=0 rc
  while true; do
    set +e; run "$@"; rc=$?; set -e
    if [ "$rc" -eq 75 ] && [ "$tries" -lt 6 ]; then
      tries=$((tries + 1))
      echo "=== $(date -Is) outage stop, waiting 10 min then rerunning ($tries/6)" | tee -a "$LOG"
      sleep "${OUTAGE_WAIT:-600}"
      continue
    fi
    return "$rc"
  done
}

BLOCKS=("S0,S1,S2,S3 1 10" "S0,S1,S2,S3 11 20"
        "S4 1 10" "S4 11 20" "S4 21 30" "S4 31 40" "S4 41 50" "S4 51 60")

case "$PART" in
  smoke)
    for m in "${MODELS[@]}"; do
      run "${RC[@]}" --conditions Proposed,B2 --scenarios S4 --seeds 61,62 \
          --llm-model "$m" --prompt-variant P0 --runs-dir "$OUT/smoke_ros/${m}_P0"
    done
    ;;
  A)
    i=0
    for b in "${BLOCKS[@]}"; do
      read -r sc s0 s1 <<< "$b"
      seeds=$(seq -s, "$s0" "$s1")
      run_retry "${RC[@]}" --conditions B1 --scenarios "$sc" --seeds "$seeds" \
          --runs-dir "$OUT/A_B1"
      rotate "$i"
      for m in "${ROT[@]}"; do
        run_retry "${RC[@]}" --conditions Proposed,B2 --scenarios "$sc" --seeds "$seeds" \
            --llm-model "$m" --prompt-variant P0 --runs-dir "$OUT/A_${m}"
      done
      i=$((i + 1))
    done
    ;;
  states)
    if [ -f "$OUT/replay/states.json" ]; then
      echo "states already frozen: $OUT/replay/states.json (sha256 $(sha256sum "$OUT/replay/states.json" | cut -c1-64))" | tee -a "$LOG"
    else
      run python3 "$PKG/scripts/replay_stage5.py" build --config "$CFG" \
          --b1-runs "$OUT/A_B1" --out "$OUT/replay/states.json"
    fi
    ;;
  replay)
    run python3 "$PKG/scripts/replay_stage5.py" run --config "$CFG" \
        --states "$OUT/replay/states.json" --out "$OUT/replay"
    ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo "=== $(date -Is) part=$PART finished" | tee -a "$LOG" >> "$OUT/provenance.txt"
