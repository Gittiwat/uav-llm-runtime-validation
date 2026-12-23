#!/usr/bin/env bash
# Stage 5 preflight check (read-only, costs nothing; one free GET to OpenRouter
# for the key's credit/limit). Run in the Ubuntu VM after copying the files,
# building and committing:
#
#   bash /mnt/share/stage5_code/preflight_stage5.sh 2>&1 | tee /mnt/share/stage5_data/preflight.txt
#
# Prints PASS / WARN / FAIL per item and never prints the API key.
set -uo pipefail

WS="${WS:-$HOME/drone_ws}"
PKG="$WS/src/llm_orchestrator"
OUT="${OUT:-$WS/runs_s5}"
SRC="${SRC:-/mnt/share/stage5_code/llm_orchestrator}"
KEY="$HOME/.openrouter_key"
NF=0; NW=0
pass() { echo "PASS  $*"; }
warn() { echo "WARN  $*"; NW=$((NW + 1)); }
fail() { echo "FAIL  $*"; NF=$((NF + 1)); }

echo "=== Stage 5 preflight $(date -Is) host=$(hostname)"

# 1. shared folder and the copied files
if [ -d "$SRC" ]; then pass "shared folder mounted ($SRC)"; else fail "shared folder not mounted: $SRC"; fi
FILES="llm_orchestrator/allocator_llm.py llm_orchestrator/llm_client.py llm_orchestrator/metrics.py
llm_orchestrator/orchestrator_node.py llm_orchestrator/prompts.py scripts/run_campaign.py
scripts/smoke_stage5_api.py scripts/replay_stage5.py scripts/run_stage5.sh config/stage5.yaml
analysis/analyze_stage5.py docs/PREREG_stage5.md test/sim_harness.py test/test_stage5_offline.py"
bad=""
for f in $FILES; do
  cmp -s "$SRC/$f" "$PKG/$f" || bad="$bad $f"
done
if [ -z "$bad" ]; then pass "all 14 Stage 5 files in src are identical to the delivered copy"
else fail "src differs from the delivered copy:$bad (copy again, HOWTO step 1)"; fi
grep -q '^\*\*D4 ' "$PKG/docs/PREREG_stage5.md" && pass "PREREG contains Deviation D4" \
  || fail "PREREG has no D4 entry (old file?)"

# 2. git
if [ -z "$(git -C "$PKG" status --porcelain 2>/dev/null)" ]; then
  pass "git tree clean, HEAD $(git -C "$PKG" rev-parse --short HEAD) \"$(git -C "$PKG" log -1 --format=%s)\""
else
  fail "uncommitted changes:"; git -C "$PKG" status --short
fi

# 3. installed package == source (ros2 run uses the installed copy)
INST=$(cd / && bash -c "source /opt/ros/humble/setup.bash >/dev/null 2>&1; source '$WS/install/setup.bash' >/dev/null 2>&1; python3 -c 'import os, llm_orchestrator; print(os.path.dirname(os.path.realpath(llm_orchestrator.__file__)))'" 2>/dev/null || true)
[ -z "$INST" ] && INST=$(find "$WS/install/llm_orchestrator" -type d -path '*site-packages/llm_orchestrator' 2>/dev/null | head -1)
if [ -z "$INST" ]; then fail "llm_orchestrator not built (colcon build --packages-select llm_orchestrator)"
else
  bad=""
  for f in "$PKG"/llm_orchestrator/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || bad="$bad $(basename "$f")"; done
  if [ -z "$bad" ]; then pass "installed package matches source ($INST)"
  else fail "installed copy differs:$bad (colcon build again)"; fi
fi

# 4. ROS and simulator
if [ -f /opt/ros/humble/setup.bash ]; then pass "ROS 2 Humble present"; else fail "no /opt/ros/humble"; fi
EP=$(bash -c "source /opt/ros/humble/setup.bash >/dev/null 2>&1; source '$WS/install/setup.bash' >/dev/null 2>&1; ros2 pkg prefix ego_planner" 2>/dev/null)
if [ -n "$EP" ]; then pass "ego_planner package found ($EP)"; else fail "ego_planner package not found"; fi
LEFT=$(pgrep -fl 'orchestrator_node|ego_planner_node|quadrotor_simulator|random_forest' | grep -v pgrep || true)
if [ -z "$LEFT" ]; then pass "no leftover sim/orchestrator processes"; else warn "leftover processes (they are killed at start):"; echo "$LEFT"; fi

# 5. Python packages
python3 - <<'EOF'
import importlib
want = {'openai': '2.43.0', 'numpy': None, 'scipy': None, 'pandas': None, 'yaml': None}
for m, v in want.items():
    try:
        mod = importlib.import_module(m)
        ver = getattr(mod, '__version__', '?')
        if v and ver != v:
            print(f"WARN  {m} {ver} (tests were run with {v})")
        else:
            print(f"PASS  {m} {ver}")
    except Exception as e:
        print(f"FAIL  python package {m} missing ({e})")
EOF

# 6. API key: present, private, not in the shared folder, credit and limit
if [ -f "$KEY" ]; then
  perm=$(stat -c %a "$KEY")
  [ "$perm" = "600" ] && pass "key file present, mode 600" || warn "key file mode $perm (run chmod 600 $KEY)"
  KPAT='sk-or-v1-[0-9a-f]{20}'     # a real key; this line itself does not match
  KDIRS="/mnt/share/stage5_code /mnt/share/stage5_data /mnt/share/stage4_code"
  if grep -rIlEq "$KPAT" $KDIRS 2>/dev/null; then
    fail "an OpenRouter key string is inside the shared folder:"; grep -rIlE "$KPAT" $KDIRS 2>/dev/null
  else pass "no key string in the shared stage folders"; fi
  RESP=$(curl -s --max-time 20 -H @<(printf 'Authorization: Bearer %s\n' "$(tr -d '\n\r ' < "$KEY")") https://openrouter.ai/api/v1/key)
  python3 - "$RESP" <<'EOF'
import json, sys
try:
    d = json.loads(sys.argv[1]).get('data') or {}
except Exception:
    print('FAIL  OpenRouter /key did not answer with JSON:', sys.argv[1][:200]); sys.exit()
if not d:
    print('FAIL  OpenRouter /key returned no data (bad key?):', sys.argv[1][:200]); sys.exit()
lim, use, rem = d.get('limit'), d.get('usage'), d.get('limit_remaining')
print(f"INFO  key usage so far ${use}, key limit {lim}, remaining {rem}, free tier {d.get('is_free_tier')}")
if lim is not None and rem is not None and float(rem) < 70:
    print(f"FAIL  key limit remaining ${float(rem):.2f} < $70 (expected spend about $65, raise the limit)")
elif lim is not None:
    print(f"PASS  key limit remaining ${float(rem):.2f}")
else:
    print("PASS  key has no per-key limit (account credit is the cap, see next line)")
EOF
  RESP2=$(curl -s --max-time 20 -H @<(printf 'Authorization: Bearer %s\n' "$(tr -d '\n\r ' < "$KEY")") https://openrouter.ai/api/v1/credits)
  python3 - "$RESP2" <<'EOF'
import json, sys
try:
    d = json.loads(sys.argv[1]).get('data') or {}
    tc, tu = float(d['total_credits']), float(d['total_usage'])
    left = tc - tu
    tag = 'PASS' if left >= 70 else 'FAIL'
    print(f"{tag}  account credit left ${left:.2f} (purchased ${tc:.2f}, used ${tu:.2f}); need >= $70")
except Exception:
    print('WARN  could not read /credits (check the balance on openrouter.ai by hand):', sys.argv[1][:160])
EOF
else
  fail "no key file $KEY"
fi

# 7. disk, memory, time, sleep
AV=$(df -Pk "$HOME" | awk 'NR==2{print $4}')
S4="$WS/runs_s4_full"
if [ -d "$S4" ]; then
  n4=$(find "$S4" -mindepth 1 -maxdepth 1 -type d | wc -l)
  k4=$(du -sk "$S4" | cut -f1)
  per=$(( k4 / (n4 > 0 ? n4 : 1) ))
  need=$(( per * 2200 * 12 / 10 ))
  echo "INFO  Stage 4: $n4 run dirs, $((k4/1024)) MB, about $((per/1024)) MB per run; Part A needs about $((need/1024/1024)) GB; free $((AV/1024/1024)) GB"
  [ "$AV" -gt "$need" ] && pass "enough disk for Part A" || fail "not enough disk: free $((AV/1024/1024)) GB < needed $((need/1024/1024)) GB"
else
  warn "no $S4 to size runs; free disk $((AV/1024/1024)) GB"
fi
echo "INFO  memory: $(free -h | awk '/Mem/{print $2" total, "$7" available"}'), cpus $(nproc)"
timedatectl 2>/dev/null | grep -q 'synchronized: yes' && pass "clock synchronized (NTP)" || warn "clock not NTP-synchronized"
if command -v gsettings >/dev/null; then
  idle=$(gsettings get org.gnome.desktop.session idle-delay 2>/dev/null)
  slp=$(gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 2>/dev/null)
  if [ "$slp" = "'nothing'" ]; then pass "Ubuntu auto-suspend off ($slp, idle-delay $idle)"
  else warn "Ubuntu auto-suspend is $slp (gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing')"; fi
fi
command -v tmux >/dev/null && pass "tmux installed" || fail "tmux missing (sudo apt install tmux)"

# 8. run folders: nothing from a real run yet, smoke results present
if ls -d "$OUT"/A_* >/dev/null 2>&1; then warn "Part A folders already exist (resume will continue them):"; ls -d "$OUT"/A_*
else pass "no Part A data yet"; fi
[ -f "$OUT/replay/states.json" ] && warn "states.json already exists" || pass "no frozen states yet"
[ -f "$OUT/replay/smoke/replay_calls.csv" ] && pass "replay smoke CSV present (used for the replay budget check)" \
  || fail "missing $OUT/replay/smoke/replay_calls.csv (the replay budget check needs it)"
if [ -f "$OUT/smoke_api_mistral/smoke_summary.txt" ]; then
  grep -q 'mistral-small-3.2 *PASS' "$OUT/smoke_api_mistral/smoke_summary.txt" && pass "mistral smoke PASS (D5)" \
    || fail "mistral smoke did not PASS (see $OUT/smoke_api_mistral/smoke_summary.txt)"
else fail "mistral smoke not found ($OUT/smoke_api_mistral)"; fi
grep -q '^\*\*D5 ' "$PKG/docs/PREREG_stage5.md" && pass "PREREG contains Deviation D5" || fail "PREREG has no D5 entry"
grep -q '^\*\*D6 ' "$PKG/docs/PREREG_stage5.md" && pass "PREREG contains Deviation D6" || fail "PREREG has no D6 entry"
grep -q "preempted=True" "$PKG/llm_orchestrator/orchestrator_node.py" && pass "orchestrator has the D6 fix" || fail "orchestrator_node.py has no D6 fix (old file?)"
M5=$(python3 -c "import yaml; print(' '.join(yaml.safe_load(open('$PKG/config/stage5.yaml'))['replay']['main_profiles']))" 2>/dev/null)
grep -q "mistral-small-3.2" <<< "$M5" && ! grep -q "qwen" <<< "$M5" && pass "replay models: $M5" || fail "replay.main_profiles not updated for D5: $M5"
grep -q 'gpt-4.1-mini mistral-small-3.2 llama' "$PKG/scripts/run_stage5.sh" && pass "run_stage5.sh models updated for D5" || fail "run_stage5.sh still lists the old models"
if ls "$OUT"/smoke_ros/*/attempts_log.csv >/dev/null 2>&1; then
  echo "INFO  ROS smoke attempts per model:"; for f in "$OUT"/smoke_ros/*/attempts_log.csv; do
    echo "      $(basename "$(dirname "$f")"): $(($(wc -l < "$f") - 1)) attempts, ok=$(awk -F, 'NR>1{s+=$8} END{print s+0}' "$f")"; done
else warn "ROS smoke not run yet (HOWTO 7)"; fi

echo "=== summary: $NF FAIL, $NW WARN"
[ "$NF" -eq 0 ] && echo "No FAIL items." || echo "Fix every FAIL before run_stage5.sh A."
