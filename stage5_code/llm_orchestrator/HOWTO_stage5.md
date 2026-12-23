# วิธีติดตั้งและรัน Stage 5 (ฉบับ Amendment A1 และ Deviation D1 ถึง D4)

## ขั้นที่เหลือ (ทำต่อจากที่ทำ smoke ไปแล้ว)
1. วางไฟล์ทับตามข้อ 1 ด้านล่าง (ไฟล์ชุดนี้รวม D1 ถึง D4 แล้ว)
2. build ใหม่และรันทดสอบ offline ตามข้อ 2 (ต้อง build ทุกครั้งที่วางไฟล์ เพราะ `ros2 run` ใช้ไฟล์ที่ติดตั้ง และ `run_stage5.sh` จะไม่เริ่มถ้าไฟล์ที่ติดตั้งไม่ตรงกับซอร์ส)
3. commit
```bash
cd ~/drone_ws/src/llm_orchestrator
git add -A && git commit -m "Stage 5 Deviations D1-D4 (pre-data)" && git tag stage5-run && git log -1 --format=%H
```
4. ตั้ง spending limit และเติมเครดิตตามข้อ 5
5. smoke ของ qwen ตามข้อ 6b (ไม่ผ่าน จึงใช้ mistral-small-3.2 ตาม Deviation D5 ซึ่งผ่านแล้ว)
6. ตรวจความพร้อมของเครื่อง (ส่งผลให้ผมดู)
```bash
df -h ~ ; du -sh ~/drone_ws/runs_s4_full ; ls ~/drone_ws/runs_s4_full | wc -l
gsettings set org.gnome.desktop.session idle-delay 0
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing'
```
   ฝั่ง Windows ตั้ง Sleep เป็น Never และปิดการรีสตาร์ตอัตโนมัติของ Windows Update ช่วง 3 วันนี้ (Pause updates)
7. ROS smoke ตามข้อ 7 แล้วส่งผลให้ผมตรวจ
8. รันจริงตามข้อ 8 หลังผมยืนยันผล smoke แล้วเท่านั้น

ไฟล์ในโฟลเดอร์นี้เป็นไฟล์เต็มที่แก้แล้ว วางทับของเดิมได้เลย โครงสร้างตรงกับ `~/drone_ws/src/llm_orchestrator/`
หลังรีสตาร์ต VM ทุกครั้งให้เมานต์โฟลเดอร์แชร์ก่อน `sudo vmhgfs-fuse .host:/ /mnt/hgfs -o allow_other,uid=$(id -u),gid=$(id -g)`

## 1. วางไฟล์ทับ
```bash
SRC=/mnt/share/stage5_code/llm_orchestrator
DST=~/drone_ws/src/llm_orchestrator
cp $SRC/llm_orchestrator/{allocator_llm,llm_client,metrics,orchestrator_node,prompts}.py $DST/llm_orchestrator/
cp $SRC/scripts/{run_campaign.py,smoke_stage5_api.py,replay_stage5.py,run_stage5.sh} $DST/scripts/
cp $SRC/config/stage5.yaml $DST/config/
cp $SRC/docs/PREREG_stage5.md $SRC/HOWTO_stage5.md $DST/docs/
mkdir -p $DST/analysis $DST/test && cp $SRC/analysis/analyze_stage5.py $DST/analysis/ && cp $SRC/test/*.py $DST/test/
cd $DST && git status --short
```
ผลที่ควรได้ คือไฟล์ M ได้แก่ `allocator_llm.py`, `llm_client.py`, `metrics.py`, `orchestrator_node.py`, `run_campaign.py`, `smoke_stage5_api.py`, `run_stage5.sh`, `stage5.yaml`, `PREREG_stage5.md`, `HOWTO_stage5.md` และไฟล์ทดสอบเดิมใน test/ ส่วน ?? ได้แก่ `replay_stage5.py`, `analysis/analyze_stage5.py`, `test/test_sdk_transport.py`, `test/test_replay_offline.py`, `test/test_analysis_offline.py`

## 2. build และตรวจแบบ offline (ไม่ใช้ simulator ไม่เรียก API ไม่เสียเงิน ราว 10 ถึง 15 นาที)
```bash
cd ~/drone_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select llm_orchestrator && source install/setup.bash
cd ~/drone_ws/src/llm_orchestrator
STAGE4_RUNS=~/drone_ws/runs_s4_full python3 test/test_stage5_offline.py
python3 test/test_sdk_transport.py
python3 test/test_campaign_offline.py 2>&1 | tail -1
python3 test/test_replay_offline.py 2>&1 | tail -1
python3 test/test_analysis_offline.py 2>&1 | grep PASS
```
ผลที่ควรได้ คำสั่งแรกจบด้วย `ALL OFFLINE CHECKS PASSED` และที่เหลือขึ้น `PASS` ทุกคำสั่ง ถ้า test_sdk_transport ขึ้น SKIP แปลว่าใน VM ไม่มีแพ็กเกจ openai ให้แจ้งผม

## 3. ตรวจสคริปต์วิเคราะห์กับข้อมูล Stage 4 (ไม่เสียเงิน)
```bash
mkdir -p /tmp/an4/runs && ln -sfn ~/drone_ws/runs_s4_full /tmp/an4/runs/A_B1 && ln -sfn ~/drone_ws/runs_s4_full /tmp/an4/runs/A_deepseek-chat
python3 analysis/analyze_stage5.py --config config/stage5.yaml --runs /tmp/an4/runs \
  --stage4-b1 ~/drone_ws/runs_s4_full --out /tmp/an4/out --models deepseek-chat --attempt final --skip-replay | grep -A3 "H5-1 (S4)"
```
ผลที่ควรได้ คือ `B2: 36/60` และ `p = 2.91e-11` ตรงกับผล Stage 4 (margin ในขั้นนี้เป็น 0 เพราะเทียบ B1 กับตัวเอง ไม่ใช่ค่าจริง)

## 4. อนุมัติ PREREG ฉบับที่ 2 แล้ว commit
ส่ง `docs/PREREG_stage5.md` ให้อาจารย์ที่ปรึกษา (หัวข้อ 12 สรุปสิ่งที่แก้จากฉบับที่ 1) พออนุมัติแล้ว
```bash
cd ~/drone_ws/src/llm_orchestrator
git add -A && git commit -m "Stage 5 Amendment A1: replay design, logging, retry policy, analysis script"
git tag stage5-prereg-A1 && git log -1 --format=%H
```

## 5. ตั้งงบที่ OpenRouter (แก้ตาม Deviation D3)
spending limit ไม่น้อยกว่า 85 USD และเติมเครดิตให้พอ (คาดว่าใช้จริงราว 65 USD เพดานที่สูงกว่ากันไว้ไม่ให้งานหยุดกลางทาง) ถ้ายังไม่ได้เปลี่ยน key ที่เคยหลุด ให้เปลี่ยนแล้วเขียนลง `~/.openrouter_key` (`chmod 600`)

## 6. smoke test สองชุด (ราว 1 ชั่วโมง ค่าใช้จ่ายรวมราว 1 ถึง 2 USD)
```bash
cd ~/drone_ws
python3 src/llm_orchestrator/scripts/smoke_stage5_api.py --config src/llm_orchestrator/config/stage5.yaml \
  --out ~/drone_ws/runs_s5/smoke_api
python3 src/llm_orchestrator/scripts/replay_stage5.py run --config src/llm_orchestrator/config/stage5.yaml \
  --out ~/drone_ws/runs_s5/replay --smoke | tail -40 > ~/drone_ws/runs_s5/replay_smoke_summary.txt
mkdir -p /mnt/share/stage5_data && cp ~/drone_ws/runs_s5/smoke_api/smoke_* ~/drone_ws/runs_s5/replay_smoke_summary.txt /mnt/share/stage5_data/
```
ส่งผลให้ผมตรวจตาม PREREG หัวข้อ 9 ข้อ 3 ถึง 5 ก่อนไปต่อ ถ้าเจอ `STOP: HTTP 401/402/403` แปลว่า key หรือเครดิตมีปัญหา

## 6b. smoke ของ qwen3-235b-2507 (Deviation D1, ราว 3 นาที ไม่ถึง 0.1 USD)
```bash
cd ~/drone_ws
python3 src/llm_orchestrator/scripts/smoke_stage5_api.py --config src/llm_orchestrator/config/stage5.yaml \
  --out ~/drone_ws/runs_s5/smoke_api_qwen --models qwen3-235b-2507 | tail -15
cp ~/drone_ws/runs_s5/smoke_api_qwen/smoke_summary.txt /mnt/share/stage5_data/smoke_summary_qwen.txt
```
ต้องขึ้น `qwen3-235b-2507  PASS` ถ้า FAIL ให้หยุดแล้วส่งผลมา (ตัวสำรองถัดไปคือ mistral-small-3.2)

## 7. ROS smoke test (seed 61 และ 62 ราว 40 ถึง 60 นาที)
```bash
cd ~/drone_ws && bash src/llm_orchestrator/scripts/run_stage5.sh smoke
grep -h -o 'status"": ""[a-z_]*' ~/drone_ws/runs_s5/smoke_ros/*/*/events.csv | sort | uniq -c
grep -h -o 'origin"": ""[a-z_]*' ~/drone_ws/runs_s5/smoke_ros/*/*/events.csv | sort | uniq -c
```

## 8. รันจริง
ใช้ tmux เพื่อให้รันต่อได้แม้ปิดหน้าต่าง (ถ้ายังไม่มี `sudo apt install tmux`)
```bash
tmux new -s s5
cd ~/drone_ws && S=src/llm_orchestrator/scripts/run_stage5.sh
bash $S A && bash $S states && bash $S replay
# ออกจาก tmux โดยงานยังรันอยู่ กด Ctrl+B แล้วกด D   กลับเข้าไปดู tmux attach -t s5
```
ลำดับคือ Part A (B1 และ 7 โมเดล ราว 47 ชั่วโมง) แล้วแช่แข็ง state แล้วจึง replay (ราว 4 ถึง 10 ชั่วโมง) replay ไม่รันพร้อม Part A เพื่อไม่ให้ไปรบกวน latency
บรรทัด sha256 ที่ขึ้นตอน `states` ให้จดไว้ (อยู่ใน `runs_s5/campaign_states.log` ด้วย)

ถ้า OpenRouter ล่มระหว่าง Part A สคริปต์จะรอ 10 นาทีแล้วรันต่อเอง (ไม่เกิน 6 ครั้ง) การหยุดแบบอื่นต้องรันใหม่เอง
ถ้าหยุดกลางทาง (VM รีสตาร์ต, Ctrl+C) ให้เมานต์โฟลเดอร์แชร์แล้วรันคำสั่งเดิมซ้ำ (เช่น `bash $S A && bash $S states && bash $S replay` ถ้า states ทำไปแล้วให้เริ่มที่ `bash $S replay`) งานที่เสร็จแล้วจะถูกข้าม ถ้าเจอข้อความ `STOP:` หรือ `STOPPED:` ให้ส่งข้อความนั้นให้ผมดูก่อนรันต่อ

ดูความคืบหน้า
```bash
tail -n 3 ~/drone_ws/runs_s5/campaign_A.log
cat ~/drone_ws/runs_s5/A_*/attempts_log.csv | grep -vc '^scenario'      # เต็ม 2,100
wc -l ~/drone_ws/runs_s5/replay/replay_calls.csv
```

## 9. ส่งผลกลับ
```bash
rsync -a --exclude swarm.log --exclude '_map_cache' ~/drone_ws/runs_s5/ /mnt/share/stage5_data/runs_s5/
```
ห้ามคัดลอก `~/.openrouter_key` ไปไว้ในโฟลเดอร์แชร์

## ผลลัพธ์ที่ได้
- `runs_s5/A_B1/`, `runs_s5/A_<model>/` ข้อมูล Part A (run_summary.csv, attempts_log.csv, โฟลเดอร์ต่อรอบที่มี events.csv, plan.json, raw_llm/)
- `runs_s5/replay/states.json` state ที่แช่แข็งไว้ และ `replay_calls.csv` หนึ่งแถวต่อคำขอ
- `runs_s5/provenance.txt` และ `pip_freeze_*.txt`
- หลังรัน `analysis/analyze_stage5.py --config config/stage5.yaml --runs ~/drone_ws/runs_s5 --stage4-b1 ~/drone_ws/runs_s4_full --out ~/drone_ws/runs_s5/analysis` จะได้ `results_stage5.txt` และตารางสรุป
