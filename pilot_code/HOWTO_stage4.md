# วิธีติดตั้งและรัน Stage 4

ไฟล์ในโฟลเดอร์นี้เป็นไฟล์เต็มที่แก้แล้ว วางทับของเดิมได้เลย โครงสร้างโฟลเดอร์ตรงกับ `~/drone_ws/src/llm_orchestrator/`

## 1. สำรองของเดิมด้วย git (ทำก่อนวางทับ)
```bash
cd ~/drone_ws/src/llm_orchestrator
git status            # ต้องไม่มีไฟล์ค้าง ถ้ามีให้ commit ก่อน
git tag stage3-final  # จุดย้อนกลับของ Stage 3
```

## 2. วางไฟล์ทับ (คัดลอกจากโฟลเดอร์แชร์)
```bash
SRC=/mnt/share/stage4_code/llm_orchestrator
DST=~/drone_ws/src/llm_orchestrator
cp $SRC/llm_orchestrator/*.py      $DST/llm_orchestrator/
cp $SRC/scripts/run_campaign.py    $DST/scripts/
cp $SRC/config/stage4.yaml         $DST/config/
cp $SRC/docs/PREREG_stage4.md      $DST/docs/
mkdir -p $DST/tests_stage4 && cp $SRC/tests_stage4/*.py $DST/tests_stage4/
cd $DST && git diff --stat
```
ถ้ายังไม่ได้เมานต์โฟลเดอร์แชร์หลังรีสตาร์ต VM ให้รัน `sudo vmhgfs-fuse .host:/ /mnt/hgfs -o allow_other,uid=$(id -u),gid=$(id -g)` ก่อน

## 3. build
```bash
cd ~/drone_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select llm_orchestrator && source install/setup.bash
```

## 4. ตรวจก่อนรัน (ไม่ใช้ ROS ไม่เรียก API)
```bash
cd ~/drone_ws/src/llm_orchestrator
python3 -c "import sys; sys.path.insert(0,'.'); from llm_orchestrator import scenario as S; c=S.load_config('config/stage4.yaml'); print(S.build_run_plan(1,'S4','B1',c)['events'])"
```
ผลที่ควรได้คือ
`[{'type': 'S4_range_limits', 't': 16.32, 'k': 2, 'limits': [{'drone_id': 0, 'range_limit': 14.961}, {'drone_id': 2, 'range_limit': 13.576}]}]`

ไฟล์ใน `tests_stage4/` เป็นชุดทดสอบที่ใช้ตรวจโค้ดนี้แล้ว (ต้องแก้ path ด้านบนของแต่ละไฟล์ก่อนรันบน VM) ไม่จำเป็นต้องรันเพื่อใช้งาน

## 5. อนุมัติ pre-registration แล้ว commit
อ่าน `docs/PREREG_stage4.md` ให้อาจารย์ที่ปรึกษาเห็นชอบ แล้ว
```bash
cd ~/drone_ws/src/llm_orchestrator
git add -A && git commit -m "Stage 4: S4 per-drone range limits, PROPOSAL logging, requery guard, prereg"
git log -1 --format=%H
```

## 6. smoke test (seed 61, 62 ไม่ใช้วิเคราะห์)
```bash
cd ~/drone_ws
python3 src/llm_orchestrator/scripts/run_campaign.py \
  --config src/llm_orchestrator/config/stage4.yaml \
  --scenarios S4 --seeds 61,62 --requery-guard \
  --runs-dir ~/drone_ws/runs_s4_smoke
```
ใช้เวลาราว 15 นาที ตรวจ 3 ข้อตาม PREREG หัวข้อ 8 ข้อ 2 เท่านั้น
```bash
grep -l S4_range_limits ~/drone_ws/runs_s4_smoke/*/events.csv | wc -l      # ควรได้ 6
grep -c PROPOSAL ~/drone_ws/runs_s4_smoke/{Proposed,B2}_*/events.csv          # ควรมากกว่า 0 ทุกไฟล์
head -1 ~/drone_ws/runs_s4_smoke/run_summary.csv | tr , '\n' | tail -8      # คอลัมน์ใหม่ 8 ตัว
```

## 7. full run (seed 1 ถึง 60, 180 รอบ ราว 7–8 ชั่วโมง)
```bash
cd ~/drone_ws
nohup python3 src/llm_orchestrator/scripts/run_campaign.py \
  --config src/llm_orchestrator/config/stage4.yaml \
  --scenarios S4 --seeds $(seq -s, 1 60) --requery-guard \
  --runs-dir ~/drone_ws/runs_s4_full > ~/s4_campaign.log 2>&1 &
tail -f ~/s4_campaign.log
```
ใช้ runs-dir ใหม่ทุกครั้ง เพราะ run_campaign.py ลบ run_summary.csv เดิมในโฟลเดอร์นั้นตอนเริ่ม

## 8. ส่งผลกลับ
```bash
rsync -a ~/drone_ws/runs_s4_full/ /mnt/share/stage4_data/runs_s4_full/ --exclude swarm.log
```
(ไม่ส่ง swarm.log เพราะไฟล์ใหญ่ และไม่ใช้ในการคำนวณตัวชี้วัด)

## ผลลัพธ์ที่ได้
- `runs_s4_full/run_summary.csv` 1 แถวต่อรอบ มีคอลัมน์ใหม่ท้ายตาราง
- `runs_s4_full/attempts_log.csv` ทุก attempt
- `runs_s4_full/<run>/events.csv` มีแถว PROPOSAL และ ASSIGN ที่มี range_violation
