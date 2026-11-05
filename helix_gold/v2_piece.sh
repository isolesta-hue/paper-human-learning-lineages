#!/bin/bash
# One queue piece of Dami's sealed-exam v2 answers (< 2 h): run_exam_day.py starts up to 3 lives in its first 5 minutes
# (RIE_DEADLINE), then waits for them; a finished life's answers are kept and skipped by the next piece. Main edition first
# (30 lives), then the shuffle edition (10 lives) -- the same runner and fingerprint, separate answer folders.
cd /home/user/recursive-improvement-experiment
export PYTHONDONTWRITEBYTECODE=1
export RIE_DEADLINE=$(( $(date +%s) + 300 ))
W=${1:-3}
n_main=$(ls exam_day_v2/main/answers/life_*.jsonl 2>/dev/null | wc -l)
if [ "$n_main" -lt 30 ]; then ED=/home/user/shared-curriculum/exam/v2; OUT=exam_day_v2/main
else ED=/home/user/shared-curriculum/exam/v2_shuffle; OUT=exam_day_v2/shuffle; fi
echo "=== piece $(date -u +%FT%TZ) workers $W edition $ED (main answers so far $n_main)" >> exam_day_v2/piece.log
python3 run_exam_day.py $ED $OUT $W --expect e94db3823e0b >> exam_day_v2/piece.log 2>&1
echo "=== piece end $(date -u +%FT%TZ) exit $?; main $(ls exam_day_v2/main/answers/life_*.jsonl 2>/dev/null | wc -l)/30, shuffle $(ls exam_day_v2/shuffle/answers/life_*.jsonl 2>/dev/null | wc -l)/10" >> exam_day_v2/piece.log
tail -3 exam_day_v2/piece.log
