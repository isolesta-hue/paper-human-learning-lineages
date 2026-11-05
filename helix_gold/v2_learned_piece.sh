#!/bin/bash
# One queue piece of the learned baselines on sealed exam v2 (< 2 h, one core): new lives start only in the first 85 minutes.
V=/home/user/recursive-improvement-experiment
cd /home/user/shared-curriculum
export PYTHONDONTWRITEBYTECODE=1
export RIE_DEADLINE=$(( $(date +%s) + 5100 ))
n_main=$(ls $V/exam_day_v2/learned_main/done 2>/dev/null | wc -l)
if [ "$n_main" -lt 30 ]; then ED=exam/v2; OUT=$V/exam_day_v2/learned_main; else ED=exam/v2_shuffle; OUT=$V/exam_day_v2/learned_shuffle; fi
echo "=== learned piece $(date -u +%FT%TZ) edition $ED (main done $n_main)" >> $V/exam_day_v2/learned.log
python3 $V/learned_pieces.py $ED $OUT >> $V/exam_day_v2/learned.log 2>&1
echo "=== learned piece end $(date -u +%FT%TZ) exit $?" >> $V/exam_day_v2/learned.log
tail -3 $V/exam_day_v2/learned.log
