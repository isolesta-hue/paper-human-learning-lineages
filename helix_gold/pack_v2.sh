#!/bin/bash
# Pack Dami's sealed-exam v2 answers for the repository (v1's form, commit 8a708381): per life `gzip -n` (no name, no time,
# so the .gz bytes depend only on the answers), SHA256SUMS of the plain files, the run records and the piece log.
# Main edition -> exam_answers/v2/, shuffle edition -> exam_answers/v2_shuffle/. Run only when all 40 lives are done;
# the README in each folder is written by hand afterwards (v1's form: exam_answers/v1/README.md). Nothing is committed here.
set -euo pipefail
cd /home/user/recursive-improvement-experiment
for part in main shuffle; do
  src=exam_day_v2/$part
  if [ "$part" = main ]; then dst=exam_answers/v2; n=30; else dst=exam_answers/v2_shuffle; n=10; fi
  have=$(ls $src/answers/life_*.jsonl | wc -l)
  [ "$have" -eq "$n" ] || { echo "$part: $have of $n lives -- stop"; exit 1; }
  [ ! -e "$dst" ] || { echo "$dst already exists -- stop"; exit 1; }
  mkdir -p "$dst/runs"
  for f in $src/answers/life_*.jsonl; do gzip -n -c "$f" > "$dst/$(basename "$f").gz"; done
  (cd $src/answers && sha256sum life_*.jsonl) > "$dst/SHA256SUMS"
  cp $src/runs/life_*.json "$dst/runs/"
  # check: unzip into a scratch folder and compare with SHA256SUMS
  tmp=$(mktemp -d)
  for g in "$dst"/life_*.jsonl.gz; do gzip -dc "$g" > "$tmp/$(basename "$g" .gz)"; done
  (cd "$tmp" && sha256sum -c --quiet "$OLDPWD/$dst/SHA256SUMS") && echo "$part: $n lives packed, unzipped copies match SHA256SUMS"
  rm -rf "$tmp"
done
cp exam_day_v2/piece.log exam_answers/v2/piece.log
du -sh exam_answers/v2 exam_answers/v2_shuffle
