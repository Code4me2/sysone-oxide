#!/usr/bin/env bash
# Every R1 reference run, in order (each path in GPU-locked chunks, see run_chunks.sh), then the gates.
#   bash reference/groundhog/run_all.sh            # ~4-5 h of GPU on GB10
# gh_batched is the golden (served path); gh_batched_r2 repeats it in fresh processes (run-to-run drift).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
PY=${PY:-/home/velvet/Desktop/sysone-ref/venv-groundhog/bin/python}
R=("corpus gh_batched batched" "corpus gh_sequential sequential" "corpus gh_perq per_question"
   "corpus gh_perq_bN per_question_batched" "corpus gh_batched_r2 batched"
   "eval gh_eval_batched batched" "eval gh_eval_sequential sequential" "eval gh_eval_perq per_question"
   "eval gh_eval_perq_bN per_question_batched")
for r in "${R[@]}"; do
  set -- $r
  bash "$HERE/run_chunks.sh" "$1" "$2" --path "$3"
done
"$PY" -I "$HERE/gates.py"
