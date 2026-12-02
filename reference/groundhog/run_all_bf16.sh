#!/usr/bin/env bash
# Every B1 bf16 reference run (docs/B1.md): R1's paths and inputs on the unquantized checkpoint (run.py --weights
# bf16), each in GPU-locked chunks (run_chunks.sh), then the bf16-anchored gate report.
#   python -I reference/groundhog/bf16_view.py      # once: the bf16 reference model directory (CPU)
#   bash reference/groundhog/run_all_bf16.sh        # ~2 h of GPU on GB10
# bf_batched is the bf16 golden (served path); bf_batched_r2 repeats it in fresh processes (run-to-run drift).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
PY=${PY:-/home/velvet/Desktop/sysone-ref/venv-groundhog/bin/python}
R=("corpus bf_batched batched" "corpus bf_sequential sequential" "corpus bf_perq per_question"
   "corpus bf_perq_bN per_question_batched" "corpus bf_batched_r2 batched"
   "eval bf_eval_batched batched" "eval bf_eval_sequential sequential" "eval bf_eval_perq per_question"
   "eval bf_eval_perq_bN per_question_batched")
for r in "${R[@]}"; do
  set -- $r
  bash "$HERE/run_chunks.sh" "$1" "$2" --path "$3" --weights bf16 --max-seconds "${MAX_SECONDS:-2400}"
done
"$PY" -I "$HERE/gates_bf16.py"
