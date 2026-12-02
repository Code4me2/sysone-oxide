#!/usr/bin/env bash
# Run one groundhog reference path to completion in GPU-locked chunks (each `scripts/gpu.sh` call loads the model,
# ~4.5 min, runs ~20 min of requests, writes a part file and releases the lock), then merge the parts.
#   bash reference/groundhog/run_chunks.sh corpus gh_batched --path batched
#   bash reference/groundhog/run_chunks.sh eval gh_eval_perq --path per_question
#   bash reference/groundhog/run_chunks.sh corpus bf_batched --path batched --weights bf16     (B1)
set -euo pipefail
SET=$1; NAME=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd -P)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PY:-/home/velvet/Desktop/sysone-ref/venv-groundhog/bin/python}
LOG=${SYSONE_REF:-/home/velvet/Desktop/sysone-ref}/golden/dev/groundhog/logs
mkdir -p "$LOG"
for i in $(seq 1 40); do
  out=$("$REPO/scripts/gpu.sh" "$PY" -I "$HERE/run.py" --set "$SET" --name "$NAME" "$@" 2>&1 | tee -a "$LOG/$SET-$NAME.log" | tail -1)
  echo "[$NAME] $out"
  case "$out" in
    *"complete ("*|*" 0 left") break ;;
    wrote*) ;;
    *) echo "[$NAME] unexpected end of chunk; see $LOG/$SET-$NAME.log" >&2; exit 1 ;;
  esac
done
"$PY" -I "$HERE/run.py" --set "$SET" --name "$NAME" "$@" --merge
