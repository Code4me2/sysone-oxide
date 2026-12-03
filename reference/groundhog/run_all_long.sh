#!/usr/bin/env bash
# Every L1 long-context reference run (docs/L1-long.md): the long set (build_long_set.py) through R1's harness in its
# long-context mode (run.py --set long), W4A4 QDQ (gh_long_*) and bf16 (bf_long_*), each path in GPU-locked chunks
# (run_chunks.sh; one chunk per path: MAX_SECONDS is large so every run's parts share one harness hash), then the
# diagnostics that show what the gates reject, then the gate report.
#   python -I reference/groundhog/build_long_set.py          # once (CPU)
#   bash reference/groundhog/run_all_long.sh                 # GPU time: docs/L1-long.md
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
PY=${PY:-/home/velvet/Desktop/sysone-ref/venv-groundhog/bin/python}
MS=${MAX_SECONDS:-100000}
# 131k-token forwards peak at ~105 GB of 128: avoid allocator fragmentation (numerics are unaffected)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# The records whose branches are <= 32,768 tokens (requests <= 33,150): the only ones whose per_question_batched
# forward (every branch as one padded batch, no cache) fits in GB10's 128 GB (lb-32k: 86 GB peak; 64k records
# would need ~120 GB, 131k ones far more).
# GPU budget: per_question (one full forward per branch, no cache) costs ~28 min per 130k-token record in bf16, so it
# runs on the records up to 65,536 tokens; the run-to-run rerun covers those <= 32k plus one 131k record.
SUB=ledgar-8k,lb-16k,lbsuf-16k,lb-32k,ledgar-32k
SUB64=$SUB,lb-64k,ledgar-64k
SUBR2=$SUB,ledgar-128k
R=("gh_long_batched batched qdq" "bf_long_batched batched bf16"
   "gh_long_sequential sequential qdq" "bf_long_sequential sequential bf16"
   "gh_long_perq per_question qdq --only $SUB64" "bf_long_perq per_question bf16 --only $SUB64"
   "gh_long_perq_bN per_question_batched qdq --only $SUB" "bf_long_perq_bN per_question_batched bf16 --only $SUB"
   "gh_long_batched_r2 batched qdq --only $SUBR2" "bf_long_batched_r2 batched bf16 --only $SUBR2")
for r in "${R[@]}"; do
  set -- $r
  n=$1; p=$2; w=$3; shift 3
  bash "$HERE/run_chunks.sh" long "$n" --path "$p" --weights "$w" --max-seconds "$MS" "$@"
done
# diagnostics (not reference paths): the gates must reject them
bash "$HERE/run_chunks.sh" long gh_long_diag_causal --path batched --attention causal --only "$SUB" --max-seconds "$MS"
bash "$HERE/run_chunks.sh" long gh_long_diag_win1536 --path batched --sliding-window 1536 --only "$SUB" --max-seconds "$MS"
bash "$HERE/run_chunks.sh" long gh_long_diag_win1025 --path batched --sliding-window 1025 --only "$SUB" --max-seconds "$MS"
bash "$HERE/run_chunks.sh" long gh_long_diag_trunc32k --path batched --truncate-branch 32768 --max-seconds "$MS"
"$PY" -I "$HERE/gates_long.py"
