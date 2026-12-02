#!/usr/bin/env bash
# The groundhog-1 eval gate on the sysone server: start `sysone --engine nvfp4 --model <groundhog-1-nvfp4>` (the
# production defaults of src/main.rs and the checkpoint profile) under scripts/gpu.sh, wait for /health, POST the
# R1 eval subset with eval_sysone.py, stop the server; then merge and apply [groundhog.eval] (CPU).
#   bash reference/groundhog/run_sysone.sh                 # name sysone_g0
#   NAME=sysone_g0_x bash reference/groundhog/run_sysone.sh
#   SYSONE_G4_FP4_GEMM=fp4 NAME=sysone_g1_fp4 bash reference/groundhog/run_sysone.sh
#     (native-FP4 mode: [groundhog_bf16.eval] binds too, chosen from the server's /metrics nvfp4_gemm label;
#     SYSONE_G4_* variables are recorded in build.json; MERGE_EXTRA=--bf16 reports it for a qdq run)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
REPO=$(cd "$HERE/../.." && pwd)
NAME=${NAME:-sysone_g0}
PORT=${PORT:-8767}
MODEL=${SYSONE_G4_DIR:-/home/velvet/Desktop/hf_models/groundhog-1-nvfp4}
BIN=${SYSONE_BIN:-$REPO/target/release/sysone}
REF=${SYSONE_REF:-/home/velvet/Desktop/sysone-ref}
LOG=$REF/golden/dev/groundhog/candidates/$NAME
SERVER_ARGS=(--engine nvfp4 --model "$MODEL" --listen "127.0.0.1:$PORT" ${SERVER_EXTRA:-})

if [ "${1:-}" = "__chunk" ]; then  # runs under the GPU lock
  "$BIN" "${SERVER_ARGS[@]}" >>"$LOG/server.log" 2>&1 &
  SRV=$!
  trap 'kill -INT $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
  for _ in $(seq 1 1200); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
    kill -0 $SRV 2>/dev/null || { echo "server died; see $LOG/server.log"; exit 3; }
    sleep 1
  done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy after 1200 s"; exit 3; }
  python3 -I "$HERE/eval_sysone.py" --name "$NAME" --server "http://127.0.0.1:$PORT" --build "$LOG/build.json"
  exit 0
fi

mkdir -p "$LOG"
[ -x "$BIN" ] || { echo "build first: cargo build --release --bin sysone"; exit 1; }
python3 -I - "$LOG/build.json" "$(git -C "$REPO" rev-parse HEAD)" \
  "$(git -C "$REPO" status --porcelain --untracked-files=all -- src build.rs Cargo.toml Cargo.lock | wc -l)" \
  "$(sha256sum "$BIN" | cut -d' ' -f1)" "${SERVER_ARGS[*]}" "$MODEL" "$(env | grep '^SYSONE_G4_' | sort | tr '\n' ' ' || true)" <<'PY'
import json, sys
out, sha, dirty, bin_sha, args, model, g4env = sys.argv[1:]
json.dump({"git_sha": sha, "src_dirty_files": int(dirty), "binary_sha256": bin_sha,
           "server_args": args.replace(model, "<model>"), "model": model.rstrip("/").split("/")[-1],
           "env": g4env.split(), "tier": "dev (GB10)"}, open(out, "w"), indent=1)
PY
"$REPO/scripts/gpu.sh" bash "$0" __chunk 2>&1 | tee -a "$LOG/run.log" | tail -3
python3 -I "$HERE/eval_sysone.py" --name "$NAME" --merge ${MERGE_EXTRA:-}
