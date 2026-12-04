#!/usr/bin/env bash
# The groundhog-1 long-context eval gate ([groundhog_long.qdq.eval], docs/L1-long.md) on the sysone server: start
# `sysone --engine nvfp4 --model <groundhog-1-nvfp4>` (the production defaults of src/main.rs and the checkpoint
# profile, which must admit 131,072-token branches and the set's 163,849-token request) under scripts/gpu.sh, wait
# for /health, POST the 10 long requests with eval_long_sysone.py, stop the server; then merge and apply the gate (CPU).
#   NAME=sysone_g2e_long_fp4 bash reference/groundhog/run_sysone_long.sh
#   SYSONE_G4_FP4_GEMM=qdq NAME=sysone_g2e_long_qdq HARNESS=sysone_g2e_long_qdq bash reference/groundhog/run_sysone_long.sh
#     (HARNESS: also compare the served slot logits with tests/groundhog_long_gates.rs's alone run of that name;
#     SYSONE_G4_* variables, e.g. SYSONE_G4_PROFILE, are passed to the server and recorded in build.json)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
REPO=$(cd "$HERE/../.." && pwd)
NAME=${NAME:-sysone_long}
PORT=${PORT:-8768}
MODEL=${SYSONE_G4_DIR:-/home/velvet/Desktop/hf_models/groundhog-1-nvfp4}
BIN=${SYSONE_BIN:-$REPO/target/release/sysone}
REF=${SYSONE_REF:-/home/velvet/Desktop/sysone-ref}
LOG=$REF/golden/dev/groundhog/candidates/$NAME
SERVER_ARGS=(--engine nvfp4 --model "$MODEL" --listen "127.0.0.1:$PORT" ${SERVER_EXTRA:-})

if [ "${1:-}" = "__chunk" ]; then  # runs under the GPU lock
  "$BIN" "${SERVER_ARGS[@]}" >>"$LOG/server.log" 2>&1 &
  SRV=$!
  trap 'kill -INT $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
  for _ in $(seq 1 1800); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
    kill -0 $SRV 2>/dev/null || { echo "server died; see $LOG/server.log"; exit 3; }
    sleep 1
  done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy after 1800 s"; exit 3; }
  python3 -I "$HERE/eval_long_sysone.py" --name "$NAME" --server "http://127.0.0.1:$PORT" --build "$LOG/build.json"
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
"$REPO/scripts/gpu.sh" bash "$0" __chunk 2>&1 | tee -a "$LOG/run.log" | tail -12
python3 -I "$HERE/eval_long_sysone.py" --name "$NAME" --merge ${HARNESS:+--harness "$HARNESS"}
