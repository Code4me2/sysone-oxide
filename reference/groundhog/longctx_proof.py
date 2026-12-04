"""L1 (docs/L1-long.md): proof that the long-context mode (longctx.py) computes exactly what the stock reference
computes, at the lengths where the stock dense-mask path fits in memory; plus time and peak memory per length.

    scripts/gpu.sh venv-groundhog/bin/python -I reference/groundhog/longctx_proof.py --weights bf16 \
        --ids ledgar-8k,lbsuf-16k,lb-16k,lb-32k --out <sysone-ref>/golden/dev/groundhog/long/proof/bf16.json

For every record and every reference path (batched, sequential, per_question, per_question_batched), three runs of
qev's own `decide()` (debug diagnostics = the slot logits of every branch):
  stock    longctx disabled: transformers' dense masks and single SDPA calls (the reference as R1/B1 ran it);
  verify   longctx enabled with verify=True: every chunked attention call is also run the stock way, its lazily
           built mask is compared with stock `sdpa_mask`'s dense mask (torch.equal) and its output with the stock
           output (torch.equal); every block-wise MoE combine is compared with the stock experts forward
           (torch.equal); any difference raises;
  chunked  longctx enabled, verify off: the mode the long-context runs use. Its slot logits must equal stock's
           bit for bit.
`--timing-only` runs `chunked` alone (for lengths where the stock path does not fit), recording seconds and peak
GPU memory.

The proof files (<sysone-ref>/golden/dev/groundhog/long/proof/*.json) are recorded with their sha256 under
`long/proof` in tests/golden/dev/groundhog/manifest.json, as the runs and taps are: after every run, or alone with

    venv-groundhog/bin/python -I reference/groundhog/longctx_proof.py --record-manifest
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval"))
import ghref  # noqa: E402
import longctx  # noqa: E402

PATHS = ("batched", "sequential", "per_question", "per_question_batched")
PROOF_DIR = ghref.GOLDEN_BIN / "long" / "proof"
MANIFEST = ghref.GOLDEN / "manifest.json"


def record_manifest() -> None:
    """sha256 of every proof file under `long/proof` in manifest.json (paths relative to the golden data root)."""
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    man["long/proof"] = {str(p.relative_to(ghref.GOLDEN_BIN)): {"bytes": p.stat().st_size, "sha256": ghref.sha256_file(p)}
                         for p in sorted(PROOF_DIR.glob("*.json"))}
    MANIFEST.write_text(json.dumps(dict(sorted(man.items())), indent=1) + "\n")
    print(f"recorded {len(man['long/proof'])} proof files in {MANIFEST}")


def load_long(ids):
    import build_long_set as bl

    st = json.loads(bl.OUT_SET.read_text())
    body = bl.OUT_BIN.read_bytes()
    import hashlib
    assert hashlib.sha256(body).hexdigest() == st["requests_sha256"], "requests.jsonl does not match set.json"
    reqs = {r["id"]: r for r in (json.loads(l) for l in body.decode().split("\n") if l)}
    return [reqs[i] for i in ids], st


def set_path(engine, path):
    for a in ("_run_batched", "_run_sequential"):
        engine.__dict__.pop(a, None)
    engine.info.fork_mode = path if path in ("batched", "sequential") else "sequential"
    ghref.set_path(engine, path)


def run_once(engine, rec):
    import torch
    from qev.schema import SystemOneRequest

    cuda = engine.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    _, meta = engine.decide(SystemOneRequest.model_validate(rec["request"]), debias=rec["debias"], debug=True)
    if cuda:
        torch.cuda.synchronize()
    dt = time.time() - t0
    logits = {q: d["slot_logits"] for q, d in sorted(meta["diagnostics"].items())}
    return logits, round(dt, 2), round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="bf16", choices=sorted(ghref.WEIGHTS))
    ap.add_argument("--ids")
    ap.add_argument("--paths", default=",".join(PATHS))
    ap.add_argument("--chunk", type=int, default=longctx.DEFAULT_CHUNK)
    ap.add_argument("--moe-block", type=int, default=longctx.DEFAULT_MOE_BLOCK)
    ap.add_argument("--timing-only", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--record-manifest", action="store_true", help="only record the proof files' sha256 in manifest.json")
    ap.add_argument("--model-dir", type=Path, default=None, help="plumbing test only: another (tiny) checkpoint")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.record_manifest:
        record_manifest()
        return
    if not args.ids or not args.out:
        ap.error("--ids and --out are required")
    import torch

    import build_long_set as bl

    recs, st = load_long(args.ids.split(","))
    t0 = time.time()
    engine = ghref.load_engine("batched", device=args.device, model=args.model_dir, weights=args.weights)
    engine.max_branch_tokens = bl.LONG_MAX_BRANCH_TOKENS
    engine.max_request_tokens = bl.LONG_MAX_REQUEST_TOKENS
    load_s = time.time() - t0
    longctx.install(args.chunk, verify=False)
    lean = longctx.install_lean_moe(engine.model)
    longctx.STATE.moe_block = args.moe_block
    longctx.enable(False)
    out = {"weights": args.weights, "chunk": args.chunk, "timing_only": args.timing_only, "load_seconds": round(load_s),
           "lean_moe_layers": lean,
           "pytorch_cuda_alloc_conf": __import__("os").environ.get("PYTORCH_CUDA_ALLOC_CONF"),
           "provenance": ghref.provenance({"longctx": longctx.describe()}, weights=args.weights), "results": []}
    if args.out.exists():
        prev = json.loads(args.out.read_text())
        out["results"] = prev["results"]
    done = {(r["id"], r["path"]) for r in out["results"]}
    for rec in recs:
        m = next(x for x in st["manifest"] if x["id"] == rec["id"])
        for path in args.paths.split(","):
            if (rec["id"], path) in done:
                continue
            set_path(engine, path)
            row = {"id": rec["id"], "path": path, "prefix_tokens": m["prefix_tokens"],
                   "suffix_tokens": m["suffix_tokens"], "longest": m["longest"]}
            try:
                if not args.timing_only:
                    longctx.enable(False)
                    stock, row["stock_s"], row["stock_peak_gb"] = run_once(engine, rec)
                    longctx.install(args.chunk, verify=True)
                    longctx.reset_stats()
                    ver, row["verify_s"], row["verify_peak_gb"] = run_once(engine, rec)
                    row["verify_stats"] = longctx.reset_stats()
                    row["verify_logits_equal_stock"] = ver == stock
                longctx.install(args.chunk, verify=False)
                longctx.reset_stats()
                ch, row["chunked_s"], row["chunked_peak_gb"] = run_once(engine, rec)
                row["chunked_stats"] = longctx.reset_stats()
                if not args.timing_only:
                    row["chunked_logits_equal_stock"] = ch == stock
                    assert row["verify_logits_equal_stock"] and row["chunked_logits_equal_stock"], row
                row["logits"] = ch
            except torch.OutOfMemoryError as e:
                row["oom"] = str(e).splitlines()[0][:300]
                torch.cuda.empty_cache()
            longctx.enable(False)
            out["results"].append(row)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=1) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "logits"}), flush=True)
    print(f"done in {time.time() - t0:.0f}s")
    if args.out.resolve().parent == PROOF_DIR.resolve():
        record_manifest()


if __name__ == "__main__":
    main()
