"""Run the groundhog corpus or eval subset through the R1 reference on one path, in resumable time-boxed parts.

    scripts/gpu.sh venv-groundhog/bin/python -I reference/groundhog/run.py --set corpus --path batched --name gh_batched
    venv-groundhog/bin/python -I reference/groundhog/run.py --set corpus --name gh_batched --merge     # CPU
    bash reference/groundhog/run_chunks.sh corpus gh_batched --path batched                            # both

Paths (all through qev's own FastAPI app, `?debug=1&debias=k`, so responses and 422s are the reference server's):
  batched               fork_mode=batched: [1, P] prefix with cache, then the suffixes as one padded batch off the
                        forked cache (the served path; the golden)
  sequential            fork_mode=sequential: [1, P] prefix, then one [1, S_i] suffix forward per branch
  per_question          one [1, P + S_i] forward per branch, no cache (train.common.batch_scores at batch 1)
  per_question_batched  all branches of a request as one right-padded [N, P + max S] forward, no cache

--weights bf16 (B1, docs/B1.md) runs the same paths on the unquantized source checkpoint (ghref.WEIGHTS: no weight
dequant, no activation QDQ); its run names start with bf_ (R1's W4A4 runs with gh_), and the two never mix:
    scripts/gpu.sh venv-groundhog/bin/python -I reference/groundhog/run.py --weights bf16 --set corpus --path batched \
        --name bf_batched

Per request: status, response (minus timing), and per branch the slot logits (fp32 head, softcapped), the
probabilities (softmax, T = 1), token counts and sha256 of the token ids. Corpus requests marked `taps` in
corpus.json also get their hidden states (every prefix and suffix row, the TAPS of ghref) captured from this
run's own forwards (hooks on the decoder layers and the final norm), saved as bf16 safetensors under
<sysone-ref>/golden/dev/groundhog/taps/<name>/<id>.safetensors.

--set long (L1, docs/L1-long.md) runs the long-context set (build_long_set.py, branches up to 131,072 tokens) with
the long-context mode of longctx.py (query-chunked SDPA, lazily built masks, block-wise MoE combine; proven bit-identical to the stock path
where both fit, longctx_proof.py) and the engine's limits raised to the set's (`engine_limits` in long/set.json).
Its taps keep a sample of rows (ghref.sample_rows: every row of a short block; first, last, around the window and
the 32k boundary, and strided rows of a long one), selected on the GPU inside the hook, so 131k-token forwards do
not copy whole residual streams; the row positions are saved next to them (`rows/prefix`, `rows/suffix<b>`).

Parts (full data): <sysone-ref>/golden/dev/groundhog/runs/<set>/<name>/part-NNN.json.
Merged (committed): tests/golden/dev/groundhog/<set>/runs/<name>.json; sha256 of parts and taps in
tests/golden/dev/groundhog/manifest.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval"))
import ghref  # noqa: E402

PARTS = ghref.GOLDEN_BIN / "runs"
TAPS_BIN = ghref.GOLDEN_BIN / "taps"
MANIFEST = ghref.GOLDEN / "manifest.json"


def load_set(name: str) -> tuple[list[dict], dict]:
    """[(id, debias, request, taps)], selection manifest."""
    if name == "corpus":
        sel = json.loads((ghref.GOLDEN / "corpus.json").read_text())
        cases = {c["id"]: c for p in (sel["corpus"], sel["corpus_extra"]) for c in ghref.load_jsonl(ghref.REPO / p)}
        out = []
        for e in sel["selected"]:
            c = cases[e["id"]]
            out.append({"id": e["id"], "debias": c["debias"], "request": c["body"], "taps": e["taps"]})
        return out, sel
    if name == "long":
        import build_long_set as bl
        import hashlib

        sel = json.loads(bl.OUT_SET.read_text())
        body = bl.OUT_BIN.read_bytes()
        if hashlib.sha256(body).hexdigest() != sel["requests_sha256"]:
            raise SystemExit(f"{bl.OUT_BIN} does not match {bl.OUT_SET}; rerun build_long_set.py")
        reqs = {r["id"]: r for r in (json.loads(l) for l in body.decode("utf-8").split("\n") if l)}
        return [{"id": m["id"], "debias": m["debias"], "request": reqs[m["id"]]["request"], "taps": m["taps"]}
                for m in sel["manifest"]], sel
    import evalset

    sel = json.loads((ghref.GOLDEN / "eval" / "set.json").read_text())
    assert sel["base_requests_sha256"] == evalset.load_set()["requests_sha256"]
    keep = {e["id"] for e in sel["selected"]}
    return [{"id": r["id"], "debias": 1, "request": r["request"], "taps": False}
            for r in evalset.load_requests() if r["id"] in keep], sel


class Taps:
    """Forward hooks on ghref.LAYERS and the final norm. While armed, every forward's full output of each tap is kept
    (bf16, CPU), in call order; `assemble` cuts them into prefix rows and suffix rows per the path's shapes."""

    def __init__(self, model):
        lm = model.model.language_model
        self.armed = False
        self.calls: dict[str, list] = {t: [] for t in ghref.TAPS}
        self.handles = [lm.layers[i].register_forward_hook(self._hook(f"layer{i}")) for i in ghref.LAYERS]
        self.handles.append(lm.norm.register_forward_hook(self._hook("norm")))

    def _hook(self, name):
        def hook(module, args, output):
            if self.armed:
                h = output[0] if isinstance(output, tuple) else output
                self.calls[name].append(h.detach().to("cpu"))
        return hook

    def arm(self):
        self.calls = {t: [] for t in ghref.TAPS}
        self.armed = True

    def disarm(self):
        self.armed = False

    def assemble(self, path: str, P: int, sufs: list[int]) -> dict:
        import torch

        out = {}
        for t, calls in self.calls.items():
            if path in ("batched", "sequential"):
                pre = calls[0]
                assert pre.shape[:2] == (1, P), (t, pre.shape)
                out[f"{t}/prefix"] = pre[0]
                rest = calls[1:]
                if path == "sequential":
                    assert len(rest) == len(sufs)
                    for b, (h, n) in enumerate(zip(rest, sufs)):
                        assert h.shape[:2] == (1, n)
                        out[f"{t}/suffix{b}"] = h[0]
                else:
                    rows = torch.cat([h for h in rest], 0)  # chunks of the padded suffix batch, in branch order
                    assert rows.shape[0] == len(sufs)
                    for b, n in enumerate(sufs):
                        out[f"{t}/suffix{b}"] = rows[b, :n]
            elif path == "per_question":
                assert len(calls) == len(sufs)
                out[f"{t}/prefix"] = calls[0][0, :P]
                for b, (h, n) in enumerate(zip(calls, sufs)):
                    assert h.shape[:2] == (1, P + n)
                    out[f"{t}/suffix{b}"] = h[0, P:]
            elif path == "per_question_batched":
                assert len(calls) == 1 and calls[0].shape[0] == len(sufs)
                h = calls[0]
                out[f"{t}/prefix"] = h[0, :P]
                for b, n in enumerate(sufs):
                    out[f"{t}/suffix{b}"] = h[b, P:P + n]
        return {k: v.contiguous() for k, v in out.items()}

    def remove(self):
        for h in self.handles:
            h.remove()


class SampledTaps(Taps):
    """Taps that keep only ghref.sample_rows' rows (long set): `prepare(path, P, sufs)` before the forward, then the
    hook keeps, per call, the columns that call can contribute (selected on the device, then copied)."""

    def prepare(self, path: str, P: int, sufs: list[int]):
        self.path, self.P, self.sufs = path, P, sufs
        self.pre = ghref.sample_rows(P)
        self.suf = [ghref.sample_rows(n) for n in sufs]
        self.suf_union = sorted({j for s in self.suf for j in s})
        self.ncall = {t: 0 for t in ghref.TAPS}

    def _cols(self, call: int, T: int) -> list[int]:
        if self.path in ("batched", "sequential"):
            if call == 0:
                assert T == self.P, (T, self.P)
                return self.pre
            return [j for j in self.suf_union if j < T]
        return sorted(set(self.pre) | {self.P + j for j in self.suf_union if self.P + j < T})

    def _hook(self, name):
        def hook(module, args, output):
            if self.armed:
                import torch

                h = output[0] if isinstance(output, tuple) else output
                cols = self._cols(self.ncall[name], h.shape[1])
                self.ncall[name] += 1
                idx = torch.tensor(cols, dtype=torch.long, device=h.device)
                self.calls[name].append((cols, h.detach().index_select(1, idx).to("cpu")))
        return hook

    def assemble(self, path: str, P: int, sufs: list[int]) -> dict:
        import torch

        assert (path, P, sufs) == (self.path, self.P, self.sufs)
        out = {"rows/prefix": torch.tensor(self.pre, dtype=torch.int64)}
        for b, s in enumerate(self.suf):
            out[f"rows/suffix{b}"] = torch.tensor(s, dtype=torch.int64)

        def pick(cols, h, row, want, offset=0):
            pos = {c: i for i, c in enumerate(cols)}
            return h[row, [pos[offset + j] for j in want]]

        for t, calls in self.calls.items():
            if path in ("batched", "sequential"):
                cols, h = calls[0]
                out[f"{t}/prefix"] = h[0]
                b = 0
                for cols, h in calls[1:]:
                    for row in range(h.shape[0]):
                        out[f"{t}/suffix{b}"] = pick(cols, h, row, self.suf[b])
                        b += 1
                assert b == len(sufs), (t, b, len(sufs))
            elif path == "per_question":
                assert len(calls) == len(sufs)
                out[f"{t}/prefix"] = pick(*calls[0], 0, self.pre)
                for b, (cols, h) in enumerate(calls):
                    out[f"{t}/suffix{b}"] = pick(cols, h, 0, self.suf[b], P)
            else:
                assert len(calls) == 1 and calls[0][1].shape[0] == len(sufs)
                cols, h = calls[0]
                out[f"{t}/prefix"] = pick(cols, h, 0, self.pre)
                for b in range(len(sufs)):
                    out[f"{t}/suffix{b}"] = pick(cols, h, b, self.suf[b], P)
        return {k: v.contiguous() for k, v in out.items()}


def done_ids(set_name: str, name: str) -> set[str]:
    out = set()
    for p in sorted((PARTS / set_name / name).glob("part-*.json")):
        out |= {r["id"] for r in json.loads(p.read_text())["results"]}
    return out


def run(args) -> None:
    import torch
    from fastapi.testclient import TestClient
    from qev.calibrate import softmax
    from qev.server import create_app
    from safetensors.torch import save_file

    t0 = time.time()
    items, _ = load_set(args.set)
    if args.only:
        only = set(args.only.split(","))
        items = [i for i in items if i["id"] in only]
    done = done_ids(args.set, args.name)
    todo = [i for i in items if i["id"] not in done]
    if not todo:
        print(f"{args.name}: complete ({len(done)} requests)")
        return
    fork = args.path if args.path in ("batched", "sequential") else "sequential"
    engine = ghref.load_engine(fork, weights=args.weights)
    long_cfg = {}
    if args.set == "long":
        import longctx
        import build_long_set as bl

        engine.max_branch_tokens = bl.LONG_MAX_BRANCH_TOKENS
        engine.max_request_tokens = bl.LONG_MAX_REQUEST_TOKENS
        long_cfg = {"longctx": {**longctx.install(args.chunk), "lean_moe_layers": longctx.install_lean_moe(engine.model)},
                    "pytorch_cuda_alloc_conf": __import__("os").environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                    "engine_limits": {"max_branch_tokens": engine.max_branch_tokens,
                                      "max_request_tokens": engine.max_request_tokens}}
    if args.attention == "causal":
        # Diagnostic only (docs/R1.md): what stock serve.patch serves, since it reads `modeling_overrides` and the
        # checkpoint declares `baseten_modeling_overrides`, so ReadoutConfig falls back to causal attention.
        from qev import readout as ro

        engine.readout.config = ro.ReadoutConfig(attention="causal", readout="slot_lm")
    diag = {}
    if args.sliding_window:
        # Diagnostic only (L1, docs/L1-long.md): a wrong sliding-window edge, for validating the gates.
        tc = engine.model.config.get_text_config()
        diag["sliding_window_override"] = [tc.sliding_window, args.sliding_window]
        tc.sliding_window = args.sliding_window
        for layer in engine.model.model.language_model.layers:
            if layer.self_attn.is_sliding:
                layer.self_attn.sliding_window = args.sliding_window
    if args.truncate_branch:
        # Diagnostic only (L1): what a server that silently truncates long inputs returns. The state is cut (at a
        # character boundary, keeping its beginning; the questions stay whole) until qev's `longest` <= N; records
        # whose questions alone exceed N are skipped.
        kept, cut = [], {}
        for it in todo:
            def longest(c, it=it):
                req = {**it["request"], "state": it["request"]["state"][:c]}
                pre, sufs = ghref.tree_ids(engine, req, it["debias"])
                return len(pre) + max(len(x) for x in sufs)
            full = len(it["request"]["state"])
            if longest(full) <= args.truncate_branch:
                kept.append(it)
                continue
            if longest(0) > args.truncate_branch:
                cut[it["id"]] = None
                continue
            lo, hi = 0, full
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if longest(mid) <= args.truncate_branch else (lo, mid)
            kept.append({**it, "request": {**it["request"], "state": it["request"]["state"][:lo]}})
            cut[it["id"]] = {"state_chars": [full, lo], "longest": longest(lo)}
        todo = [i for i in kept if i["id"] not in cut or cut[i["id"]] is not None]
        diag["truncate_branch"] = {"limit": args.truncate_branch, "records": cut}
    ghref.set_path(engine, args.path)
    load_s = time.time() - t0
    client = TestClient(create_app(engine, model_name=ghref.SERVED_NAME))
    taps = SampledTaps(engine.model) if args.set == "long" else Taps(engine.model)

    record: dict = {}

    def wrap(fn):
        def inner(state, rendered):
            prefix_ids, suffixes, _ = engine._split(state, rendered)
            if taps.armed and isinstance(taps, SampledTaps):
                taps.prepare(args.path, len(prefix_ids), [len(s) for s in suffixes])
            out = fn(state, rendered)
            record.update(prefix_ids=prefix_ids, suffixes=suffixes, branches=out)
            return out
        return inner

    engine._run_batched = wrap(engine._run_batched)
    engine._run_sequential = wrap(engine._run_sequential)
    results, fallbacks, tap_files = [], [], {}
    for item in todo:
        if time.time() - t0 > args.max_seconds:
            break
        record.clear()
        torch.cuda.reset_peak_memory_stats()
        if item["taps"]:
            taps.arm()
        t1 = time.time()
        r = client.post(f"/v1/systemone?debug=1&debias={item['debias']}", json=item["request"])
        dt = time.time() - t1
        taps.disarm()
        body = r.json()
        if r.status_code != 200:  # every selected request renders with HTTP 200: anything else is a harness error
            raise SystemExit(f"{item['id']}: HTTP {r.status_code}: {json.dumps(body)[:500]}")
        meta = body.get("qev") or {}
        meta.pop("timing", None)
        if args.path == "batched" and meta.get("fork_mode") != "batched":
            fallbacks.append(item["id"])
        entry = {"id": item["id"], "status": r.status_code, "response": body, "seconds": round(dt, 3),
                 "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 "prefix_tokens": len(record["prefix_ids"]), "prefix_sha256": ghref.sha256_ids(record["prefix_ids"]),
                 "branches": [{"qid": b.qid, "kind": b.kind, "labels": b.labels, "n_slots": len(b.logits),
                               "suffix_tokens": b.suffix_tokens, "suffix_sha256": ghref.sha256_ids(s),
                               "logits": [float(x) for x in b.logits], "probs": softmax(b.logits),
                               "allowed_mass": b.allowed_mass}
                              for b, s in zip(record["branches"], record["suffixes"])]}
        if item["taps"]:
            P, sufs = len(record["prefix_ids"]), [len(s) for s in record["suffixes"]]
            tensors = taps.assemble(args.path, P, sufs)
            tensors["ids/prefix"] = torch.tensor(record["prefix_ids"], dtype=torch.int64)
            for b, s in enumerate(record["suffixes"]):
                tensors[f"ids/suffix{b}"] = torch.tensor(s, dtype=torch.int64)
            path = TAPS_BIN / args.name / f"{item['id']}.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file(tensors, str(path), metadata={"request": item["id"], "path": args.path, "name": args.name,
                                                    "taps": json.dumps(list(ghref.TAPS)), "dtype": "bfloat16"})
            entry["taps"] = str(path.relative_to(ghref.GOLDEN_BIN))
            taps.calls = {t: [] for t in ghref.TAPS}
        results.append(entry)
        print(f"{item['id']:28s} {r.status_code} {dt:7.2f}s prefix={entry['prefix_tokens']} "
              f"branches={len(entry['branches'])} peak={entry['peak_gpu_gb']}GB", flush=True)
        record.clear()
        gc.collect()
    taps.remove()
    if not results:
        print("time budget spent on loading; nothing run")
        return
    part = {"name": args.name, "set": args.set,
            "config": {"path": args.path, "engine_fork_mode": engine.info.fork_mode, "head_dtype": engine.head_dtype,
                       **({"attention_override": "causal"} if args.attention == "causal" else {}),
                       "attention": engine.readout.config.attention, "qdq": engine.info.extra["qdq"],
                       **({"weights": args.weights} if args.weights != "qdq" else {}), **long_cfg,
                       **({"diagnostic": diag} if diag else {})},
            "provenance": ghref.provenance({"load_seconds": round(load_s, 1)}, weights=args.weights),
            "batched_fallbacks": fallbacks, "results": results}
    out = PARTS / args.set / args.name
    out.mkdir(parents=True, exist_ok=True)
    idx = len(list(out.glob("part-*.json")))
    path = out / f"part-{idx:03d}.json"
    path.write_text(json.dumps(part, ensure_ascii=False, separators=(",", ":")))
    left = len(todo) - len(results)
    print(f"wrote {path}: {len(results)} requests in {time.time() - t0:.0f}s (load {load_s:.0f}s); {left} left")


def merge(args) -> None:
    import evalset

    items, sel = load_set(args.set)
    parts = [json.loads(p.read_text()) for p in sorted((PARTS / args.set / args.name).glob("part-*.json"))]
    if not parts:
        raise SystemExit(f"no parts for {args.name}")
    configs = {json.dumps(p["config"], sort_keys=True) for p in parts}
    if len(configs) != 1:
        raise SystemExit(f"{args.name}: parts disagree on config: {configs}")
    by_id = {}
    for p in parts:
        for r in p["results"]:
            if r["id"] in by_id:
                raise SystemExit(f"{args.name}: {r['id']} appears twice")
            by_id[r["id"]] = r
    missing = [i["id"] for i in items if i["id"] not in by_id]
    results = []
    for it in items:
        r = by_id.get(it["id"])
        if r is None:
            continue
        e = {"id": it["id"], "status": r["status"], "seconds": r["seconds"], "prefix_tokens": r["prefix_tokens"],
             "prefix_sha256": r["prefix_sha256"],
             "branches": [{k: b[k] for k in ("qid", "kind", "n_slots", "suffix_tokens", "suffix_sha256", "logits",
                                             "probs")} for b in r["branches"]]}
        if args.set == "long":
            e["response"] = r["response"]
            e["answers"] = evalset.answer_vectors(it["request"], r["response"])
        elif args.set == "eval":
            e["answers"] = evalset.answer_vectors(it["request"], r["response"])
        else:
            e["response"] = r["response"]
        if "taps" in r:
            e["taps"] = r["taps"]
        results.append(e)
    provs = [p["provenance"] for p in parts]
    for key in ("harness_sha256", "source_checkpoint_sha256", "qdq_checkpoint_provenance_sha256"):
        assert len({json.dumps(p.get(key), sort_keys=True) for p in provs}) == 1, f"parts differ in {key}"
    out = {"name": args.name, "set": args.set, "config": parts[0]["config"],
           "provenance": {**{k: v for k, v in provs[0].items() if k != "load_seconds"},
                          "load_seconds": [p.get("load_seconds") for p in provs], "parts": len(parts)},
           "batched_fallbacks": sorted({x for p in parts for x in p.get("batched_fallbacks", [])}),
           "missing": missing, "results": results}
    dst = ghref.GOLDEN / args.set / "runs" / f"{args.name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    files = sorted((PARTS / args.set / args.name).glob("part-*.json")) + sorted((TAPS_BIN / args.name).glob("*.safetensors"))
    man[f"{args.set}/{args.name}"] = {str(p.relative_to(ghref.GOLDEN_BIN)): {"bytes": p.stat().st_size,
                                                                              "sha256": ghref.sha256_file(p)}
                                      for p in files}
    MANIFEST.write_text(json.dumps(dict(sorted(man.items())), indent=1) + "\n")
    print(f"merged {args.set}/{args.name}: {len(results)} requests from {len(parts)} parts, {len(missing)} missing, "
          f"{len(out['batched_fallbacks'])} batched fallbacks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=["corpus", "eval", "long"])
    ap.add_argument("--chunk", type=int, default=4096, help="--set long: query rows per SDPA call (longctx.py)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--path", choices=["batched", "sequential", "per_question", "per_question_batched"])
    ap.add_argument("--max-seconds", type=float, default=1500.0,
                    help="stop starting new requests after this much wall time (model load included)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--attention", default="noncausal", choices=["noncausal", "causal"],
                    help="causal: diagnostic run of what stock serve.patch serves (not a reference path)")
    ap.add_argument("--weights", default="qdq", choices=sorted(ghref.WEIGHTS),
                    help="qdq: R1's W4A4 QDQ reference (runs gh_*); bf16: B1's unquantized reference (runs bf_*)")
    ap.add_argument("--sliding-window", type=int, default=None,
                    help="diagnostic (L1): run with this sliding window instead of the config's (not a reference path)")
    ap.add_argument("--truncate-branch", type=int, default=None,
                    help="diagnostic (L1): cut each state so the longest branch is <= N tokens (not a reference path)")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    prefix = ghref.WEIGHTS[args.weights][2]
    if not args.name.startswith(prefix):
        ap.error(f"--weights {args.weights} runs are named {prefix}*")
    if args.merge:
        merge(args)
    else:
        if not args.path:
            ap.error("--path is required")
        run(args)


if __name__ == "__main__":
    main()
