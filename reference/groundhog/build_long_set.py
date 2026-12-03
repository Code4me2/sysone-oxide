"""L1 (docs/L1-long.md): the long-context request set for groundhog-1, 8k to 131,072 tokens per branch.

    venv-groundhog/bin/python -I reference/groundhog/build_long_set.py [--check]     # CPU, ~3 min

Inputs are public, pinned and already used by the project (reference/eval/fetch.sh downloads them into
<sysone-ref>/eval-data and checks their sha256; they are read as data only):
  LongBench-v2  zai-org/LongBench-v2@2b48e494 data.json, Apache-2.0: real long documents with labeled four-way
                multiple-choice questions. The requests are built exactly as the eval set builds them
                (reference/eval/build_set.py: the item's question as a choice over its four choice texts, plus the
                two unlabeled LongBench support questions); `lb-16k` is one of the 22 records R1 skipped (> 4096).
  LEDGAR        coastalcph/lex_glue@c23fdff ledgar test split, CC-BY-4.0: contract provisions with their headings
                (100 classes), concatenated into numbered contracts of a chosen length. The labeled questions ask
                for the heading of one numbered provision ("needle" questions), with the 100 headings as options in
                label-id order, as the eval set's LEDGAR question.

Each record is a qev request (debias given per record). Layouts:
  prefix  the long text is the state (shared prefix block), the questions are short suffixes;
  suffix  the long text is in the question's instructions (a long suffix block), the state is one sentence;
  mixed   the first part of the contract is the state, the rest is in each question's instructions.
Lengths are qev's own planning (`decide()` on the weightless reference frontend, render_golden.make_shim): `longest`
= prefix + the longest suffix. No input is truncated: a LongBench-v2 item is used whole or not at all, and LEDGAR
contracts are built from whole provisions up to a token budget. Selection is deterministic (no sampling for
LongBench-v2: per target, the item with the largest `longest` <= target; LEDGAR provisions in a fixed shuffled order
with seed SEED).

Outputs (byte-deterministic): <sysone-ref>/golden/dev/groundhog/long/requests.jsonl (the requests, ~3 MB, outside the
repo) and tests/golden/dev/groundhog/long/set.json (manifest: per record its source, gold labels, token counts, the
request sha256; the requests file's sha256; source files and their sha256; licences).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "eval"))
import ghref  # noqa: E402

DATA = ghref.REF / "eval-data"
OUT_BIN = ghref.GOLDEN_BIN / "long" / "requests.jsonl"
OUT_SET = ghref.GOLDEN / "long" / "set.json"
SEED = 20261203
# groundhog-1's trained length per complete question branch (model card of baselabs/groundhog-1).
TRAINED_BRANCH_TOKENS = 131072
# The reference engine's limits in long mode (qev's defaults are 32,768 / 65,536, as sysone's).
LONG_MAX_BRANCH_TOKENS = TRAINED_BRANCH_TOKENS
LONG_MAX_REQUEST_TOKENS = 262144
SOURCES = {
    "longbench_v2": {"file": "longbench_v2/data.json", "license": "Apache-2.0",
                     "revision": "zai-org/LongBench-v2 (= THUDM/LongBench-v2)@2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"},
    "ledgar": {"file": "ledgar_test.jsonl", "license": "CC-BY-4.0 (lex_glue card)",
               "revision": "coastalcph/lex_glue@c23fdff1a6bf74e0e1a71cb86f1e781d37da888c (ledgar test split, "
                           "converted by reference/eval/convert.py from ledgar/test-00000-of-00001.parquet)"},
}
LEDGAR_Q = "Which heading best describes provision {k} of the contract?"
SUFFIX_STATE = "The document and the question are both given in the question below."

# The set. kind: lb (LongBench-v2 item, chosen by target), ledgar (numbered LEDGAR contract), lbsuf (a chosen lb
# record's document moved into the question). `target` bounds qev's `longest`. Taps: hidden states are captured for
# the records marked taps=True (rows sampled across positions, run.py --set long).
SPEC = [
    {"id": "ledgar-8k", "kind": "ledgar", "layout": "prefix", "target": 8192, "needles": (0.1, 0.9), "taps": True},
    {"id": "lb-16k", "kind": "lb", "layout": "prefix", "target": 16384, "taps": False},
    {"id": "lbsuf-16k", "kind": "lbsuf", "layout": "suffix", "of": "lb-16k", "debias": 2, "taps": True},
    {"id": "lb-32k", "kind": "lb", "layout": "prefix", "target": 32768, "taps": False},
    {"id": "ledgar-32k", "kind": "ledgar", "layout": "prefix", "target": 32768, "needles": (0.1, 0.9), "taps": True},
    {"id": "lb-64k", "kind": "lb", "layout": "prefix", "target": 65536, "taps": False},
    {"id": "ledgar-64k", "kind": "ledgar", "layout": "prefix", "target": 65536, "needles": (0.1, 0.9), "taps": False},
    {"id": "lb-128k", "kind": "lb", "layout": "prefix", "target": TRAINED_BRANCH_TOKENS, "taps": False},
    {"id": "ledgar-128k", "kind": "ledgar", "layout": "prefix", "target": TRAINED_BRANCH_TOKENS,
     "needles": (0.1, 0.9), "taps": True},
    {"id": "mix-128k", "kind": "ledgar", "layout": "mixed", "target": TRAINED_BRANCH_TOKENS, "suffix_share": 0.25,
     "needles": (0.5, 0.875), "taps": True},
]


def make_shim():
    spec = importlib.util.spec_from_file_location("gh_render", HERE / "render_golden.py")
    rg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg)
    shim = rg.make_shim()
    shim.max_branch_tokens = 10**9
    shim.max_request_tokens = 10**9
    return shim


def plan(shim, request: dict, debias: int) -> dict:
    from qev.schema import SystemOneRequest

    shim.decide(SystemOneRequest.model_validate(request), debias=debias)
    p = shim.last
    return {"prefix_tokens": len(p["prefix_ids"]), "suffix_tokens": [len(s) for s in p["suffixes"]],
            "longest": p["longest"], "total": p["total"], "branches": len(p["suffixes"])}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def lb_items() -> list[dict]:
    import build_set  # reference/eval/build_set.py: the eval set's own LongBench-v2 request construction

    items = json.loads((DATA / SOURCES["longbench_v2"]["file"]).read_text(encoding="utf-8"))
    out = {c["source_index"]: c for c in build_set.longbench_candidates() if not c["skip"]}
    meta = {it["_id"]: it for it in items}
    return [{**c, "difficulty": meta[c["source_index"]]["difficulty"]} for c in out.values()]


def pick_lb(shim, tok, cands: list[dict], target: int, used: set) -> dict:
    """The item with the largest qev `longest` <= target (exact planning on the items whose context is in range)."""
    best = None
    for c in cands:
        if c["source_index"] in used:
            continue
        n = c.setdefault("_ctx_tokens", None)
        if n is None:
            if c["context_chars"] > 8 * target:  # > 8 characters per token never happens for this tokenizer
                continue
            n = c["_ctx_tokens"] = len(tok(c["request"]["state"], add_special_tokens=False)["input_ids"])
        if not (target - 4000 <= n <= target):
            continue
        p = plan(shim, c["request"], 1)
        if p["longest"] <= target and (best is None or p["longest"] > best[1]["longest"]):
            best = (c, p)
    assert best is not None, target
    return best[0]


def ledgar_pool() -> tuple[list[dict], list[str]]:
    rows = load_jsonl(DATA / SOURCES["ledgar"]["file"])
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))["ledgar"]
    order = list(range(len(rows)))
    random.Random(f"{SEED}:ledgar").shuffle(order)
    return [rows[i] for i in order], labels


def ledgar_request(provs: list[dict], labels: list[str], needles: list[int], layout: str, split: int) -> dict:
    """Numbered contract of `provs`; questions ask for the heading of provision k (1-based) for k in needles.
    prefix: the whole contract is the state. mixed: provisions [0, split) are the state, the rest is in every
    question's instructions, before the question."""
    def block(ps, start):
        return "\n\n".join(f"Provision {start + i + 1}:\n{p['text'].strip()}" for i, p in enumerate(ps))

    options = {name: None for name in labels}
    if layout == "prefix":
        state, tail = "Contract (numbered provisions):\n\n" + block(provs, 0), ""
    else:
        state = "Contract (numbered provisions), first part:\n\n" + block(provs[:split], 0)
        tail = "Contract, remaining provisions:\n\n" + block(provs[split:], split) + "\n\n"
    qs = {}
    for j, k in enumerate(needles):
        qs[f"needle{j}"] = {"type": "choice", "instructions": tail + LEDGAR_Q.format(k=k), "criteria": dict(options)}
    return {"model": "jev-latest", "state": state, "questions": qs}


def build_ledgar(shim, tok, spec: dict, pool: list[dict], labels: list[str], start: int) -> tuple[dict, dict, int]:
    """Take whole provisions from the pool (from `start`) until qev's `longest` would exceed the target."""
    target = spec["target"]
    toks = []
    i = start
    budget = target - 1200  # questions with 100 options: ~900 tokens of suffix
    acc = 0
    while acc < budget:
        n = len(tok(pool[i]["text"].strip(), add_special_tokens=False)["input_ids"]) + 8
        toks.append(n)
        acc += n
        i += 1
    provs = pool[start:i]

    def make(ps):
        n = len(ps)
        split = round(n * (1 - spec.get("suffix_share", 0.0))) if spec["layout"] == "mixed" else n
        needles = [max(1, min(n, round(f * n))) for f in spec["needles"]]
        return ledgar_request(ps, labels, needles, spec["layout"], split), needles, split

    while True:
        req, needles, split = make(provs)
        p = plan(shim, req, spec.get("debias", 1))
        if p["longest"] <= target:
            break
        provs = provs[:-1]
    gold = {f"needle{j}": labels[provs[k - 1]["label"]] for j, k in enumerate(needles)}
    info = {"provisions": len(provs), "ledgar_indices": [p["index"] for p in provs], "needles": needles,
            "needle_ledgar_index": [provs[k - 1]["index"] for k in needles],
            **({"state_provisions": split} if spec["layout"] == "mixed" else {})}
    return {"request": req, "gold": gold, "plan": p, "info": info}, info, start + len(provs)


def build() -> dict:
    shim = make_shim()
    tok = shim.tokenizer
    cands = lb_items()
    import qev  # build_set imports reference/qevref.py, which puts elephant's OneJev on sys.path: qev must stay groundhog's
    assert Path(qev.__file__).resolve().is_relative_to(ghref.ONEJEV.resolve()), qev.__file__
    pool, labels = ledgar_pool()
    pos, used, recs = 0, set(), {}
    for spec in SPEC:
        debias = spec.get("debias", 1)
        if spec["kind"] == "lb":
            c = pick_lb(shim, tok, cands, spec["target"], used)
            used.add(c["source_index"])
            rec = {"request": c["request"], "gold": c["gold"], "plan": plan(shim, c["request"], debias),
                   "info": {"source_index": c["source_index"], "meta": c["meta"], "difficulty": c["difficulty"],
                            "context_tokens": c["_ctx_tokens"]}}
            src = "longbench_v2"
        elif spec["kind"] == "lbsuf":
            base = recs[spec["of"]]
            q = base["request"]["questions"]["task"]
            req = {"model": "jev-latest", "state": SUFFIX_STATE,
                   "questions": {"task": {"type": "choice",
                                          "instructions": "Document:\n\n" + base["request"]["state"] + "\n\nQuestion: "
                                          + q["instructions"], "criteria": dict(q["criteria"])}}}
            rec = {"request": req, "gold": {"task": base["gold"]["task"]}, "plan": plan(shim, req, debias),
                   "info": {"source_index": base["info"]["source_index"], "document_of": spec["of"]}}
            src = "longbench_v2"
        else:
            rec, _, pos = build_ledgar(shim, tok, spec, pool, labels, pos)
            src = "ledgar"
        if "target" in spec:
            assert rec["plan"]["longest"] <= spec["target"], (spec["id"], rec["plan"])
        assert rec["plan"]["longest"] <= LONG_MAX_BRANCH_TOKENS and rec["plan"]["total"] <= LONG_MAX_REQUEST_TOKENS
        recs[spec["id"]] = {**rec, "id": spec["id"], "source": src, "layout": spec["layout"], "debias": debias,
                            "taps": spec["taps"], "target": spec.get("target")}
    return recs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="rebuild and compare with the committed outputs")
    args = ap.parse_args()
    recs = build()
    lines, manifest = [], []
    for rid, r in recs.items():
        line = json.dumps({"id": rid, "source": r["source"], "debias": r["debias"], "gold": r["gold"],
                           "request": r["request"]}, ensure_ascii=False)
        lines.append(line)
        manifest.append({"id": rid, "source": r["source"], "layout": r["layout"], "target": r["target"],
                         "debias": r["debias"], "taps": r["taps"], "gold": r["gold"], **r["plan"],
                         "info": r["info"], "request_sha256": hashlib.sha256(line.encode()).hexdigest()})
    body = ("\n".join(lines) + "\n").encode()
    out = {
        "format": "groundhog-long-v1",
        "seed": SEED,
        "trained_branch_tokens": TRAINED_BRANCH_TOKENS,
        "engine_limits": {"max_branch_tokens": LONG_MAX_BRANCH_TOKENS, "max_request_tokens": LONG_MAX_REQUEST_TOKENS},
        "records": len(manifest),
        "labeled_questions": sum(len(m["gold"]) for m in manifest),
        "branches": sum(m["branches"] for m in manifest),
        "requests_file": str(OUT_BIN.relative_to(ghref.REF)),
        "requests_sha256": hashlib.sha256(body).hexdigest(),
        "sources": {k: {**v, "sha256": ghref.sha256_file(DATA / v["file"])} for k, v in SOURCES.items()},
        "builder_sha256": ghref.sha256_file(Path(__file__)),
        "tokenizer_sha256": ghref.sha256_file(ghref.NVFP4_MODEL / "tokenizer.json"),
        "manifest": manifest,
    }
    text = json.dumps(out, ensure_ascii=False, indent=1) + "\n"
    if args.check:
        ok = OUT_SET.read_text(encoding="utf-8") == text and OUT_BIN.read_bytes() == body
        print("OK" if ok else "MISMATCH", OUT_SET, OUT_BIN)
        return 0 if ok else 1
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    OUT_BIN.write_bytes(body)
    OUT_SET.parent.mkdir(parents=True, exist_ok=True)
    OUT_SET.write_text(text, encoding="utf-8")
    for m in manifest:
        print(f"{m['id']:12s} {m['layout']:6s} prefix {m['prefix_tokens']:6d} suffixes {m['suffix_tokens']} "
              f"longest {m['longest']:6d} total {m['total']:6d} gold {m['gold']}")
    print(f"wrote {OUT_SET} and {OUT_BIN} ({len(body)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
