"""Select the groundhog golden corpus and eval subset by branch length (CPU, reference frontend only).

    venv-groundhog/bin/python -I reference/groundhog/select_sets.py [--check]

Length ranges (docs/R1.md "Length range"):
  card      longest branch <= 624 tokens: what the NVFP4 card says the checkpoint was exercised on;
  r1        longest branch <= R1_MAX_BRANCH_TOKENS (4096): what R1 runs and measures the reference on. It crosses
            the 1024-token sliding window (so window masking is exercised) and holds every BANKING77 and LEDGAR
            eval record (908-946 and 778-1199 tokens; no eval record fits the card's 624).
Anything longer (the corpus' long states, all LongBench-v2 records, 10-17k tokens) is not run: outside both
ranges, listed as skipped.

`longest` is qev's own number (prefix + the longest suffix, debias shifts included), from the reference planner
(`decide()` on the weightless shim, as the render goldens record it).

Writes tests/golden/dev/groundhog/corpus.json and tests/golden/dev/groundhog/eval/set.json; --check verifies them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "eval"))
import ghref  # noqa: E402

R1_MAX_BRANCH_TOKENS = 4096
CORPUS_OUT = ghref.GOLDEN / "corpus.json"
EVAL_OUT = ghref.GOLDEN / "eval" / "set.json"
# Requests whose hidden states are tapped in every corpus run (taps.py rows: every prefix and suffix row).
# Chosen for coverage: one question of each kind, debias 3, several questions, a 255-option choice under the
# window, a unicode state, prefixes past the 1024-token sliding window (1100, 2046, 2354 tokens) and a 2114-token
# suffix (choice_many-009) that crosses the window inside the suffix block.
TAP_IDS = ("noul-001", "score-005", "mixed-010", "unicode-002", "choice_many-004", "medium-012", "medium-018",
           "long-006", "choice_many-009")


def tier(longest: int) -> str:
    return "card" if longest <= ghref.VALIDATED_BRANCH_TOKENS else "r1"


def corpus() -> dict:
    render = ghref.GOLDEN / "render"
    prov = json.loads((render / "provenance.json").read_text())
    rows, skipped = [], []
    corpus_path = ghref.REPO / "reference" / "corpus" / "requests.jsonl"
    extra_path = HERE / "corpus_extra.jsonl"
    order = [json.loads(l)["id"] for p in (corpus_path, extra_path) for l in p.read_text(encoding="utf-8").split("\n") if l]
    recs = {}
    for f in sorted(render.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").split("\n"):
            if line:
                r = json.loads(line)
                recs[r["id"]] = r
    for cid in order:
        r = recs[cid]
        if r["http"]["status"] != 200:
            continue
        rd = r["render"]
        e = {"id": cid, "group": r["group"], "debias": r["debias"], "request_sha256": r["request_sha256"],
             "prefix_tokens": rd["prefix_tokens"], "longest": rd["longest"], "total": rd["total"],
             "branches": len(rd["branches"]), "suffix_tokens": [len(b["suffix_ids"]) for b in rd["branches"]]}
        if rd["longest"] > R1_MAX_BRANCH_TOKENS:
            skipped.append({"id": cid, "longest": rd["longest"], "reason": f"longest > {R1_MAX_BRANCH_TOKENS}"})
            continue
        e["tier"] = tier(rd["longest"])
        e["taps"] = cid in TAP_IDS
        rows.append(e)
    missing = [t for t in TAP_IDS if t not in {e["id"] for e in rows}]
    assert not missing, missing
    return {"format": "groundhog-corpus-v1", "corpus": str(corpus_path.relative_to(ghref.REPO)),
            "corpus_sha256": ghref.sha256_file(corpus_path), "corpus_extra": str(extra_path.relative_to(ghref.REPO)),
            "corpus_extra_sha256": ghref.sha256_file(extra_path), "render_files": prov["files"],
            "card_max_branch_tokens": ghref.VALIDATED_BRANCH_TOKENS, "r1_max_branch_tokens": R1_MAX_BRANCH_TOKENS,
            "requests": len(rows), "branches": sum(e["branches"] for e in rows),
            "card_requests": sum(e["tier"] == "card" for e in rows),
            "tap_ids": list(TAP_IDS), "selected": rows, "skipped": skipped}


def eval_subset() -> dict:
    import importlib.util

    import evalset
    from qev.schema import SystemOneRequest

    spec = importlib.util.spec_from_file_location("gh_render", HERE / "render_golden.py")
    rg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg)
    shim = rg.make_shim()
    st = evalset.load_set()
    rows, skipped = [], []
    for r in evalset.load_requests():
        shim.decide(SystemOneRequest.model_validate(r["request"]), debias=1)
        p = shim.last
        e = {"id": r["id"], "source": r["id"].split("-")[0], "prefix_tokens": len(p["prefix_ids"]),
             "longest": p["longest"], "total": p["total"], "suffix_tokens": [len(s) for s in p["suffixes"]]}
        if p["longest"] > R1_MAX_BRANCH_TOKENS:
            skipped.append({"id": r["id"], "longest": p["longest"], "reason": f"longest > {R1_MAX_BRANCH_TOKENS}"})
            continue
        e["tier"] = tier(p["longest"])
        rows.append(e)
    by = {}
    for e in rows:
        by[e["source"]] = by.get(e["source"], 0) + 1
    return {"format": "groundhog-eval-subset-v1", "base_set": "tests/golden/dev/eval/set.json",
            "base_requests_sha256": st["requests_sha256"], "labeled_qid": st["labeled_qid"],
            "r1_max_branch_tokens": R1_MAX_BRANCH_TOKENS, "records": len(rows), "per_source": by,
            "selected": rows, "skipped": skipped,
            "ids_sha256": hashlib.sha256("\n".join(e["id"] for e in rows).encode()).hexdigest()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = {CORPUS_OUT: corpus(), EVAL_OUT: eval_subset()}
    ok = True
    for path, obj in out.items():
        text = json.dumps(obj, ensure_ascii=False, indent=1) + "\n"
        if args.check:
            same = path.exists() and path.read_text(encoding="utf-8") == text
            ok &= same
            print(("OK " if same else "MISMATCH ") + str(path))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path}: {obj.get('requests', obj.get('records'))} selected, {len(obj['skipped'])} skipped")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
