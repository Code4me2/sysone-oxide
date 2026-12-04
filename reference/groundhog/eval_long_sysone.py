"""The groundhog-1 long-context eval gate ([groundhog_long.qdq.eval] of tests/tolerances.toml, docs/L1-long.md) on a
live sysone server.

    python3 -I reference/groundhog/eval_long_sysone.py --name sysone_g2e_long_fp4 --server http://127.0.0.1:8768  # POST
    python3 -I reference/groundhog/eval_long_sysone.py --name sysone_g2e_long_fp4 --merge [--harness <candidate>]

`reference/groundhog/run_sysone_long.sh` starts the server under scripts/gpu.sh and runs both. Stdlib only, no GPU
access from here.

Every record of the long set (tests/golden/dev/groundhog/long/set.json; requests in
<sysone-ref>/golden/dev/groundhog/long/requests.jsonl, sha256-checked) is POSTed with its unchanged body as
`/v1/systemone?debug=1&debias=<the record's debias>`, one at a time, the query of L1's reference runs (run.py
--set long). The server must accept every record (branches up to 130,769 tokens, a 163,849-token request): a 422 is
a failure, never a skip. The answers become answer-level vectors (evalset.answer_vectors); a labeled question is
correct when the top option is the gold label (gates_long.labeled). The gate: (gh_long_batched correct - ours) / 15
<= [groundhog_long.qdq.eval] acc_drop, the limit L1 fixed from reference-only data. It binds in both NVFP4 modes
(the user's policy, docs/L1-long.md). Nothing here changes a limit.

With --harness NAME the server's debug slot logits are compared with the engine harness's alone run
(<sysone-ref>/golden/dev/groundhog/candidates/NAME/long.json, tests/groundhog_long_gates.rs): the served path must be
bit-identical to it (batch invariance through the scheduler).

Parts (full responses): <sysone-ref>/golden/dev/groundhog/candidates/<name>/long_eval/part-*.json (outside the repo).
Merged run (small, committed): tests/golden/dev/groundhog/long/candidates/<name>.json, plus <name>.gate.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval"))
import ghref  # noqa: E402
import evalset  # noqa: E402
import run_sysone  # noqa: E402  (reference/eval/run_sysone.py: post)
from eval_sysone import server_numerics  # noqa: E402

LONG = ghref.GOLDEN / "long"
OUT = LONG / "candidates"
TOLERANCES = ghref.REPO / "tests" / "tolerances.toml"


def parts_dir(name: str) -> Path:
    return ghref.GOLDEN_BIN / "candidates" / name / "long_eval"


def load_set() -> tuple[dict, dict]:
    st = json.loads((LONG / "set.json").read_text())
    body = (ghref.REF / st["requests_file"]).read_bytes()
    if hashlib.sha256(body).hexdigest() != st["requests_sha256"]:
        raise SystemExit("requests.jsonl does not match set.json (rerun build_long_set.py)")
    reqs = {r["id"]: r for r in (json.loads(l) for l in body.decode("utf-8").split("\n") if l)}
    return st, reqs


def acc_drop_limit() -> float:
    table = None
    for raw in TOLERANCES.read_text().split("\n"):
        line = raw.split("#", 1)[0].strip()
        if line.startswith("["):
            table = line.strip("[]").strip()
        elif table == "groundhog_long.qdq.eval" and line.startswith("acc_drop") and "=" in line:
            return float(line.split("=", 1)[1])
    raise SystemExit("tolerances.toml lacks [groundhog_long.qdq.eval] acc_drop")


def argmax(v):
    return max(range(len(v)), key=lambda i: v[i])  # first maximum, as gates_long.py


def labeled(answers_by_id: dict, st: dict, reqs: dict) -> dict:
    """gates_long.labeled: per labeled question, correct and p(gold)."""
    out = {}
    for m in st["manifest"]:
        a = answers_by_id.get(m["id"])
        if a is None:
            continue
        q = reqs[m["id"]]["request"]["questions"]
        for qid, gold in m["gold"].items():
            names = evalset.option_names(q[qid])
            v = a[qid]
            out[f"{m['id']}/{qid}"] = {"correct": names[argmax(v)] == gold, "p_gold": v[names.index(gold)],
                                       "choice": names[argmax(v)]}
    return out


def run(args) -> None:
    t0 = time.time()
    st, reqs = load_set()
    pdir = parts_dir(args.name)
    pdir.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in sorted(pdir.glob("part-*.json")):
        done |= {r["id"] for r in json.loads(p.read_text())["results"]}
    todo = [m for m in st["manifest"] if m["id"] not in done]
    if not todo:
        print(f"{args.name}: complete ({len(done)} records)")
        return
    numerics = server_numerics(args.server)
    print(f"server nvfp4_gemm: {numerics}")
    results = []
    for m in todo:
        url = args.server.rstrip("/") + f"/v1/systemone?debug=1&debias={m['debias']}"
        status, body, dt = run_sysone.post(url, reqs[m["id"]]["request"], args.timeout)
        meta = body.get("qev") if isinstance(body, dict) else None
        results.append({"id": m["id"], "debias": m["debias"], "status": status, "response": body, "seconds": round(dt, 3),
                        "prefix_tokens": (meta or {}).get("prefix_tokens"),
                        "input_tokens": (body.get("usage") or {}).get("input_tokens") if isinstance(body, dict) else None})
        print(f"{m['id']:14s} {status} {dt:8.2f}s longest {m['longest']} total {m['total']}", flush=True)
    build = json.loads(args.build.read_text()) if args.build else {}
    idx = len(list(pdir.glob("part-*.json")))
    path = pdir / f"part-{idx:03d}.json"
    path.write_text(json.dumps({"name": args.name, "config": {"server": "sysone", "query": "/v1/systemone?debug=1&debias=<record>",
                                                              "concurrency": 1, "nvfp4_gemm": numerics},
                                "provenance": build, "results": results}, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {path}: {len(results)} records in {time.time() - t0:.0f}s")


def slot_rows(response: dict, qid: str) -> list[list[float]]:
    sl = ((response.get("qev") or {}).get("diagnostics") or {})[qid]["slot_logits"]
    return sl if sl and isinstance(sl[0], list) else [sl]


def merge(args) -> None:
    st, reqs = load_set()
    parts = sorted(parts_dir(args.name).glob("part-*.json"))
    if not parts:
        raise SystemExit(f"no parts for {args.name}")
    loaded = [json.loads(p.read_text()) for p in parts]
    by_id = {}
    for p in loaded:
        for r in p["results"]:
            if r["id"] in by_id:
                raise SystemExit(f"{args.name}: {r['id']} twice")
            by_id[r["id"]] = r
    results, missing, answers = [], [], {}
    for m in st["manifest"]:
        r = by_id.get(m["id"])
        if r is None:
            missing.append(m["id"])
            continue
        e = {"id": m["id"], "status": r["status"], "seconds": r["seconds"], "prefix_tokens": r.get("prefix_tokens"),
             "input_tokens": r.get("input_tokens")}
        if r["status"] == 200:
            e["answers"] = answers[m["id"]] = evalset.answer_vectors(reqs[m["id"]]["request"], r["response"])
            e["slot_logits"] = {qid: slot_rows(r["response"], qid) for qid in reqs[m["id"]]["request"]["questions"]}
        else:
            e["error"] = json.dumps(r["response"])[:300]
        results.append(e)
    errs = [r["id"] for r in results if r["status"] != 200]
    modes = {p["config"].get("nvfp4_gemm") for p in loaded}
    print(f"merged {args.name}: {len(results)} records, {len(missing)} missing, errors {errs}; numerics {sorted(map(str, modes))}")
    for r in results:
        print(f"  {r['id']:14s} {r['status']} {r['seconds']:8.1f}s input_tokens {r['input_tokens']}")

    # harness cross-check: the served slot logits vs the engine harness's alone run
    xcheck = None
    if args.harness:
        h = json.loads((ghref.GOLDEN_BIN / "candidates" / args.harness / "long.json").read_text())
        same = total = 0
        worst = 0.0
        for hr in h["results"]:
            r = by_id.get(hr["id"])
            if r is None or r["status"] != 200:
                continue
            per_q = {}
            for b in hr["branches"]:
                per_q.setdefault(b["qid"], []).append(b["logits"])
            for qid, rows in per_q.items():
                srv = slot_rows(r["response"], qid)
                assert len(srv) == len(rows), (hr["id"], qid)
                for a, b in zip(srv, rows):
                    total += 1
                    same += [float(x) for x in a] == [float(x) for x in b]
                    worst = max(worst, max(abs(float(x) - float(y)) for x, y in zip(a, b)))
        xcheck = {"harness": args.harness, "branches": total, "bit_identical": same, "max_abs_dlogit": worst}
        print(f"served slot logits vs harness {args.harness}: {same}/{total} branches bit-identical, max |dlogit| {worst:.3g}")

    gold_run = json.loads((LONG / "runs" / "gh_long_batched.json").read_text())
    gold = labeled({x["id"]: x["answers"] for x in gold_run["results"]}, st, reqs)
    ours = labeled(answers, st, reqs)
    keys = [k for k in gold if k in ours]
    oc, gc = sum(ours[k]["correct"] for k in keys), sum(gold[k]["correct"] for k in keys)
    nq = st["labeled_questions"]
    drop = (gc - oc) / max(len(keys), 1)
    limit = acc_drop_limit()
    for k in gold:
        o = ours.get(k)
        print(f"  {k:22s} ours {'-' if o is None else ('correct' if o['correct'] else 'wrong  ')} "
              f"p(gold) {'-' if o is None else format(o['p_gold'], '.4f')}  gh_long_batched "
              f"{'correct' if gold[k]['correct'] else 'wrong'} p(gold) {gold[k]['p_gold']:.4f}")
    ok = not missing and not errs and len(keys) == nq and drop <= limit
    print(f"eval: {oc}/{len(keys)} correct (gh_long_batched {gc}/{len(keys)}); acc_drop {drop:.4f} limit {limit}")
    print(f"[groundhog_long.qdq.eval] gate: {'PASS' if ok else 'FAIL'}")
    OUT.mkdir(parents=True, exist_ok=True)
    cand = {"name": args.name, "set": "long", "config": loaded[0]["config"], "provenance": loaded[0]["provenance"],
            "missing": missing, "results": results}
    (OUT / f"{args.name}.json").write_text(json.dumps(cand, ensure_ascii=False, separators=(",", ":")) + "\n")
    (OUT / f"{args.name}.gate.json").write_text(json.dumps({
        "gate": "groundhog_long.qdq.eval", "limit_acc_drop": limit, "numerics": sorted(map(str, modes)),
        "questions": len(keys), "correct": oc, "golden_correct": gc, "acc_drop": drop, "pass": ok,
        "mean_p_gold": sum(ours[k]["p_gold"] for k in keys) / max(len(keys), 1), "per_question": ours,
        "harness_crosscheck": xcheck,
        "parts_sha256": {str(p.relative_to(ghref.GOLDEN_BIN)): hashlib.sha256(p.read_bytes()).hexdigest() for p in parts},
    }, indent=1) + "\n")
    raise SystemExit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8768")
    ap.add_argument("--build", type=Path, default=None)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--harness", default=None, help="candidate name of the engine harness run to cross-check against")
    args = ap.parse_args()
    merge(args) if args.merge else run(args)


if __name__ == "__main__":
    main()
