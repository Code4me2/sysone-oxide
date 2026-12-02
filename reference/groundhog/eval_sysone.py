"""The groundhog-1 eval gate ([groundhog.eval] of tests/tolerances.toml, docs/R1.md) on a live sysone server.

    python3 -I reference/groundhog/eval_sysone.py --name sysone_g0 --server http://127.0.0.1:8767   # POST (resumable)
    python3 -I reference/groundhog/eval_sysone.py --name sysone_g0 --merge                          # merge + gate
    python3 -I reference/groundhog/eval_sysone.py --name sysone_g1_fp4 --merge --bf16  # + [groundhog_bf16.eval]

`reference/groundhog/run_sysone.sh` starts the server under scripts/gpu.sh and runs both. Stdlib only, no GPU
access from here.

Every record of the R1 eval subset (tests/golden/dev/groundhog/eval/set.json: 256 BANKING77 + LEDGAR records,
requests from the elephant eval set, `run.py load_set("eval")`) is POSTed with its unchanged body as
`/v1/systemone?debug=1&debias=1`, one at a time, the query of the reference runs. The answers become answer-level
probability vectors (evalset.answer_vectors), as in the reference runs. The gate is reference/eval/stats.py's
`gate` (unchanged) against EVERY reference path of `[groundhog.eval].paths`, with the limits of [groundhog.eval]:
the gate R1 fixed from reference-only data. Nothing here changes a limit. With --bf16 the same gate is also applied
with the limits and paths of [groundhog_bf16.eval] (B1's bf16-anchored eval gate, docs/B1.md; it binds for the
native-FP4 mode), written to <name>.gate_bf16.json; the exit status is then nonzero if either gate fails.

Parts (full responses): <sysone-ref>/golden/dev/groundhog/candidates/<name>/eval/part-*.json (outside the repo).
Merged run (small, committed): tests/golden/dev/groundhog/eval/candidates/<name>.json, plus <name>.gate.json.
Candidates live outside eval/runs/ on purpose: that directory holds reference paths only.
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
import run_sysone  # noqa: E402  (reference/eval/run_sysone.py: post, crosscheck)
import stats  # noqa: E402
from run import load_set  # noqa: E402

QUERY = "/v1/systemone?debug=1&debias=1"
OUT = ghref.GOLDEN / "eval" / "candidates"


def parts_dir(name: str) -> Path:
    return ghref.GOLDEN_BIN / "candidates" / name / "eval"


def load_limits(want: str = "groundhog.eval") -> tuple[dict, list[str]]:
    vals, paths, table = {}, None, None
    for raw in stats.TOLERANCES.read_text().split("\n"):
        line = raw.split("#", 1)[0].strip()
        if line.startswith("["):
            table = line.strip("[]").strip()
        elif "=" in line and table == want:
            k, v = (x.strip() for x in line.split("=", 1))
            if k == "paths":
                paths = v.strip('"').split("+")
            elif not v.startswith('"'):
                vals[k] = float(v)
    keys = ["disagree", "dp_mean", "dp_p99", "acc_drop", "brier_rise", "disagree_margin"]
    missing = [k for k in keys if k not in vals] + ([] if paths else ["paths"])
    if missing:
        raise SystemExit(f"tolerances.toml [{want}] lacks {missing}")
    return {k: vals[k] for k in keys}, paths


def run(args) -> None:
    t0 = time.time()
    items, _ = load_set("eval")
    pdir = parts_dir(args.name)
    pdir.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in sorted(pdir.glob("part-*.json")):
        done |= {r["id"] for r in json.loads(p.read_text())["results"]}
    todo = [i for i in items if i["id"] not in done]
    if not todo:
        print(f"{args.name}: complete ({len(done)} records)")
        return
    url = args.server.rstrip("/") + QUERY
    results = []
    for item in todo:
        if time.time() - t0 > args.max_seconds:
            break
        status, body, dt = run_sysone.post(url, item["request"], args.timeout)
        meta = body.get("qev") if isinstance(body, dict) else None
        results.append({"id": item["id"], "status": status, "response": body, "seconds": round(dt, 3),
                        "prefix_tokens": (meta or {}).get("prefix_tokens")})
        print(f"{item['id']:36s} {status} {dt:7.2f}s", flush=True)
    build = json.loads(args.build.read_text()) if args.build else {}
    idx = len(list(pdir.glob("part-*.json")))
    path = pdir / f"part-{idx:03d}.json"
    path.write_text(json.dumps({"name": args.name, "config": {"server": "sysone", "query": QUERY, "concurrency": 1},
                                "provenance": build, "results": results}, ensure_ascii=False, separators=(",", ":")))
    left = len(todo) - len(results)
    print(f"wrote {path}: {len(results)} records in {time.time() - t0:.0f}s; {left} left")


def merge(args) -> None:
    items, sel = load_set("eval")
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
    results, missing, worst = [], [], 0.0
    for it in items:
        r = by_id.get(it["id"])
        if r is None:
            missing.append(it["id"])
            continue
        e = {"id": it["id"], "status": r["status"], "seconds": r["seconds"], "prefix_tokens": r.get("prefix_tokens")}
        if r["status"] == 200:
            e["answers"] = evalset.answer_vectors(it["request"], r["response"])
            worst = max(worst, run_sysone.crosscheck(it["id"], e["answers"], r["response"]))
        else:
            e["error"] = json.dumps(r["response"])[:300]
        results.append(e)
    if worst >= 2e-6:
        raise SystemExit(f"answer vectors differ from softmax(slot_logits) by {worst:.3g}")
    cand = {"name": args.name, "set": "eval", "config": loaded[0]["config"], "provenance": loaded[0]["provenance"],
            "missing": missing, "results": results}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.name}.json").write_text(json.dumps(cand, ensure_ascii=False, separators=(",", ":")) + "\n")
    man_path = OUT / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man[args.name] = {str(p.relative_to(ghref.GOLDEN_BIN)): {"bytes": p.stat().st_size,
                                                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                      for p in parts}
    man_path.write_text(json.dumps(dict(sorted(man.items())), indent=1) + "\n")
    errs = sum(r["status"] != 200 for r in results)
    print(f"merged {args.name}: {len(results)} records, {len(missing)} missing, {errs} errors; answers vs "
          f"softmax(slot_logits) max {worst:.2g}")
    if missing or errs:
        raise SystemExit(2)

    ok = True
    for table, suffix in [("groundhog.eval", "gate")] + ([("groundhog_bf16.eval", "gate_bf16")] if args.bf16 else []):
        limits, paths = load_limits(table)
        refs = {}
        for n in paths:
            r = json.loads((ghref.GOLDEN / "eval" / "runs" / f"{n}.json").read_text())
            refs[n] = r
        res = stats.gate(cand, refs, limits)
        summ = {n: stats.run_summary(r) for n, r in {**refs, args.name: cand}.items()}
        for n, s in summ.items():
            o = s["overall"]
            print(f"{n:22s} {o['correct']}/{o['n']} acc {o['accuracy']:.4f} ci95 {o['ci95']} brier {o['brier']:.4f} "
                  f"ece {o['ece']:.4f}")
        for c in res["checks"]:
            if c["metric"] == "info":
                print(f"  vs {c['ref']}: {json.dumps(c['value'])}")
            else:
                print(f"  vs {c['ref']:20s} {c['metric']:12s} {c['value']:+.5f}  limit {c['limit']:+.5f}  "
                      f"{'pass' if c['pass'] else 'FAIL'}")
        print(f"[{table}] gate: {'PASS' if res['pass'] else 'FAIL'}")
        (OUT / f"{args.name}.{suffix}.json").write_text(json.dumps({"limits": limits, "paths": paths, "summaries": summ,
                                                                    **res}, indent=1) + "\n")
        ok = ok and res["pass"]
    raise SystemExit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8767")
    ap.add_argument("--build", type=Path, default=None)
    ap.add_argument("--max-seconds", type=float, default=3000.0)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="also apply [groundhog_bf16.eval] (native-FP4 mode)")
    args = ap.parse_args()
    merge(args) if args.merge else run(args)


if __name__ == "__main__":
    main()
