"""groundhog-1 render goldens: the render corpus through the groundhog reference frontend (no weights).

    venv-groundhog/bin/python -I reference/groundhog/render_golden.py [--check] [--only id,id]

The same machinery and record format as reference/render_golden.py (format: reference/README.md), with the
groundhog reference: OneJev@81ce62f + groundhog-1's serve.patch, the groundhog tokenizer and Gemma 4 chat template
(`enable_thinking=False`, serve.patch's `template_kwargs`), served name "groundhog-1". The frontend is the
reference's own code (`qev.server.create_app` around `qev_shim.ShimEngine`, through Starlette's TestClient).

Two settings differ from a plain ShimEngine and are the reference as served (docs/R1.md):
  - template_kwargs: serve.patch's `qev.engine.template_kwargs("gemma4")` = {"enable_thinking": False};
  - attention: "noncausal" (block-bidirectional full attention, the checkpoint's `baseten_modeling_overrides`),
    so serve.patch's `_split` runs its prefix-block check and computes option token spans.

Cases: reference/corpus/requests.jsonl, then reference/groundhog/corpus_extra.jsonl (group gh_placeholder).
Output (byte-deterministic): tests/golden/dev/groundhog/render/<group>.jsonl and provenance.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import ghref  # noqa: E402

OUT = ghref.GOLDEN / "render"
CORPUS = ghref.REPO / "reference" / "corpus" / "requests.jsonl"
# groundhog-only cases (same format), rendered after the shared corpus: multimodal placeholder tokens in text-only
# input, which Gemma4Model embeds as the pad token (docs/R1.md).
EXTRA = HERE / "corpus_extra.jsonl"


def make_shim():
    from qev import readout as ro
    from qev.engine import template_kwargs
    from qev_shim import ShimEngine

    shim = ShimEngine(str(ghref.NVFP4_MODEL))
    assert shim.model_type == "gemma4", shim.model_type
    shim.template_kwargs = template_kwargs(shim.model_type)
    cfg = json.loads((ghref.NVFP4_MODEL / "config.json").read_text())
    assert cfg["baseten_modeling_overrides"]["attention"]["full_attention"] == "block_bidirectional"
    base = shim.readout.config
    assert base.attention == "causal", "serve.patch now reads the overrides itself; drop this override"
    shim.readout = ro.Readout(ro.ReadoutConfig(attention="noncausal", readout=base.readout,
                                               head_dim=base.head_dim, n_slots=base.n_slots))
    shim.info.extra["attention"] = "noncausal"
    return shim


def main(argv=None) -> int:
    import render_golden as rg

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.check:
        import filecmp
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            main(["--out", tmp])
            want = sorted(p.name for p in Path(args.out).iterdir())
            got = sorted(p.name for p in Path(tmp).iterdir())
            same = want == got and all(filecmp.cmp(Path(tmp) / n, Path(args.out) / n, shallow=False) for n in got)
        print(("OK: " if same else "MISMATCH: ") + f"regenerated goldens vs {args.out}", file=sys.stderr)
        return 0 if same else 1

    import hashlib

    import qev
    from fastapi.testclient import TestClient
    from qev.prompt import PROMPT_VERSION, SLOT_LABELS, SYSTEM_PROMPT
    from qev.server import create_app

    shim = make_shim()
    client = TestClient(create_app(shim, ghref.SERVED_NAME))
    only = set(args.only.split(",")) if args.only else None
    lines = [l for p in (CORPUS, EXTRA) for l in p.read_text(encoding="utf-8").split("\n") if l]
    groups: dict[str, list[str]] = {}
    counts = {"cases": 0, "status": {}}
    for line in lines:
        case = json.loads(line)
        if only is not None and case["id"] not in only:
            continue
        body, debias = case["body"], case["debias"]
        shim.last = None
        resp = client.post(f"/v1/systemone?debias={debias}", content=rg.dumps(body).encode("utf-8"),
                           headers={"content-type": "application/json"})
        rec = {"id": case["id"], "group": case["group"], "debias": debias,
               "request_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest(),
               "http": rg.http_record(resp),
               "render": rg.render_record(shim, body.get("state"), shim.last) if shim.last else None}
        if case.get("engine_direct"):
            rec["engine_direct"] = rg.engine_direct(shim, body, debias)
        out_line = rg.dumps(rec)
        groups.setdefault(case["group"], []).append(out_line)
        counts["cases"] += 1
        st = str(resp.status_code)
        counts["status"][st] = counts["status"].get(st, 0) + 1
        if only is not None:
            print(out_line[:4000])
    if only is not None:
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for group, recs in groups.items():
        text = "".join(r + "\n" for r in recs)
        (out / f"{group}.jsonl").write_text(text, encoding="utf-8", newline="\n")
        manifest[f"{group}.jsonl"] = {"cases": len(recs), "sha256": rg.sha256_text(text)}
    model = ghref.NVFP4_MODEL
    files = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json", "readout.json")
    prov = {
        "format": rg.FORMAT,
        "generator": {"script": "reference/groundhog/render_golden.py", "shim": "reference/qev_shim.py",
                      "corpus": str(CORPUS.relative_to(ghref.REPO)), "corpus_sha256": rg.sha256_file(CORPUS),
                      "corpus_extra": str(EXTRA.relative_to(ghref.REPO)), "corpus_extra_sha256": rg.sha256_file(EXTRA),
                      "sha256": {"groundhog/render_golden.py": rg.sha256_file(HERE / "render_golden.py"),
                                 "render_golden.py": rg.sha256_file(HERE.parent / "render_golden.py"),
                                 "qev_shim.py": rg.sha256_file(HERE.parent / "qev_shim.py"),
                                 "corpus/generate.py": rg.sha256_file(HERE.parent / "corpus" / "generate.py")}},
        "reference": {"onejev_commit": ghref.ONEJEV_COMMIT, "serve_patch": "baselabs/groundhog-1@f4e4a46e/serve.patch",
                      "serve_patch_sha256": ghref.SERVE_PATCH_SHA256,
                      "qev_path": str(Path(qev.__file__).resolve().parent.parent), "prompt_version": PROMPT_VERSION,
                      "system_prompt": SYSTEM_PROMPT, "served_model_name": ghref.SERVED_NAME,
                      "server_entry": "qev.server.create_app via starlette TestClient",
                      "fork_mode": shim.info.fork_mode, "attention": shim.readout.config.attention,
                      "attention_source": "config.json baseten_modeling_overrides (serve.patch reads "
                                          "modeling_overrides; set explicitly, docs/R1.md)",
                      "readout": shim.readout.config.readout, "template_kwargs": shim.template_kwargs},
        "checkpoint": {"path": str(model), "sha256": {f: rg.sha256_file(model / f) for f in files}},
        "versions": rg.versions(),
        "limits": {"max_branch_tokens": shim.max_branch_tokens, "max_request_tokens": shim.max_request_tokens},
        "tokenizer": {"pad_id": shim.pad_id, "eos_id": shim.tokenizer.eos_token_id, "max_slots": shim.max_slots,
                      "template_kwargs": shim.template_kwargs},
        "slots": [{"label": l, "id": i} for l, i in zip(SLOT_LABELS, shim.slot_ids)],
        "counts": counts,
        "files": manifest,
    }
    (out / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {counts['cases']} cases in {len(groups)} files to {out}; status {counts['status']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
