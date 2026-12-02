"""Build the B1 bf16 reference model directory (docs/B1.md): the unquantized source checkpoint, as the R1 harness loads it.

    venv-groundhog/bin/python -I reference/groundhog/bf16_view.py          # CPU; hashes ~53 GB (a few minutes)
    venv-groundhog/bin/python -I reference/groundhog/bf16_view.py --check  # verify an existing view, change nothing

Source: `hf download baselabs/groundhog-1 --revision f4e4a46e... --local-dir <models>/groundhog-1-bf16`
(ghref.BF16_SOURCE, verified with `hf cache verify`). Nothing is converted: the weights are the source's own bf16
safetensors, in the upstream layout transformers 5.17 reads (experts as 3D `gate_up_proj` / `down_proj`), which is
also the layout dequant.py writes for the QDQ reference.

Output (outside the repo): <sysone-ref>/groundhog-1-bf16-ref/
  model-*.safetensors, model.safetensors.index.json, config.json, tokenizer/template/generation files:
                    symlinks to the source files (config.json is the source's own, byte for byte equal to the NVFP4
                    checkpoint's `source_config.json`)
  readout.json      the source readout.json plus "attention": "noncausal", exactly as dequant.py does for the QDQ
                    reference (serve.patch reads `modeling_overrides`, the checkpoint declares
                    `baseten_modeling_overrides`; docs/R1.md)
  provenance.json   sha256 of every source file, the revision, and the checks below

Checks: the source's tokenizer, tokenizer config, chat template, readout.json and processor config are byte-equal
to the NVFP4 checkpoint's; its config.json equals the NVFP4 checkpoint's source_config.json; every weight tensor is
bf16; the text decoder's tensor names and shapes are exactly those of the QDQ reference checkpoint (groundhog-1-qdq);
every tensor the NVFP4 checkpoint leaves unquantized is bit-equal to the QDQ reference's, so the two references differ
only in the 11,610 quantized projections' weights and the activation QDQ.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ghref  # noqa: E402

LINK = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
        "processor_config.json", "gemma_image.json", "LICENSE", "NOTICE", "model.safetensors.index.json")
SAME_AS_NVFP4 = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "readout.json",
                 "processor_config.json", "gemma_image.json")


def header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def tensors(model_dir: Path) -> dict[str, tuple[str, list[int]]]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for shard in sorted(set(idx.values())):
        for k, v in header(model_dir / shard).items():
            out[k] = (v["dtype"], v["shape"])
    assert set(out) == set(idx), "index and shards disagree"
    return out


def checks(src: Path) -> dict:
    nv = ghref.NVFP4_MODEL
    res = {}
    for n in SAME_AS_NVFP4:
        assert ghref.sha256_file(src / n) == ghref.sha256_file(nv / n), f"{n} differs from the NVFP4 checkpoint's"
    res["byte_equal_to_nvfp4"] = list(SAME_AS_NVFP4)
    assert (src / "config.json").read_bytes() == (nv / "source_config.json").read_bytes()
    res["config_json_equals_nvfp4_source_config_json"] = True
    cfg = json.loads((src / "config.json").read_text())
    assert "quantization_config" not in cfg
    assert cfg["baseten_modeling_overrides"]["attention"]["full_attention"] == "block_bidirectional"
    t = tensors(src)
    dtypes = sorted({d for d, _ in t.values()})
    assert dtypes == ["BF16"], dtypes
    res["tensor_dtypes"] = dtypes
    res["tensors"] = len(t)
    q = tensors(ghref.QDQ_MODEL)
    lm = "model.language_model."
    ts = {k: v for k, v in t.items() if k.startswith(lm)}
    tq = {k: v for k, v in q.items() if k.startswith(lm)}
    assert ts == tq, (sorted(set(ts) ^ set(tq))[:10],
                      [k for k in ts if k in tq and ts[k] != tq[k]][:10])
    res["text_decoder_tensors_equal_qdq_reference"] = len(ts)
    other = sorted({k.split(".")[1] for k in t if not k.startswith(lm)})
    res["other_tensor_groups"] = other
    # values: every tensor the NVFP4 checkpoint keeps unquantized (attention, norms, router, embeddings, vision,
    # layer scalars) is bit-equal in the QDQ reference and here, so the references differ only in the 11,610
    # quantized projections (and the activation QDQ). lm_head.weight exists only in the source; tied, and equal to
    # the embedding.
    import torch
    from safetensors import safe_open

    def getter(d):
        idx = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        return lambda k: safe_open(str(d / idx[k]), "pt").get_tensor(k)

    gs, gq = getter(src), getter(ghref.QDQ_MODEL)
    quantized = (".mlp.gate_proj.", ".mlp.up_proj.", ".mlp.down_proj.", ".experts.")
    shared = [k for k in q if k in t and not any(x in k for x in quantized)]
    diff = [k for k in shared if not torch.equal(gs(k), gq(k))]
    assert not diff, diff[:10]
    res["unquantized_tensors_bit_equal_to_qdq_reference"] = len(shared)
    assert sorted(set(t) - set(q)) == ["lm_head.weight"], sorted(set(t) ^ set(q))
    assert json.loads((src / "config.json").read_text())["text_config"]["tie_word_embeddings"]
    assert torch.equal(gs("lm_head.weight"), gs("model.language_model.embed_tokens.weight"))
    res["lm_head_weight_equals_embed_tokens_tied"] = True
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ghref.BF16_MODEL)
    ap.add_argument("--check", action="store_true", help="verify an existing view against its provenance")
    args = ap.parse_args()
    t0 = time.time()
    src = ghref.BF16_SOURCE.resolve()
    shards = sorted(set(json.loads((src / "model.safetensors.index.json").read_text())["weight_map"].values()))
    files = [n for n in (*LINK, "readout.json", *shards) if (src / n).exists()]
    if args.check:
        prov = json.loads((args.out / "provenance.json").read_text())
        got = {n: ghref.sha256_file(src / n) for n in prov["source_sha256"]}
        bad = [n for n, h in got.items() if h != prov["source_sha256"][n]]
        links = [n for n in (*LINK, *shards) if (args.out / n).exists()
                 and os.path.realpath(args.out / n) != str(src / n)]
        if bad or links:
            raise SystemExit(f"view differs: hashes {bad}, links {links}")
        print(f"{args.out}: {len(got)} source files match provenance.json, links intact ({time.time() - t0:.0f}s)")
        return
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; remove it to rebuild (or --check)")
    res = checks(src)
    tmp = args.out.with_name(args.out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for n in (*LINK, *shards):
        if (src / n).exists():
            (tmp / n).symlink_to(src / n)
    ro = json.loads((src / "readout.json").read_text())
    assert "attention" not in ro, ro
    (tmp / "readout.json").write_text(json.dumps({"attention": "noncausal", **ro}, indent=2))
    prov = {
        "source": str(src),
        "repo": "baselabs/groundhog-1",
        "revision": ghref.BF16_REVISION,
        "source_sha256": {n: ghref.sha256_file(src / n) for n in files},
        "script_sha256": ghref.sha256_file(Path(__file__)),
        "weights": "the source checkpoint's bf16 safetensors, unmodified (symlinked); no dequant, no activation QDQ",
        "readout_json_added": {"attention": "noncausal"},
        "checks": res,
        "seconds": round(time.time() - t0),
    }
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    tmp.rename(args.out)
    print(f"wrote {args.out}: {len(shards)} shards linked, {res['tensors']} tensors, checks {res}, "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
