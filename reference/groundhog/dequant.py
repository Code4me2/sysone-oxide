"""Build the groundhog-1 W4A4 QDQ reference checkpoint (R1): the NVFP4 weights decompressed by compressed-tensors.

    venv-groundhog/bin/python -I reference/groundhog/dequant.py [--check-repack N]     # CPU, ~10 min, ~52 GB out

Why a derived checkpoint: transformers 5.17's Gemma4 keeps the 128 experts of a layer as two 3D parameters
(`experts.gate_up_proj` [E, 2I, H], `experts.down_proj` [E, H, I], the layout of baselabs/groundhog-1 itself),
while the NVFP4 checkpoint stores every expert projection as its own compressed Linear
(`experts.<e>.{gate,up,down}_proj.weight_packed`). transformers' compressed-tensors loader has no gemma4 expert
conversion, and its generic MoE path (`DecompressExperts`) would drop the experts' activation quantization. So
the weights are decompressed here, once, with compressed-tensors' own `NVFP4PackedCompressor.decompress` (the code
`run_compressed=False` runs), and laid out as the upstream bf16 checkpoint; the activation QDQ is attached at load
time from `qdq.safetensors` (ghref.install_qdq). Every one of the 11,610 NVFP4 projections stays quantized
(weights here, activations at run time); nothing else changes.

Output (outside the repo): <sysone-ref>/groundhog-1-qdq/
  model-000NN-of-000MM.safetensors + model.safetensors.index.json   bf16, upstream layout
  qdq.safetensors       per projection: input_global_scale, weight_global_scale (f32[1]), same names as the source
  config.json           the NVFP4 runtime config.json without `quantization_config` (W4A4 is applied by ghref)
  readout.json          the checkpoint's readout.json plus "attention": "noncausal" (see R1.md: serve.patch reads
                        `modeling_overrides`, the checkpoint declares `baseten_modeling_overrides`)
  tokenizer/template/generation files copied byte for byte; provenance.json (hashes, versions, checks)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ghref  # noqa: E402

COPY = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
        "processor_config.json", "gemma_image.json", "LICENSE", "NOTICE")
LM = "model.language_model.layers"


def scheme():
    from compressed_tensors.quantization import QuantizationScheme

    cfg = json.loads((ghref.NVFP4_MODEL / "config.json").read_text())["quantization_config"]
    groups = cfg["config_groups"]
    assert list(groups) == ["group_0"], groups
    g = groups["group_0"]
    return QuantizationScheme(targets=["Linear"], weights=g["weights"], input_activations=g["input_activations"],
                              format=g.get("format")), g["targets"]


def decompress(f, name: str, sch):
    from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor

    sd = {k: f.get_tensor(f"{name}.{k}") for k in ("weight_packed", "weight_scale", "weight_global_scale")}
    out = NVFP4PackedCompressor.decompress(sd, sch)
    return out["weight"], sd


def repack_ok(weight, sd, sch) -> bool:
    """Re-compress the decompressed weight with its own scales: equal FP4 values means re-applying the weight QDQ
    (what compressed-tensors' FROZEN status would do every forward) is the identity on these weights. Values, not
    bytes: the checkpoint encodes some zeros as -0 (nibble 0x8), which re-quantization writes as +0."""
    import torch
    from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
    from compressed_tensors.compressors.nvfp4.helpers import unpack_fp4_from_uint8

    st = {"weight": weight, "weight_scale": sd["weight_scale"].to(weight.dtype),
          "weight_global_scale": sd["weight_global_scale"]}
    packed = NVFP4PackedCompressor.compress(st, sch)["weight_packed"]
    m, n = packed.shape
    return torch.equal(unpack_fp4_from_uint8(packed, m, 2 * n, torch.float32),
                       unpack_fp4_from_uint8(sd["weight_packed"], m, 2 * n, torch.float32))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ghref.QDQ_MODEL)
    ap.add_argument("--check-repack", type=int, default=4,
                    help="experts per layer whose weights are re-compressed and compared (plus the dense MLP)")
    args = ap.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.time()
    src = ghref.NVFP4_MODEL
    sch, targets = scheme()
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg["text_config"]
    L, E = tc["num_hidden_layers"], tc["num_experts"]
    assert len(targets) == L * (3 + 3 * E) == 11610, len(targets)
    out = args.out
    if out.exists():
        raise SystemExit(f"{out} exists; remove it to rebuild")
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    f = safe_open(str(src / "model.safetensors"), "pt")
    keys = list(f.keys())
    quant = {k.rsplit(".", 1)[0] for k in keys if k.endswith(".weight_packed")}
    assert quant == set(targets), "quantized modules differ from the config's targets"
    plain = [k for k in keys if k.rsplit(".", 1)[0] not in quant]
    weight_map, qdq, checks = {}, {}, {"repacked": 0, "repack_mismatch": []}
    n_shards = L + 1
    shard = lambda i: f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"  # noqa: E731

    # shard 0: every unquantized tensor, verbatim
    tensors = {k: f.get_tensor(k) for k in plain}
    save_file(tensors, str(tmp / shard(0)), metadata={"format": "pt"})
    weight_map.update({k: shard(0) for k in tensors})
    del tensors
    rng = torch.Generator().manual_seed(20261202)
    for layer in range(L):
        tensors = {}
        sample = set(torch.randperm(E, generator=rng)[: args.check_repack].tolist())
        for p in ("gate_proj", "up_proj", "down_proj"):
            name = f"{LM}.{layer}.mlp.{p}"
            w, sd = decompress(f, name, sch)
            tensors[f"{name}.weight"] = w
            for k in ("input_global_scale", "weight_global_scale"):
                qdq[f"{name}.{k}"] = f.get_tensor(f"{name}.{k}")
            if args.check_repack:
                checks["repacked"] += 1
                if not repack_ok(w, sd, sch):
                    checks["repack_mismatch"].append(name)
        gate_up, down = [], []
        for e in range(E):
            ws = {}
            for p in ("gate_proj", "up_proj", "down_proj"):
                name = f"{LM}.{layer}.experts.{e}.{p}"
                ws[p], sd = decompress(f, name, sch)
                for k in ("input_global_scale", "weight_global_scale"):
                    qdq[f"{name}.{k}"] = f.get_tensor(f"{name}.{k}")
                if e in sample:
                    checks["repacked"] += 1
                    if not repack_ok(ws[p], sd, sch):
                        checks["repack_mismatch"].append(name)
            # upstream layout: gate_up_proj[e] = [gate; up] (transformers' _default_apply_gate chunks gate first)
            gate_up.append(torch.cat([ws["gate_proj"], ws["up_proj"]], 0))
            down.append(ws["down_proj"])
        tensors[f"{LM}.{layer}.experts.gate_up_proj"] = torch.stack(gate_up).contiguous()
        tensors[f"{LM}.{layer}.experts.down_proj"] = torch.stack(down).contiguous()
        del gate_up, down
        assert all(t.dtype == torch.bfloat16 for t in tensors.values())
        save_file(tensors, str(tmp / shard(layer + 1)), metadata={"format": "pt"})
        weight_map.update({k: shard(layer + 1) for k in tensors})
        print(f"layer {layer:2d}: {len(tensors)} tensors, {time.time() - t0:5.0f}s", flush=True)
        del tensors
    if checks["repack_mismatch"]:
        raise SystemExit(f"re-compression mismatch: {checks['repack_mismatch'][:5]}")
    save_file(qdq, str(tmp / "qdq.safetensors"), metadata={"format": "pt"})
    total = sum((tmp / s).stat().st_size for s in set(weight_map.values()))
    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=1) + "\n")

    for name in COPY:
        if (src / name).exists():
            shutil.copyfile(src / name, tmp / name)
    rt = {k: v for k, v in cfg.items() if k != "quantization_config"}
    (tmp / "config.json").write_text(json.dumps(rt, indent=2) + "\n")
    ro = json.loads((src / "readout.json").read_text())
    assert "attention" not in ro, ro
    assert cfg["baseten_modeling_overrides"]["attention"]["full_attention"] == "block_bidirectional"
    (tmp / "readout.json").write_text(json.dumps({"attention": "noncausal", **ro}, indent=2))

    import compressed_tensors
    prov = {
        "source": str(src),
        "source_sha256": {n: ghref.sha256_file(src / n) for n in ("model.safetensors", "config.json", "readout.json",
                                                                   "tokenizer.json", "chat_template.jinja")},
        "script_sha256": ghref.sha256_file(Path(__file__)),
        "compressed_tensors": compressed_tensors.__version__,
        "torch": torch.__version__,
        "quantized_projections": len(quant),
        "weights": "NVFP4PackedCompressor.decompress (bf16), experts stacked as gate_up_proj [E, 2I, H] = [gate; up]"
                   " and down_proj [E, H, I]",
        "readout_json_added": {"attention": "noncausal"},
        "checks": checks,
        "seconds": round(time.time() - t0),
    }
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    tmp.rename(out)
    print(f"wrote {out}: {total / 1e9:.1f} GB in {n_shards} shards, {len(qdq)} qdq scales, "
          f"{checks['repacked']} repack checks OK, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
