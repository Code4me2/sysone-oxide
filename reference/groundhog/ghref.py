"""Shared helpers for the groundhog-1 reference harness (R1, docs/GROUNDHOG.md, docs/R1.md).

The reference is the qev DecisionEngine of OneJev@81ce62f + groundhog-1's serve.patch (transformers 5.17.0, sdpa,
grouped_mm experts, Gemma4ForConditionalGeneration fed text only, block-bidirectional full-attention mask, fp32
slot_lm readout over the softcapped logits) running the NVFP4 checkpoint as W4A4 QDQ: weights decompressed by
compressed-tensors (dequant.py), activations fake-quantized at run time by compressed-tensors' own
`forward_quantize`, per projection with its own `input_global_scale`:
  - dense MLP gate/up/down: compressed-tensors' `set_forward_quantized` on the nn.Linear (status DECOMPRESSED:
    activation QDQ only, as `run_compressed=False` leaves a decompressed module);
  - experts: transformers' `grouped_mm_experts_forward` with the QDQ inserted where each expert's Linear would
    quantize its routed rows (input of gate/up, input of down), using that expert's scales.
B1 (docs/B1.md) adds a bf16 mode (`weights="bf16"`): the same engine, path, mask, readout and taps on the unquantized
source checkpoint baselabs/groundhog-1@f4e4a46e (no weight dequant, no activation fake-quant), loaded from the view
directory bf16_view.py builds (the source shards symlinked, readout.json with the trained mask added as for QDQ).
TF32 is off. Everything runs with the groundhog venv, isolated:
    /home/velvet/Desktop/sysone-ref/venv-groundhog/bin/python -I reference/groundhog/<x>.py
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

REF = Path(os.environ.get("SYSONE_REF", "/home/velvet/Desktop/sysone-ref"))
ONEJEV = REF / "OneJev-groundhog"
UPSTREAM = REF / "groundhog-upstream"
MODELS = Path(os.environ.get("SYSONE_MODELS", "/home/velvet/Desktop/hf_models"))
NVFP4_MODEL = MODELS / "groundhog-1-nvfp4"
QDQ_MODEL = REF / "groundhog-1-qdq"
# B1: the unquantized source checkpoint (hf download baselabs/groundhog-1 --revision BF16_REVISION) and the reference
# view of it (bf16_view.py): source files symlinked, readout.json + "attention": "noncausal", provenance.json.
BF16_SOURCE = MODELS / "groundhog-1-bf16"
BF16_REVISION = "f4e4a46e0f7f14499dc1e5b080e3b50f2333ded8"
BF16_MODEL = REF / "groundhog-1-bf16-ref"
# weights mode -> (model directory, activation QDQ, run-name prefix): R1's runs are gh_*, B1's bf16 runs bf_*
WEIGHTS = {"qdq": (QDQ_MODEL, True, "gh_"), "bf16": (BF16_MODEL, False, "bf_")}
GOLDEN_BIN = REF / "golden" / "dev" / "groundhog"
REPO = Path(__file__).resolve().parent.parent.parent
GOLDEN = REPO / "tests" / "golden" / "dev" / "groundhog"
SERVED_NAME = "groundhog-1"
ONEJEV_COMMIT = "81ce62f1597c91e46767d4d02d6ac2e18534fe94"
SERVE_PATCH_SHA256 = "c76a20d7367daa18575d13570505ca1a8cad1f89ab4f9dce6c901ce6b7d481ba"
# Residual stream after these decoder layers, plus the final norm. 0: first; 4: last sliding layer before the first
# full layer; 5: first full (global) layer; 15: middle; 28: last sliding; 29: last layer (full).
LAYERS = (0, 4, 5, 15, 28, 29)
TAPS = (*(f"layer{i}" for i in LAYERS), "norm")
# The NVFP4 card: "This quantized snapshot has only been exercised on 93-624-token branches" (GROUNDHOG.md, Not in
# v1). Branch = prefix + one suffix (qev's `longest` for the longest one).
VALIDATED_BRANCH_TOKENS = 624

if str(ONEJEV) not in sys.path:
    sys.path.insert(0, str(ONEJEV))

# Triton (compressed-tensors' FP4 kernels) compiles a launcher against Python.h; DGX OS has no python3.12-dev, so
# the headers are extracted under sysone-ref/pydev (as for the elephant reference, reference/qevref.py).
PYDEV = REF / "pydev" / "usr" / "include"
if not Path("/usr/include/python3.12/Python.h").exists() and (PYDEV / "python3.12" / "Python.h").exists():
    os.environ["C_INCLUDE_PATH"] = os.pathsep.join(
        p for p in (str(PYDEV / "python3.12"), str(PYDEV), os.environ.get("C_INCLUDE_PATH")) if p)


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_ids(ids) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def numerics_off() -> dict:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {"cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda.matmul.allow_bf16_reduced_precision_reduction":
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}


def _scheme():
    from compressed_tensors.quantization import QuantizationScheme

    g = json.loads((NVFP4_MODEL / "config.json").read_text())["quantization_config"]["config_groups"]["group_0"]
    return QuantizationScheme(targets=["Linear"], weights=g["weights"], input_activations=g["input_activations"],
                              format=g.get("format"))


class _Holder:
    """What compressed-tensors' `forward_quantize` reads from a module for a dynamic-local input QDQ."""

    def __init__(self, input_global_scale):
        from compressed_tensors.quantization import QuantizationStatus

        self.input_global_scale = input_global_scale
        self.quantization_status = QuantizationStatus.DECOMPRESSED


def _qdq_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers 5.17 `grouped_mm_experts_forward` (integrations/moe.py), unchanged except the two marked QDQ
    steps, which quantize each expert's routed rows with that expert's input_global_scale (gate and up share it:
    checked at install). No sentinel experts occur here (no expert parallelism)."""
    import torch
    from compressed_tensors.quantization.lifecycle.forward import forward_quantize
    from transformers.integrations.moe import _grouped_linear

    device = hidden_states.device
    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)
    hidden_dim = hidden_states.size(-1)
    sample_weights = top_k_weights.reshape(-1)
    expert_ids = top_k_index.reshape(-1)
    expert_ids_g, perm = torch.sort(expert_ids)
    selected_hidden_states_g = hidden_states[perm // num_top_k]
    sample_weights_g = sample_weights[perm]
    histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
    tokens_per_expert = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
    counts = tokens_per_expert.int().tolist()
    args = self._qdq_args

    def qdq(x, holders):  # QDQ: rows of expert e with expert e's scale (rows are grouped by expert)
        out, start = torch.empty_like(x), 0
        for e, n in enumerate(counts):
            if n:
                out[start:start + n] = forward_quantize(holders[e], x[start:start + n], "input", args)
                start += n
        assert start == x.shape[0]
        return out

    selected_hidden_states_g = qdq(selected_hidden_states_g, self._qdq_in)  # QDQ (gate_proj/up_proj input)
    proj_out = _grouped_linear(selected_hidden_states_g, self.gate_up_proj, offsets, bias=None,
                               is_transposed=self.is_transposed)
    proj_out = self._apply_gate(proj_out)
    proj_out = qdq(proj_out, self._qdq_down)  # QDQ (down_proj input)
    proj_out = _grouped_linear(proj_out, self.down_proj, offsets, bias=None, is_transposed=self.is_transposed)
    weighted_out = proj_out * sample_weights_g.unsqueeze(-1)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=device)
    weighted_out = weighted_out[inv_perm]
    final_hidden_states = weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)
    return final_hidden_states.to(hidden_states.dtype)


def install_qdq(model, qdq_path: Path = QDQ_MODEL / "qdq.safetensors") -> dict:
    """Attach the W4A4 activation QDQ to all 11,610 NVFP4 projections. Returns counts for the provenance."""
    import torch
    from compressed_tensors.quantization import QuantizationStatus
    from compressed_tensors.quantization.lifecycle.forward import set_forward_quantized
    from safetensors.torch import load_file
    from transformers.integrations import moe

    sch = _scheme()
    q = load_file(str(qdq_path))
    lm = model.model.language_model
    dev = next(lm.parameters()).device
    dense = experts = 0
    for i, layer in enumerate(lm.layers):
        base = f"model.language_model.layers.{i}"
        assert torch.equal(q[f"{base}.mlp.gate_proj.input_global_scale"], q[f"{base}.mlp.up_proj.input_global_scale"])
        for p in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, p)
            assert type(mod) is torch.nn.Linear and mod.weight.dtype == torch.bfloat16
            mod.register_parameter("input_global_scale", torch.nn.Parameter(
                q[f"{base}.mlp.{p}.input_global_scale"].to(dev), requires_grad=False))
            mod.quantization_scheme = sch
            mod.quantization_status = QuantizationStatus.DECOMPRESSED
            mod.quantization_enabled = True
            set_forward_quantized(mod)
            dense += 1
        ex = layer.experts
        assert ex.config._experts_implementation == "grouped_mm", ex.config._experts_implementation
        assert not ex.is_transposed and ex.has_gate and not ex.has_bias
        ins, downs = [], []
        for e in range(ex.num_experts):
            g = q[f"{base}.experts.{e}.gate_proj.input_global_scale"]
            assert torch.equal(g, q[f"{base}.experts.{e}.up_proj.input_global_scale"]), (i, e)
            ins.append(_Holder(g.to(dev)))
            downs.append(_Holder(q[f"{base}.experts.{e}.down_proj.input_global_scale"].to(dev)))
            experts += 3
        ex._qdq_in, ex._qdq_down, ex._qdq_args = ins, downs, sch.input_activations
        ex.forward = _qdq_experts_forward.__get__(ex)
    assert moe.ALL_EXPERTS_FUNCTIONS["grouped_mm"] is moe.grouped_mm_experts_forward
    assert dense + experts == 11610, (dense, experts)
    return {"qdq_dense_linear": dense, "qdq_expert_projections": experts, "input_activations": "dynamic local, "
            "tensor_group 16, fp8 e4m3 group scales under each projection's static input_global_scale"}


def load_engine(fork_mode: str, device: str = "cuda:0", model: Path | None = None, qdq: bool | None = None,
                weights: str = "qdq"):
    """The patched qev DecisionEngine as serve.patch builds it (bf16 weights, fp32 head), then the W4A4 QDQ
    (weights="qdq", R1) or nothing (weights="bf16", B1: the unquantized source checkpoint)."""
    wdir, wqdq, _ = WEIGHTS[weights]
    model = wdir if model is None else model
    qdq = wqdq if qdq is None else qdq
    numerics_off()
    import torch
    from qev.engine import DecisionEngine

    engine = DecisionEngine(str(model), device=device, dtype="bfloat16", fork_mode=fork_mode)
    cfg = engine.readout.config
    assert cfg.attention == "noncausal" and cfg.readout == "slot_lm", cfg
    assert type(engine.model).__name__ == "Gemma4ForConditionalGeneration", type(engine.model)
    tc = engine.model.config.get_text_config()
    assert tc._attn_implementation == "sdpa" and engine.model.config._experts_implementation == "grouped_mm"
    engine.info.extra["qdq"] = install_qdq(engine.model) if qdq else None
    if weights == "bf16":
        # nothing of R1's W4A4 may be attached: plain nn.Linear MLPs, transformers' own grouped_mm experts
        from transformers.integrations import moe

        lm = engine.model.model.language_model
        for layer in lm.layers:
            assert not hasattr(layer.mlp.gate_proj, "input_global_scale") and not hasattr(layer.experts, "_qdq_in")
            assert "forward" not in vars(layer.experts)
        assert moe.ALL_EXPERTS_FUNCTIONS["grouped_mm"] is moe.grouped_mm_experts_forward
        assert all(p.dtype in (torch.bfloat16, torch.float32) for p in lm.parameters())
    return engine


def per_question_mode(engine) -> None:
    """One independent full forward per branch (prefix + suffix), batch 1, use_cache=False, block-bidirectional mask
    (train.common.batch_scores at batch 1). decide() keeps its rendering, limits and answer assembly."""
    import torch
    from qev import readout as ro
    from qev.engine import BranchResult

    def run(state, rendered):
        prefix_ids, suffixes, _ = engine._split(state, rendered)
        P = len(prefix_ids)
        out = []
        with torch.inference_mode():
            for r, suf in zip(rendered, suffixes):
                ids = torch.tensor([prefix_ids + suf], device=engine.device)
                n = ids.shape[1]
                with ro.blocks(ro.block_ids([P], [n], n, engine.device)):
                    o = engine.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                     return_dict=True, logits_to_keep=1)
                logits, mass = engine._readout(o.logits[0, -1], r.n_slots)
                out.append(BranchResult(r.qid, r.kind, r.labels, r.descriptions, logits, mass, len(suf)))
                del o
        return out

    engine.info.fork_mode = "per_question"
    engine._run_sequential = engine._run_batched = run


def per_question_batched_mode(engine) -> None:
    """Every branch of a request as an independent full sequence (no cache), right-padded into ONE batch: the
    per-question math with a batch-N kernel shape (reference/eval/run_eval.py's path of the same name)."""
    import torch
    from qev import readout as ro
    from qev.engine import BranchResult

    def run(state, rendered):
        prefix_ids, suffixes, _ = engine._split(state, rendered)
        P = len(prefix_ids)
        dev = engine.device
        lens = [P + len(s) for s in suffixes]
        width, n = max(lens), len(suffixes)
        ids = torch.full((n, width), engine.pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((n, width), dtype=torch.long, device=dev)
        for row, s in enumerate(suffixes):
            ids[row, : lens[row]] = torch.tensor(prefix_ids + s, device=dev)
            mask[row, : lens[row]] = 1
        ends = [m - 1 for m in lens]
        keep = sorted(set(ends))
        out = []
        with torch.inference_mode():
            with ro.blocks(ro.block_ids([P] * n, lens, width, dev)):
                o = engine.model(input_ids=ids, attention_mask=mask,
                                 position_ids=torch.arange(width, device=dev)[None].expand(n, width),
                                 use_cache=False, return_dict=True,
                                 logits_to_keep=torch.tensor(keep, dtype=torch.long, device=dev))
            for row, (r, suf) in enumerate(zip(rendered, suffixes)):
                logits, mass = engine._readout(o.logits[row, keep.index(ends[row])], r.n_slots)
                out.append(BranchResult(r.qid, r.kind, r.labels, r.descriptions, logits, mass, len(suf)))
            del o
        return out

    engine.info.fork_mode = "per_question_batched"
    engine._run_sequential = engine._run_batched = run


def set_path(engine, path: str) -> None:
    if path == "per_question":
        per_question_mode(engine)
    elif path == "per_question_batched":
        per_question_batched_mode(engine)
    elif path not in ("batched", "sequential"):
        raise ValueError(path)


def provenance(extra: dict | None = None, weights: str = "qdq") -> dict:
    import compressed_tensors
    import torch
    import transformers

    patch = UPSTREAM / "serve.patch"
    qprov = WEIGHTS[weights][0] / "provenance.json"
    return {
        "tier": "dev (GB10)",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": transformers.__version__,
        "compressed_tensors": compressed_tensors.__version__,
        "attn_implementation": "sdpa",
        "weights": weights,
        "experts_implementation": "grouped_mm (+ per-expert activation QDQ, ghref._qdq_experts_forward)"
                                  if weights == "qdq" else "grouped_mm (transformers, unmodified)",
        "onejev": f"{ONEJEV_COMMIT} + groundhog-1 serve.patch",
        "serve_patch_sha256": sha256_file(patch) if patch.exists() else None,
        # runs before 2026-12-02 recorded the NVFP4 source hashes under the key "qdq_checkpoint"; the derived
        # QDQ shards' own hashes are in tests/golden/dev/groundhog/qdq_checkpoint.json
        "source_checkpoint_sha256": json.loads(qprov.read_text())["source_sha256"] if qprov.exists() else None,
        # the derived model directory's provenance.json (QDQ: groundhog-1-qdq; bf16: groundhog-1-bf16-ref)
        "qdq_checkpoint_provenance_sha256": sha256_file(qprov) if qprov.exists() else None,
        "harness_sha256": {f"groundhog/{p.name}": sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "numerics": numerics_off(),
        **(extra or {}),
    }


def load_jsonl(path: Path) -> list[dict]:
    # split on "\n" only: strings may contain U+2028/U+2029
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


class _Stop(Exception):
    pass


def rendered_branches(engine, request: dict, debias: int = 1):
    """(state, rendered branches) exactly as engine.decide() plans them, without running the model."""
    from qev.schema import SystemOneRequest

    got = {}

    def grab(state, rendered):
        got["v"] = (state, rendered)
        raise _Stop

    saved = engine._run_sequential, engine._run_batched
    engine._run_sequential = engine._run_batched = grab
    try:
        engine.decide(SystemOneRequest.model_validate(request), debias=debias)
    except _Stop:
        pass
    finally:
        engine._run_sequential, engine._run_batched = saved
    return got["v"]


def tree_ids(engine, request: dict, debias: int = 1):
    state, rendered = rendered_branches(engine, request, debias)
    prefix_ids, suffixes, _ = engine._split(state, rendered)
    return prefix_ids, suffixes


# L1 (docs/L1-long.md): the rows of a block of n tokens whose hidden states the long-context taps keep.
SAMPLE_ALL_UPTO = 1024
SAMPLE_STRIDED = 256


def sample_rows(n: int) -> list[int]:
    """Every row of a block up to 1,024 tokens; else the first 32 rows, the rows around the sliding window
    (992..1055), around the sysone 32,768-token branch cap (32,736..32,799) when present, 256 strided rows
    (stride ceil(n / 256), so rows deep into the block), and the last 64 rows (the end of the block: the answer
    position of a suffix). Positions are block-relative."""
    if n <= SAMPLE_ALL_UPTO:
        return list(range(n))
    stride = -(-n // SAMPLE_STRIDED)
    rows = set(range(32)) | set(range(992, 1056)) | set(range(0, n, stride)) | set(range(n - 64, n))
    if n > 32800:
        rows |= set(range(32736, 32800))
    return sorted(r for r in rows if 0 <= r < n)
