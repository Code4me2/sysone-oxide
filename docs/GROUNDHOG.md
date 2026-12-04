# groundhog-1 in sysone: design and plan

Status: plan approved 2026-12-02 (text-only v1). R1 (NVFP4 reference) and G0 are done; B1 added a bf16 reference.

## 1. Model

`Code4me2/groundhog-1-NVFP4` (private), quantized from `baselabs/groundhog-1` @ `f4e4a46e`. The base is Gemma 4
26B-A4B, a multimodal MoE decision model. It uses the same request API and `slot_lm` readout as elephant-1.

- Local copy: `~/Desktop/hf_models/groundhog-1-nvfp4`. The weights must never go in the repo.
- Upstream reference: OneJev @ `81ce62f` + groundhog's `serve.patch`, pinned to transformers 5.17.0.
  - Fetch the patch from `baselabs/groundhog-1`.
  - The patch serves the model text-only through `Gemma4ForConditionalGeneration` with SDPA and `grouped_mm` experts.

### Text decoder (`config.json` `text_config`)

| | sliding layers (25) | full layers (5: 5, 11, 17, 23, 29) |
|---|---|---|
| mask | causal, window 1024 | block-bidirectional (prefix block, suffix block), same as elephant |
| q heads × head_dim | 16 × 256 | 16 × 512 |
| kv heads | 8, separate k/v projections | 2, `attention_k_eq_v`: v = the k projection, no `v_proj` |
| RoPE | default, θ 1e4, full head | `proportional`, θ 1e6, `partial_rotary_factor` 0.25 |

The rest of the decoder:
- **Hidden size and vocabulary:** hidden 2816, vocab 262144, tied embeddings.
- **Embedding scale:** embeddings are multiplied by sqrt(hidden).
- **Logit softcap:** final logits are softcapped, 30·tanh(x/30), before the slot softmax.
- **Norms:** RMSNorm is `x * w`, not `x * (1+w)`, and computes in fp32.
- **Per-head norms:** q_norm and k_norm have weights; v_norm has none.
- **Attention scale:** the scale is 1.0.
- **Layer flow:**
  - `h = x + post_attn_norm(attn(input_norm(x)))`
  - `m = post_ff_norm_1(mlp(pre_ff_norm(h))) + post_ff_norm_2(experts(pre_ff_norm_2(h), route(h)))`
  - `out = (h + post_ff_norm(m)) * layer_scalar`
- **Router:**
  - Input: `rmsnorm_noscale(h) * scale * hidden^-0.5`.
  - Scores: `proj`, then a softmax in fp32.
  - Selection: top-8 of the 128 experts; the top-8 weights are renormalized to sum to 1.
  - Final weights: multiplied by `per_expert_scale[idx]`.
- **Activation:** dense MLP (2112) and experts (704) both use `gelu_pytorch_tanh(gate) * up`.

### Quantization (compressed-tensors `nvfp4-pack-quantized`, W4A4)

Only the dense MLP and the expert projections are NVFP4: 30 × (3 + 128 × 3) = 11,610 projections. Each one carries
its own `weight_global_scale` and `input_global_scale`. Everything else is bf16 and stays bf16. We never change which
weights are quantized.

Per-expert input scales mean each expert quantizes its own copy of the routed activations. Whether gate and up share
an input scale must be checked in the data; do not assume it.

### Not in v1

- The vision tower and the image-aware sliding mask.
- Inputs beyond the length the reference validated. The README notes 93–624-token branches; R1/B1 validate up to 4k
  and L1-long up to 130.8k tokens per branch (docs/L1-long.md). Since the G2 evaluation the default `fp4` numerics
  serve 131,072 tokens per branch and 262,144 per request; `qdq` keeps qev's 32,768 / 65,536 (docs/G2.md).

## 2. Throughput targets

Estimated active compute is about 3.1 G multiply-adds per token:
- bf16 attention projections: about 36%;
- the FP4 dense MLP: about 17%;
- the FP4 experts: about 46%.

A first-principles estimate for GB10 at 16k-token batches is about 18–20k tok/s. Published numbers for comparison:
- GB10, base model in NVFP4, SGLang or vLLM: about 4.4k tok/s for one stream and about 7k tok/s across 4 streams.
- B200, bf16, vLLM PR #69478 (8k prompts): about 111k tok/s.

## 3. Workstreams

- **R1 — reference and gates** (branch `ws/r1-groundhog-ref`):
  - Done: docs/R1.md (findings, including a serve.patch overrides-key mismatch and the 4096-token R1 range).
  - Build a reference venv: transformers 5.17.0, OneJev + groundhog `serve.patch`, compressed-tensors decompress (W4A4 QDQ).
  - Produce goldens: per-branch probabilities and layer taps, including run-to-run and batched-vs-sequential spread.
  - Run the labeled eval set on the reference.
  - Fix and commit the gates in `tolerances` before any sysone groundhog output exists.
- **G0 — correct engine** (branch `ws/g0-gemma4-engine`):
  - Add a Gemma 4 model family selected by `model_type`:
    - config, weights and CPU reference;
    - frontend template and tokenizer;
    - the GPU forward with correctness-first kernels: sliding window, both head dims, MoE.
  - Elephant must stay bit-identical.
  - Then evaluate against R1's committed gates.
  - Done: docs/G0.md "Evaluation against R1's gates" (all gates pass with the reference's SDPA-block attention and
    QDQ GEMM numerics; the FP4-MMA mode fails only the layer-0 hidden-state gate).
- **B1 — bf16 reference and bf16-anchored gates** (branch `ws/b1-groundhog-bf16`):
  - Done: docs/B1.md. The unquantized baselabs/groundhog-1 through R1's harness on R1's inputs; W4A4 vs bf16
    distances (no measurable eval accuracy cost, 12–13% top-1 churn, 4% hidden error at layer 0); the
    `[groundhog_bf16.*]` gates ("no farther from bf16 than the W4A4 reference").
  - Policy: the `qdq` mode keeps every `[groundhog]` gate. The native-FP4 mode must pass `[groundhog_bf16]` plus the
    `[groundhog]` e2e, top-1, card, batch-invariance and eval gates; for that mode only, `[groundhog_bf16.hidden.*]`
    replaces `[groundhog.hidden.*]`.
- **G1 — MoE speed:** routing, gather + per-expert quantize, grouped NVFP4 GEMMs with fixed tiling (batch-invariant),
  and a deterministic combine.
  - Done: docs/G1.md. Device-side grouped MoE and CUDA graphs: 6.3k tok/s at 16k in the `qdq` numerics (the default until 2026-12-03)
    (bit-identical to G0, every gate passes; +42.5 GiB for cached bf16 expert weights) and 8.6k in the fp4 mode.
    After the B1 merge the fp4 mode passes `[groundhog_bf16]` plus R1's e2e, card, top-1, batch-invariance and
    eval gates, so it is accepted under the policy (docs/G1.md, "Evaluation after B1").
  - Since 2026-12-03 the fp4 mode is the default (`SYSONE_G4_FP4_GEMM=fp4`; `qdq` stays available). It is 1.37x faster
    at 16k and needs no bf16 expert cache.
- **G2 — attention speed and long context:** done, docs/G2.md. Retuned reference attention and bit-identical norm
  fusions: 9.6k tok/s at 16k in `fp4` (+11%), 6.7k in `qdq`; every binding gate passes in both modes. Long-context
  engine (chunked MoE, long-input checks, the 131,072 / 262,144 profile); open problem: full-attention layers are
  quadratic and slow at long prefixes (285 s per 131k-token request).
  - Evaluation against `[groundhog_long]` (after the L1-long merge): `fp4` passes every binding long-context gate
    (e2e, eval 9/15 vs the golden's 8/15, bf16-anchored hidden, bit-identical batch invariance), so the long-context
    profile is now its default; `qdq` passes all but the layer-4/5 per-row max (one of 7,913 rows, a near-tie) and
    keeps qev's limits unless `SYSONE_G4_PROFILE=long`. The sliding-window edge is pinned by structural tests.
- **L1-long — long-context reference and gates** (branch `ws/l1-groundhog-long`):
  - Done: docs/L1-long.md. A 10-request set from 7.7k to 130.8k tokens per branch (LongBench-v2 and LEDGAR, labeled).
    Both references (W4A4 QDQ and bf16) run on it through R1's harness in a long-context mode, proven bit-identical
    to the stock path where both fit. The `[groundhog_long.*]` gates are derived from those runs, including a per-row
    max check on the hidden states of layers 0–5.
  - sysone was evaluated against them in the G2 evaluation step (docs/G2.md).
- **Later:** vision.
