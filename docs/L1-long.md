# L1-long: groundhog-1 long-context reference and gates (2026-12-03)

Workstream L1 (long context), branch `ws/l1-groundhog-long`. Not to be confused with docs/L1.md (the earlier elephant
L1 workstream: pinned GEMMs and last-layer trimming).

Goal: reference data and gates that let sysone serve groundhog-1 branches up to 131,072 tokens, the trained length
per complete question branch (model card of baselabs/groundhog-1), with evidence. Until now the groundhog
references (R1, B1) stopped at 4,096 tokens per branch, and the NVFP4 card covers only 93–624-token branches.

sysone was **not** run against any of the data below. The `[groundhog_long]` gate block was derived from reference
runs only and committed before any sysone output was compared with it. The `[groundhog]` and `[groundhog_bf16]`
blocks are unchanged.

## 1. Inputs (`reference/groundhog/build_long_set.py`)

Ten requests, 24 branches and 15 labeled questions, with branches of 7.7k to 130.8k tokens. They are built
deterministically from public sources the project already pins (`reference/eval/fetch.sh` downloads them, checks
their sha256 and reads them as data only):

- **LongBench-v2**: `zai-org/LongBench-v2@2b48e494` `data.json`, licence **Apache-2.0**. Real long documents with
  a labeled four-way multiple-choice question. The request is built exactly as the eval set builds it
  (`build_set.longbench_candidates`): the item's question as a choice over its four choice texts, plus the two
  unlabeled LongBench support questions. For each length target the builder picks the item whose qev `longest` is
  the largest one at or under the target. There is no sampling and no truncation: an item is used whole or not
  at all.
- **LEDGAR**: `coastalcph/lex_glue@c23fdff`, ledgar test split, licence **CC-BY-4.0**. Real contract provisions
  with their headings (100 classes). Whole provisions, in a fixed shuffled order (seed 20261203), are concatenated
  into a numbered contract up to the length target. Each record carries two labeled "needle" questions: "Which
  heading best describes provision k of the contract?", with the 100 headings as options in label-id order, as in
  the eval set's LEDGAR question. The needles sit at about 10% and 90% of the contract, so the answer is
  thousands of tokens from the question.

| record | source (item) | layout | prefix | suffixes | longest | taps |
|---|---|---|---|---|---|---|
| `ledgar-8k` | LEDGAR, 62 provisions, needles 6 and 56 | prefix | 6,985 | 716, 717 | 7,702 | yes |
| `lb-16k` | LongBench-v2 `66ebe0fb…` (Legal, hard; one of the 22 R1 skipped) | prefix | 16,229 | 152, 74, 64 | 16,381 | |
| `lbsuf-16k` | the same document and question, document inside the question, debias 2 | **suffix** | 59 | 16,341 ×2 | 16,400 | yes |
| `lb-32k` | LongBench-v2 `6703933b…` (Literary, hard) | prefix | 32,335 | 105, 74, 64 | 32,440 | |
| `ledgar-32k` | LEDGAR, 208 provisions, needles 21 and 187 | prefix | 31,715 | 717, 718 | 32,433 | yes |
| `lb-64k` | LongBench-v2 `66ed875e…` (Multi-Document Academic, hard) | prefix | 65,087 | 88, 74, 64 | 65,175 | |
| `ledgar-64k` | LEDGAR, 520 provisions, needles 52 and 468 | prefix | 64,301 | 717, 718 | 65,019 | |
| `lb-128k` | LongBench-v2 `6719dc46…` (Dialogue history, hard) | prefix | 130,022 | 139, 74, 64 | 130,161 | |
| `ledgar-128k` | LEDGAR, 923 provisions, needles 92 and 831 | prefix | 129,833 | 717, 718 | 130,551 | yes |
| `mix-128k` | LEDGAR, 951 provisions: 714 in the state, the rest in each question, needles 476 and 832 | **mixed** | 97,689 | 33,080 ×2 | 130,769 | yes |

- **Layouts.** In the long-prefix records (the common case) the document is the shared prefix block. In
  `lbsuf-16k` the document is in the suffix block, which runs bidirectionally in the full-attention layers. In
  `mix-128k` both blocks are long: 97.7k prefix tokens and 33.1k suffix tokens. In `mix-128k` the second needle
  (provision 832) sits in the suffix block, and each suffix block is itself longer than 32,768 tokens.
- **Lengths** are qev's own planning: `decide()` on the weightless reference frontend, as the render goldens
  compute them. `longest` = prefix + the longest suffix. The engine limits in long mode are 131,072 per branch and
  262,144 per request. qev's and sysone's defaults (32,768 and 65,536) accept the five records up to 32.4k tokens and reject the five from `lb-64k` on.
- **Files.** The requests (3.1 MB) live outside the repo in `sysone-ref/golden/dev/groundhog/long/requests.jsonl`.
  The committed manifest is `tests/golden/dev/groundhog/long/set.json`: per record the source item, gold labels,
  token counts and request sha256; the sha256 of the requests file (`b4818fda…`), of the sources and of the
  tokenizer. `build_long_set.py --check` rebuilds both byte for byte (CPU, about 2 min).

## 2. Running 131k tokens faithfully (`reference/groundhog/longctx.py`)

**Why the stock reference cannot.** transformers 5.17 builds each attention mask of a forward up front, dense, as a
[B, 1, Q, KV] boolean (`masking_utils.sdpa_mask`). Gemma 4 needs two of them: the full-attention block mask and the
sliding-window mask. torch's SDPA then materializes an additive bf16 copy of the mask per call. On top of 52 GB of
weights, a 130k-token prefix would need about:
- 17 GB for each boolean mask;
- 34 GB per SDPA call for the additive mask;
- 2 × 11.7 GB of fp32 in the MoE combine (`(proj_out * w)[inv_perm]` over tokens × 8 rows).

On GB10 (128 GB, unified) the stock path ran out of memory at 130k tokens (`attn_only_proof_bf16_128k.log`).

**What the long-context mode changes, and only this.** All three changes are installed by wrapping transformers'
own entry points; every other call runs the stock function with the stock arguments.

1. **Masks are built lazily, by the stock builder.** `ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]` is wrapped. The wrapper
   first takes `sdpa_mask`'s own skip decisions (`_ignore_causal_mask_sdpa`, `_ignore_bidirectional_mask_sdpa`) on
   the same padding mask, so a call that stock runs without a mask (FlashAttention, `is_causal`) still runs without
   one. Masks with at most `chunk` = 4,096 query rows are the stock dense mask. A larger mask becomes a `LazyMask`
   that later asks stock `sdpa_mask` for rows [q0, q1) by passing `q_length = q1 − q0` and `q_offset + q0`.
   `sdpa_mask` evaluates the mask function on `arange(q_length) + q_offset`, so these are exactly rows q0..q1 of the
   dense mask.
2. **SDPA runs per query chunk.** With a `LazyMask`, `ALL_ATTENTION_FUNCTIONS["sdpa"]` repeats K/V once, as stock
   `sdpa_attention_forward` does whenever a mask is passed. It then calls the stock function per block of 4,096
   query rows, with that block's mask rows and the full K and V, and concatenates the outputs. The kernel these
   calls use (memory-efficient, docs/G0.md) computes each output row from its own query row, all keys and its own
   mask row.
3. **The MoE combine runs per block of 16,384 tokens.** Above 16,384 tokens, the experts forward runs the stock
   code up to the down projection: transformers' `grouped_mm_experts_forward` for bf16, or R1's QDQ version of it
   for W4A4. It then evaluates `(proj_out · w)[inv_perm].view(T, 8, H).sum(1)` block by block. These are the same
   elementwise products and the same 8-way fp32 sum per output element.

Nothing else changes: weights, QDQ, RoPE, caches, the readout, and qev's paths and server. `run.py --set long` and
`longctx_proof.py` install the mode. Each run records it (`config.longctx`), along with the allocator setting
(`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), which affects memory only.

### Proof of faithfulness (`reference/groundhog/longctx_proof.py`)

For every record and every reference path, three runs of qev's own `decide()` in one process:
- **stock**: long-context mode off, i.e. the reference exactly as R1 and B1 ran it;
- **verify**: mode on with `verify=True`. Every chunked SDPA call is also run the stock way. Its lazily built mask
  is compared with stock `sdpa_mask`'s dense mask, and its output with the stock output. Every block-wise MoE
  combine is compared with the stock experts forward. All comparisons use `torch.equal`, and any difference raises.
- **chunked**: mode on, no verification, as the long runs use it. Its slot logits must equal stock's bit for bit.

**Result: bit-identical everywhere it could be tested.** That is 29 record × path combinations, every chunked
attention call and every MoE combine, for both weight modes (`sysone-ref/golden/dev/groundhog/long/proof/*.json`):

| weights | records (longest branch) | paths | chunked attention calls verified | MoE combines verified | logits equal to stock |
|---|---|---|---|---|---|
| bf16 | `lbsuf-16k` (16.4k, long suffix), `lb-32k` (32.4k), `ledgar-32k` (32.4k) | all 4 | 30–90 per combination | 0–90 per combination | 12/12 |
| bf16 | `ledgar-8k`, `lb-16k`, MoE block 4,096 instead of 16,384 | batched, per_question | 30–90 | 30–90 | 4/4 |
| bf16 | `lb-64k` (65.2k) | batched, per_question | 30, 90 | 30, 90 | 2/2 |
| W4A4 QDQ | `lbsuf-16k`, `ledgar-32k` | all 4 | 30–60 | 0–60 | 8/8 |
| W4A4 QDQ | `lb-64k` | batched | 30 | 30 | 1/1 |

(A count of 0 MoE combines means that path never sent more than 16,384 tokens through one forward, so the combine
ran stock.) An earlier attention-only version of the mode (no MoE blocks) was also bit-identical: 20/20 on bf16 at
7.7k–32.4k and 2/2 at 65.2k (`proof/attn_only_*.json`).

The verify run asserts the mode's equivalence to the stock code inside every forward, at every layer; the logits
check covers the whole stack. Above 65k tokens the stock path cannot be run on GB10, so there is no stock output to
compare against. The 131k evidence therefore rests on three things:
- the mode's code paths are the same at any length: the same per-chunk calls, more of them;
- `verify` proves those calls equal at up to 16 chunks (65k) and 4 MoE blocks of 16,384 (plus 4,096-token blocks at
  shorter lengths);
- the stock path at 130k tokens failed only for memory: `attn_only_proof_bf16_128k.log` shows the OOM, then qev's
  own fallback from batched to sequential.

**Cost on GB10, the bf16 golden path** (chunked mode; stock in parentheses where it fits):

| longest branch | batched s (stock) | peak GB (stock) | per_question s, all branches |
|---|---|---|---|
| 7.7k | 5.3 (6.5) | 54 (54) | 10 |
| 16.4k | 15 (15) | 58 (59) | 44 |
| 32.4k | 46 (44) | 64 (69) | 133 |
| 65.2k | 154 (149) | 78 (92) | 458 (446) |
| 130.2k | 569 (OOM) | 105 | 1,680 |

Chunking costs at most about 4% in time and lowers the peak. W4A4 QDQ is about 1.3× slower than bf16 at 16k and
about 1.15× at 64k. Model load takes 4–5.5 min per process.

## 3. Reference runs (`run.py --set long`, `reference/groundhog/run_all_long.sh`)

R1's harness, not a fork. `run.py --set long` adds the set, installs the long-context mode, raises the engine's
limits to the set's (131,072 / 262,144) and records all of it in each run's `config`. The paths, qev server,
mask (block-bidirectional, sliding window 1,024), fp32 head, softcap and `slot_lm` readout are R1's and B1's
unchanged. Each run was one part, one process, so its parts share one harness hash.

| run | path | W4A4 QDQ (`gh_long_*`) | bf16 (`bf_long_*`) |
|---|---|---|---|
| `batched` | served path, the **golden** | 10 records | 10 records |
| `batched_r2` | same, fresh process (run to run) | 10 | 10 |
| `sequential` | one suffix forward per branch | 10 | 10 |
| `perq` | one full forward per branch, no cache | 10 | 10 |
| `perq_bN` | all branches of a request in one padded batch, no cache | 5 (records ≤ 32.4k) | 5 |

`perq_bN` is limited to the five records whose requests are at most 33,150 tokens. It needs every branch's full
sequence in one batch (86 GB peak at `lb-32k`), and the 64k and 131k records do not fit in 128 GB.
For the three records with a ~130k prefix, qev's fork budget (200,000 tokens / prefix) gives a suffix chunk of
one branch, so `batched` and `sequential` run the same shapes there and are bit-identical. The noise realizations at
that length are `perq` (full sequence, no cache) and, for `mix-128k`, the batched pair of 33k-token suffixes.

**Taps.** On the five tap records (`ledgar-8k`, `lbsuf-16k`, `ledgar-32k`, `ledgar-128k`, `mix-128k`), every run
saves the residual stream after layers 0, 4, 5, 15, 28 and 29 and the final norm, on a fixed row sample
(`ghref.sample_rows`). The sample keeps every row of a block of at most 1,024 tokens. Of a longer block it keeps:
- the first 32 rows;
- rows 992–1,055 (the sliding-window edge);
- rows 32,736–32,799 when present (sysone's current 32,768 cap);
- 256 strided rows across the block;
- the last 64 rows (near the end; the answer row of a suffix).

That is 7,913 rows per tap per run. Rows are selected on the GPU inside the hook, and their positions are saved
with them (`rows/prefix`, `rows/suffix<b>`). On a tiny random Gemma 4 the sampled taps were checked equal to the
corresponding rows of full taps on all four paths (CPU). The tap files (35–76 MB each) and the part files are in
`sysone-ref/golden/dev/groundhog/{taps,runs/long}/`, with their sha256 in `tests/golden/dev/groundhog/manifest.json`.
The merged runs are committed in `tests/golden/dev/groundhog/long/runs/`.

## 4. Reference noise at long context (all reference-only)

Per option, vs the golden of the same weights (`report.json` `qdq_e2e`, `bf16_noise`):

| pair | records | dp mean | dp p99 | dp max | dlogit p99 | dlogit max | top-1 flips (max golden margin) |
|---|---|---|---|---|---|---|---|
| `gh_long_sequential` ~ `gh_long_batched` | 10 | 0.0025 | 0.059 | 0.205 | 1.36 | 2.11 | 0 / 24 |
| `gh_long_perq` ~ `gh_long_batched` | 10 | 0.0052 | 0.095 | **0.636** | 3.09 | 3.68 | 4 / 24 (0.317) |
| `gh_long_perq_bN` ~ `gh_long_batched` | 5 | 0.0031 | 0.052 | 0.186 | 1.78 | 2.68 | 1 / 12 (0.067) |
| `bf_long_sequential` ~ `bf_long_batched` | 10 | 0.0009 | 0.017 | 0.175 | 0.71 | 1.03 | 0 / 24 |
| `bf_long_perq` ~ `bf_long_batched` | 10 | 0.0016 | 0.029 | 0.180 | 1.10 | 1.39 | 2 / 24 (0.099) |
| `bf_long_perq_bN` ~ `bf_long_batched` | 5 | 0.0007 | 0.014 | 0.049 | 0.64 | 1.04 | 0 / 12 |

**Run to run: bit-identical** for both weights (`batched` vs `batched_r2` in fresh processes: every logit and every
tapped row).

- **bf16 is 3–5× quieter than W4A4 here too** (dp p99 0.017–0.029 vs 0.052–0.095), as at ≤ 4k (B1).
- **Noise does not shrink at long context as it did up to 4k** (R1: dp p99 0.05–0.10 at 1–4k). The largest single
  difference is W4A4 `perq` at 0.636 per option. dp p99 by length, `gh_long_perq` vs golden: 0.17 (≤ 16k), 0.034
  (16–32k), 0.058 (32–64k), 0.103 (64–131k). For bf16 `perq`: 0.033, 0.002, 0.021, 0.078. The 131k records are not
  quieter than the 16k ones; the no-cache full forward drifts most there.
- **Hidden states** (mean / p99 / max of the per-row relative error, sampled rows):
  - W4A4 vs its golden: layer 0 0.0005 / 0.007 / 0.025 (`sequential`) and 0.0053 / 0.024 / 0.062 (`perq`); layer 5 up
    to 0.053 / 0.101 / 0.200; norm up to 0.354 / 0.842 / 1.65.
  - bf16 vs its golden: layer 0 at most 0.002 / 0.007 / 0.060; norm 0.149 / 0.665 / 1.06.

## 5. W4A4 vs bf16 at long context

| W4A4 path vs `bf_long_batched` | dp mean | dp p99 | dp max | dlogit p99 | top-1 flips / 24 |
|---|---|---|---|---|---|
| `gh_long_batched` | 0.0049 | 0.126 | 0.274 | 2.46 | 4 (max bf16 margin 0.151) |
| `gh_long_sequential` | 0.0045 | 0.081 | 0.366 | 2.16 | 4 |
| `gh_long_perq` | 0.0051 | 0.116 | 0.369 | 2.40 | 4 |
| `gh_long_perq_bN` (5 records) | 0.0038 | 0.089 | 0.129 | 2.58 | 0 / 12 |

Hidden states, W4A4 (any path) vs bf16, mean / p50 / p99 / max:
- layer 0: 0.050 / 0.046 / 0.122 / 0.488;
- layer 5: 0.082 / 0.076 / 0.205 / 0.94;
- layer 15: 0.20 / 0.15 / 0.69 / 2.1;
- norm: 0.41 / 0.38 / 0.85 / 1.6.

These are the same as B1's at ≤ 4k (layer 0 mean 0.042, norm 0.413). Quantization moves the residual stream by
the same relative amount at 131k as at 1k. The layer-0 max of 0.488 is one row, the same in every W4A4 path.

## 6. Labeled questions (the long-context eval signal)

15 labeled questions (5 LongBench-v2, 10 LEDGAR needles), correct top-1 per run:

| run | correct | mean p(gold) |
|---|---|---|
| `bf_long_batched` / `_sequential` / `_perq` | 9 / 9 / 9 of 15 | 0.47 / 0.49 / 0.50 |
| `gh_long_batched` / `_sequential` / `_perq` | 8 / 8 / 10 of 15 | 0.45 / 0.46 / 0.48 |
| `*_perq_bN` (7 questions) | 3 (both) | 0.46–0.47 |

Per question (`bf_long_batched`):
- LEDGAR needles at 32k and 64k: 4/4 correct, p(gold) 0.90–0.98.
- At 131k: 1 of 2 in `ledgar-128k` (the needle at 10% of the contract fails, p 0.002) and 2 of 2 in `mix-128k`
  (p 0.51 and 0.27, one needle inside the 33k suffix block).
- LongBench-v2: `lb-32k` and `lb-128k` correct, `lb-16k`, `lbsuf-16k` and `lb-64k` wrong (hard items; four options).
- `ledgar-8k`: wrong on both needles. The gold headings are "Terms" and "Interpretations", and the model picks
  related ones.

So the model still uses context at 131k: it reads a needle 120k tokens before the question with p(gold) 0.53, and
it answers from a 33k suffix block. It is also less sure there than at 32–64k. With 15 questions this is a signal,
not a measurement: one question is 6.7 points.

## 7. The `[groundhog_long]` gates (`reference/groundhog/gates_long.py`)

Derived only from the runs above, with the same rules as the short-context blocks: limit = max(1.5 × measured,
floor), rounded up to 4 significant digits. The block was generated by `gates_long.py --write-tolerances` and sits at
the end of `tests/tolerances.toml`. Its loader is `sysone::tolerances::GroundhogLongGates`; its hidden checks also
fail a candidate measured on a different number of rows than the limits (7,913 per tap: every tap record), so a
candidate missing a record cannot be gated on fewer, easier rows. Tests:
`groundhog_long_gates_are_complete`, `groundhog_long_gates_apply_their_rule`, `groundhog_long_gate_block_is_pinned`,
plus the global `repository_tolerances_are_consistent`. The `[groundhog]` and `[groundhog_bf16]` blocks and their pins
are unchanged.

**Which mode must pass what** (the user's policy, carried to long context):
- `SYSONE_G4_FP4_GEMM=qdq`: every `[groundhog_long.qdq.*]` gate.
- The default fp4 mode: every `[groundhog_long.bf16.*]` gate, plus `[groundhog_long.qdq.e2e]` (including
  `top1_margin`), `[groundhog_long.qdq.batch_invariance]` and `[groundhog_long.qdq.eval]`. As in B1,
  `[groundhog_long.bf16.hidden.*]` replaces the qdq hidden gates for this mode only.
- Both modes: bit-identical alone, packed, and in a larger bucket. The batch-invariance limits here are the
  reference's own envelope, and sysone is held to exact equality.

**Limits** (measured worst reference pair in `tests/tolerances.toml` next to each):

| gate | limits |
|---|---|
| `qdq.e2e` vs `gh_long_batched` | dp p99 0.1427, dp max 0.9538, dlogit p99 4.634, dlogit max 5.526, top1_margin 0.4758 (all from `gh_long_perq`) |
| `qdq.batch_invariance` (candidate vs itself) | dp max 0.3525, dlogit max 3.159 |
| `qdq.eval` | acc_drop 0.2143 (`gh_long_perq_bN` lost 1 of 7; floor one question of 15) |
| `qdq.hidden.<tap>` mean / p99 (/ max) | layer0 0.0080 / 0.0376 / **0.0930**; layer4 0.0735 / 0.151 / **0.347**; layer5 0.0793 / 0.151 / **0.300**; layer15 0.273 / 1.06; layer28 0.683 / 2.03; layer29 0.260 / 0.738; norm 0.531 / 1.26 |
| `bf16.e2e` vs `bf_long_batched` | dp mean 0.00761, dp p99 0.1892, dp max 0.554, dlogit p99 3.877, dlogit max 5.494, top1_disagree 0.25 (floor 2 of 24 branches), top1_margin 0.2266 |
| `bf16.hidden.<tap>` mean / p50 / p99 (/ max) | layer0 0.0747 / 0.0689 / 0.183 / **0.732**; layer4 0.125 / 0.112 / 0.337 / **0.920**; layer5 0.124 / 0.114 / 0.311 / **1.42**; layer15 0.303 / 0.228 / 1.05; layer28 0.772 / 0.595 / 2.04; layer29 0.291 / 0.264 / 0.680; norm 0.634 / 0.586 / 1.28 |

Compared with the ≤ 4k blocks: the qdq e2e limits are looser at long context (dp max 0.95 vs R1's 0.58), because
the no-cache `perq` path at 64–131k moves one option by 0.64. The qdq layer-0 mean (0.008 vs 0.0039) is looser for
the same reason. The bf16-anchored limits are close to B1's (layer-0 mean 0.075 vs 0.0625, norm p99 1.28 vs 1.31),
and its e2e limits are tighter (dp p99 0.19 vs 0.27), since most options here belong to 100-way LEDGAR questions.

**The per-row MAX (layers 0, 4, 5).** It is derived like every other limit: 1.5 × the worst per-row error of a
valid realization. For bf16 the layer-0 max limit, 0.73, comes from one row (position 30,008 of `ledgar-32k`,
0.488 in every W4A4 path). The layer-5 limit, 1.42, is at the level of unrelated rows, so the bf16 max gate
constrains layers 0 and 4 most. Each bf16 max limit is set by a few fixed outlier rows of the W4A4 reference: at
layer 0 that one row (the next worst row of any W4A4 path is about 0.27), at layer 4 row 2,176 of `lbsuf-16k`
(0.613). How much they constrain is measured below (sensitivity): in the fp4 mode a localized defect must reach a
row error of about 0.75 at layer 0 to be caught by them.

**The eval limit's scale.** `acc_drop` 0.2143 is `gh_long_perq_bN`'s loss of 1 of the 7 questions it covers (it
runs only up to 32k), applied as a fraction to all 15 questions: a candidate may lose up to 3 of 15 (0.200) and
pass. The limit is reference-derived and pinned, so it stays; read it as "3 of 15", not "1 of 7".

**The qdq per-row max at layers 4 and 5 and MoE near-ties.** The W4A4 realizations compute prefix rows identically
or nearly so (`sequential` equals the golden there), so none of them resolves a top-k routing near-tie differently,
and the qdq max envelope contains no such row. At `ledgar-128k` prefix row 90,424 the reference itself is at one: `gh_long_perq` vs
the golden is 0.0048 / 0.027 at layers 4 / 5, but the bf16 paths are 0.353 / 0.573. An engine that is faithful to
within ~1e-4 at layer 0 but resolves that near-tie the other way exceeds the qdq layer-4/5 max limits (0.347 /
0.300) on that one row; sysone's qdq mode does exactly that (docs/G2.md: 0.354 / 0.558, and 0.077 / 0.081 from
bf16). So in the qdq mode these two gates demand QDQ's routing at every near-tie, not only faithful arithmetic. The
block is pinned and derived from reference data only; whether to bind, report or re-derive them is the user's
decision.

**Validation** (`report.json` `validation`, all reference data):

- **Every reference path passes:**
  - the four other W4A4 realizations pass every qdq gate and every bf16 gate;
  - the four bf16 realizations, as candidates, pass every bf16 gate;
  - both batch pairs pass `qdq.batch_invariance`.
- **Diagnostics** (reference-harness runs with one deliberate defect, `gh_long_diag_*`, on the W4A4 reference; the five records
  up to 32.4k tokens, `ledgar-8k`, `lb-16k`, `lbsuf-16k`, `lb-32k`, `ledgar-32k`, unless noted):

| candidate | qdq mode (all qdq gates) | fp4 mode (bf16 gates + qdq e2e/batch/eval) |
|---|---|---|
| causal full attention (stock serve.patch) | **rejected**: e2e dp p99 0.181 > 0.143; layer5 mean 0.153 > 0.079, p99, max; deeper means | **rejected**: dlogit p99 4.17 > 3.88; layer5 mean/p50/p99, layer15, layer29, norm; plus qdq e2e dp p99 |
| sliding window 1,536 (window edge 512 off) | **rejected**: e2e dp p99 0.317; every hidden gate of layers 0–5 | **rejected**: dp mean 0.0133 > 0.0076, dp p99 0.32, dlogit p99/max; layers 4–5, 15, 28, 29, norm |
| sliding window 1,025 (off by one) | **rejected only by the hidden gates**: layer0 mean 0.0096 > 0.0080, layer4 max 0.50 > 0.35, layer5 max 0.95 > 0.30 | **passes** (see open problems) |
| a server that truncates the state to 32,768 tokens per branch (`lb-64k`, `ledgar-64k`, `lb-128k`, `ledgar-128k`; `mix-128k` cannot be truncated that way and is skipped) | **rejected**: dp p99 0.234, dlogit p99 7.55, dlogit max 9.50; 2 flips at golden margins up to 0.94. The eval gate alone would pass it: 2 of 15 lost (0.133 ≤ 0.2143; 2 of the 6 questions on the truncated records) | **rejected**: dp mean, dp p99, dp max 0.975, dlogit p99/max, top1_disagree 0.30 > 0.25, 2 flips above 0.227; plus the qdq failures |

  The eval gate is applied as it applies to a candidate: on all 15 questions, the records a defect does not touch
  answering as the golden (`eval_full_set`; the subset count is kept as `eval`). Causal attention loses none, either
  window defect 1 of 15 (0.067): no diagnostic is rejected by the eval gate.

- **Corrupted rows, built from reference data.** `gh_long_perq`'s taps had a fraction of the sampled rows of every
  tapped block (at least one row per block) replaced by another row of the same block.
  - **"0.2%" is 15 of 7,913 rows (0.19%, at least one per block): only the max gates reject it**, in both anchors:
    layer0 max 1.31 > 0.093 (qdq), 1.26 > 0.73 (bf16), and the same at layers 4 and 5. Mean, p50 and p99 pass.
  - **1%** (79 rows) also fails the layer-0 mean and the layer-0/4/5 p99.
  - An unrelated row is a gross error (≥ 1.26 at layer 0), far above every max limit; it shows that the max gates
    exist, not how small a defect they catch. That is the sensitivity below.
- **Sensitivity of the hidden gates** (`validation.sensitivity`). `gh_long_perq`'s taps with chosen sampled rows
  moved by a relative error e (a random direction, in every tap), against both anchors; the smallest e any hidden
  gate catches:

| defect place (rows) | qdq mode | fp4 mode (bf16 hidden gates) |
|---|---|---|
| scattered: one sampled row per tapped block (15) | 0.1 (layer0 max) | 0.75 (layer0 max) |
| one 4,096-position region at 65,536 of both 128k prefixes (19) | 0.1 (layer0 max) | 0.75 (layer0 max) |
| one 4,096-position region of `mix-128k`'s 33k suffix blocks, absolute ~114–118k (62) | 0.1 (layer0 max) | 0.2 (layer0 p99) |
| positions 32,736–32,799 of every prefix that long (128) | 0.05 (layer0 p99) | 0.2 (layer0 p99) |

  So in the fp4 mode a defect confined to a few rows passes the hidden gates up to a row error of about 0.5, at any
  position, including above 65,536. The e2e gates may
  still catch it through the answer positions (the last 64 rows of every block are sampled). The diagnostics above
  cover only the records up to 32.4k (and truncation); no reference run with a defect specific to positions above
  65,536, to chunk boundaries or to the 33k suffix blocks exists. Long-input defects therefore need structural
  tests in the engine as well (docs/G2.md adds the window-edge tests).
- The same diagnostics show the reference's own paths passing on the same records (no gate is tripped by the
  subset alone).

**Reproduce.** `gates_long.py` without `--write-tolerances` or `--write-report` writes nothing (the synthetic
candidates are built in memory; before 2026-12-04 they were written as scratch taps under
`sysone-ref/golden/dev/groundhog/taps/_synthetic/`, outside git and never read by anything else). It recomputes
`report.json` and the block and reports whether both reproduce; both did (2026-12-03). Commits: `3c330f5` (set,
long-context mode, proof tool, loader), `d9b78a6` (runs, block, pin `ff93b131…`).

The review follow-up (2026-12-04) added to the `validation` section only: the full-set eval of the diagnostics, the
corrupted-row counts and the sensitivity table. `gates_long.py --write-report` rewrote `report.json` after checking
that the recomputed block equals the committed one byte for byte; `factor`, `report`, `flips`, `thresholds` and
`validation.reference_paths` are unchanged, and no limit moved (validation never feeds a limit).

**Proof hashes.** The eight faithfulness proof files (`long/proof/*.json`) are recorded with their sha256 under
`long/proof` in `manifest.json`, as the runs and taps are (`longctx_proof.py --record-manifest`, and after every
proof run).

**Harness hashes.** Each run records the sha256 of every `reference/groundhog/*.py` (`harness_sha256`). Every
long run and every full-mode proof recorded the committed (`3c330f5`) `ghref.py`, `run.py`, `longctx.py`,
`build_long_set.py` and `longctx_proof.py`. The attention-only proofs ran an earlier `longctx.py`, from before the
MoE combine existed. `gates_long.py` was edited after the W4A4 runs began, to skip empty pairs in the diagnostics
report; it computes the report and is not run by the reference.

## 8. GPU time

About **13.7 h of GB10 time** (every job through `scripts/gpu.sh`, with model loads of 4–6 min each):

| job | time |
|---|---|
| Faithfulness proofs and 128k timing (`longctx_proof.py`, 8 invocations) | 5.6 h |
| bf16 runs: batched 40 min, sequential 40, perq 89, perq_bN 11, batched_r2 40 | 3.7 h |
| W4A4 runs: batched 41 min, sequential 42, perq 95, perq_bN 12, batched_r2 42 | 3.9 h |
| Diagnostics: causal 8 min, window 1,536 8, window 1,025 8, truncation 12 | 0.6 h |

A full forward costs (bf16, chunked mode) 5 s at 8k, 15 s at 16k, 45 s at 32k, 155 s at 64k and 570 s at 130k
(W4A4 +5–20%). The batched path peaks at 105 GB at 130k. CPU only: set building (2 min) and the tiny-model plumbing
checks.

## 9. Open problems

- **sysone limits.** sysone (and qev) cap gemma4 at 32,768 tokens per branch and 65,536 per request. Serving this
  set needs 131,072 and, for `mix-128k`, 163,849 per request. The engine's memory and bucket sizing at 131k are
  untested. sysone was not run against any of this data, as instructed.
- **Not caught by the fp4 policy: a window edge off by one.** `gh_long_diag_win1025` fails only the qdq hidden
  gates, through the layer-0 mean and the new layer-4/5 max. Under the fp4 policy (bf16 hidden gates plus qdq e2e)
  it passes. A structural test of the window edge (as G0's `cpu_ref` tests) stays necessary; passing these gates is
  necessary, not sufficient.
- **The deep hidden limits are loose**, as in R1 and B1. The p99 limits at layer 15–norm (0.84–2.02) and the bf16
  layer-5 max (1.42) are at or above the ≈ 1.41 of unrelated rows. Only their means (and p50s) constrain.
- **The 131k data are thin.** There are three records at 130k and one noise path (`perq`) that differs from the
  golden there, since `batched` and `sequential` coincide. `perq_bN` cannot run above 33k on GB10. The envelope at
  131k is therefore narrower in kind than at 32k. A second GPU, or a host with more memory, would add `perq_bN` and
  more records.
- **The eval signal is small:** 15 questions, and the limit (0.2143, from 1 of 7 on the `perq_bN` subset) lets a
  candidate lose 3 of 15. It does not catch even the 32k truncation (2 of 15 lost), which the e2e gates reject.
- **qdq per-row max at layers 4/5 binds routing near-ties** (§7): a faithful qdq engine that resolves the
  `ledgar-128k` row-90,424 near-tie differently fails it. A policy decision for the user.
- **Hidden-gate sensitivity is coarse in the fp4 mode** (§7, sensitivity): localized row errors up to ~0.5 pass,
  and no reference diagnostic targets positions above 65,536, chunk boundaries or long suffix blocks.
- **Faithfulness above 65k is argued, not measured.** The stock path cannot run there on GB10 (§2). An 80 GB+ GPU
  with more host memory could run the stock path at 131k and close this.
- **Taps cover 7,913 sampled rows per run**, not every row. A defect confined to rows outside the sample (for
  example one 4,096-row chunk boundary deep in a 131k prefix) is seen only through the end-to-end gates.
