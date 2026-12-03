"""L1 (docs/L1-long.md): the long-context mode of the groundhog reference harness. Query-chunked SDPA with lazily
built masks, so branches up to 131,072 tokens fit on GB10 without changing what the reference computes.

Why: transformers 5.17 builds every attention mask of a forward up front, dense, as [B, 1, Q, KV] booleans
(`masking_utils.sdpa_mask`), and torch's SDPA turns a boolean mask into an additive bf16 one per call. At a
131k-token prefix that is 17 GB per mask (full-attention block mask and sliding-window mask) plus 34 GB per
attention call, next to 52 GB of weights: the stock path cannot run past ~64k tokens on a 128 GB GB10.

What this mode changes, and only this:
  1. Mask construction. `ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]` is wrapped. The wrapper first takes the same
     skip decisions as `sdpa_mask` (`_ignore_causal_mask_sdpa`, `_ignore_bidirectional_mask_sdpa`, on the same
     padding mask), so every call that stock transformers runs without a mask (FlashAttention, `is_causal`) still
     runs without one. A query length up to `chunk` gets stock `sdpa_mask`'s dense mask. Otherwise it returns a
     `LazyMask` that keeps `sdpa_mask`'s arguments and produces rows [q0, q1) by calling stock `sdpa_mask` itself
     with `q_length = q1 - q0` and `q_offset + q0` (sdpa_mask evaluates the mask function on
     `arange(q_length) + q_offset`, so these rows are exactly rows q0..q1 of the dense mask; `verify` checks it).
  2. The SDPA call. `ALL_ATTENTION_FUNCTIONS["sdpa"]` is wrapped: with a `LazyMask` it repeats K/V once (as stock
     `sdpa_attention_forward` does whenever a mask is passed) and calls stock `sdpa_attention_forward` per query
     chunk of `chunk` rows with that chunk's mask rows and the FULL key/value tensors, then concatenates the
     outputs along the query axis. Each output row of torch's memory-efficient kernel (the kernel every masked call
     of this reference runs, docs/G0.md) depends only on its own query row, all keys and its mask row, so the
     chunked call is the same computation; `verify` checks it bit for bit, call by call.
  3. The MoE combine (`lean_moe`). The experts forward (transformers' `grouped_mm_experts_forward` for bf16,
     ghref._qdq_experts_forward for W4A4) builds its weighted expert outputs as one fp32 [tokens x 8, 2816] tensor and
     a permuted copy of it (2 x 11.7 GB at 130k tokens), which with the rest of a 130k-token forward exceeds GB10's
     memory. With more than `moe_block` tokens, the same function runs unchanged up to the down projection, and the
     combine `(proj_out * w)[inv_perm].view(T, 8, H).sum(1).to(bf16)` is evaluated per block of `moe_block` tokens
     (the same elementwise products on the same rows, the same 8-way fp32 sum per output element). `verify` checks
     every such call against the stock function bit for bit.
Every other call (no mask, Q <= chunk, T <= moe_block) is the stock function with the stock arguments.

`install(chunk, verify=False)`; `verify=True` additionally runs the stock dense call for every chunked call,
asserts the assembled lazy mask equals stock `sdpa_mask`'s dense mask and the chunked output is bit-identical,
and continues with the stock output (only possible where the dense path fits; used by longctx_proof.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_CHUNK = 4096
DEFAULT_MOE_BLOCK = 16384


@dataclass
class _State:
    installed: bool = False
    enabled: bool = False
    chunk: int = DEFAULT_CHUNK
    verify: bool = False
    moe_block: int = DEFAULT_MOE_BLOCK
    stats: dict = field(default_factory=lambda: {"lazy_masks": 0, "chunked_calls": 0, "chunks": 0,
                                                 "verified_calls": 0, "verified_masks": 0, "max_q": 0, "max_kv": 0,
                                                 "lean_moe_calls": 0, "verified_moe_calls": 0})


STATE = _State()
_ORIG = {}


class LazyMask:
    """A [B, 1, Q, KV] boolean mask that stock `sdpa_mask` builds row-block by row-block on request."""

    def __init__(self, kw: dict):
        self.kw = kw
        self.shape = (kw["batch_size"], 1, kw["q_length"], kw["kv_length"])

    def rows(self, q0: int, q1: int):
        kw = dict(self.kw)
        kw["q_length"] = q1 - q0
        kw["q_offset"] = self.kw["q_offset"] + q0
        m = _ORIG["sdpa_mask"](**kw)
        assert m is not None and tuple(m.shape) == (self.shape[0], 1, q1 - q0, self.shape[3]), (m, self.shape)
        return m

    def dense(self):
        return _ORIG["sdpa_mask"](**self.kw)


def _lazy_sdpa_mask(batch_size, q_length, kv_length, q_offset=0, kv_offset=0, mask_function=None,
                    attention_mask=None, local_size=None, allow_is_causal_skip=True, allow_is_bidirectional_skip=False,
                    use_vmap=False, device="cpu", **kwargs):
    from transformers import masking_utils as mu

    kw = dict(batch_size=batch_size, q_length=q_length, kv_length=kv_length, q_offset=q_offset, kv_offset=kv_offset,
              mask_function=mask_function if mask_function is not None else mu.causal_mask_function,
              attention_mask=attention_mask, local_size=local_size, allow_is_causal_skip=allow_is_causal_skip,
              allow_is_bidirectional_skip=allow_is_bidirectional_skip, use_vmap=use_vmap, device=device, **kwargs)
    if not STATE.enabled or q_length <= STATE.chunk:
        return _ORIG["sdpa_mask"](**kw)
    # the stock skip decisions, on the stock padding mask (sdpa_mask's first lines)
    padding_mask = mu.prepare_padding_mask(attention_mask, kv_length, kv_offset)
    if allow_is_causal_skip and mu._ignore_causal_mask_sdpa(padding_mask, q_length, kv_length, q_offset, kv_offset,
                                                            local_size):
        return None
    if allow_is_bidirectional_skip and mu._ignore_bidirectional_mask_sdpa(padding_mask, kv_length, local_size):
        return None
    # rows are materialized later, with the skips off (they were decided above, for the whole mask)
    kw["allow_is_causal_skip"] = False
    kw["allow_is_bidirectional_skip"] = False
    STATE.stats["lazy_masks"] += 1
    return LazyMask(kw)


class _NoGroups:
    """Stand-in module for the per-chunk calls: K/V are already repeated, so no further repeat_kv."""

    def __init__(self, module):
        self.num_key_value_groups = 1
        self.is_causal = getattr(module, "is_causal", True)


def _chunked_sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs):
    import torch
    from transformers.integrations.sdpa_attention import repeat_kv

    orig = _ORIG["sdpa_attention_forward"]
    if not isinstance(attention_mask, LazyMask):
        return orig(module, query, key, value, attention_mask, **kwargs)
    assert kwargs.get("position_bias") is None and not kwargs.get("is_causal"), kwargs.keys()
    B, H, Q, D = query.shape
    assert attention_mask.shape[0] == B and attention_mask.shape[2] == Q and attention_mask.shape[3] == key.shape[2], \
        (attention_mask.shape, query.shape, key.shape)
    groups = getattr(module, "num_key_value_groups", 1)
    key0, value0 = key, value
    if groups > 1:  # stock sdpa_attention_forward repeats K/V whenever a mask is passed (use_gqa_in_sdpa is False)
        key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    proxy = _NoGroups(module)
    outs = []
    for q0 in range(0, Q, STATE.chunk):
        q1 = min(Q, q0 + STATE.chunk)
        m = attention_mask.rows(q0, q1)
        o, _ = orig(proxy, query[:, :, q0:q1], key, value, m, **kwargs)
        outs.append(o)
        del m
        STATE.stats["chunks"] += 1
    out = torch.cat(outs, dim=1)
    del outs
    STATE.stats["chunked_calls"] += 1
    STATE.stats["max_q"] = max(STATE.stats["max_q"], Q)
    STATE.stats["max_kv"] = max(STATE.stats["max_kv"], key.shape[2])
    if STATE.verify:
        dense = attention_mask.dense()
        assembled = torch.cat([attention_mask.rows(q0, min(Q, q0 + STATE.chunk)) for q0 in range(0, Q, STATE.chunk)],
                              dim=2)
        if not torch.equal(dense, assembled):
            raise AssertionError(f"lazy mask rows differ from sdpa_mask's dense mask {tuple(dense.shape)}")
        del assembled
        STATE.stats["verified_masks"] += 1
        ref, _ = orig(module, query, key0, value0, dense, **kwargs)
        if not torch.equal(ref, out):
            bad = (ref != out).any(dim=-1).any(dim=-1)
            raise AssertionError(f"chunked SDPA differs from the stock call: {int(bad.sum())} of {Q} query rows, "
                                 f"q {tuple(query.shape)} kv {tuple(key.shape)}")
        STATE.stats["verified_calls"] += 1
        return ref, None
    return out, None


def _lean_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """The stock experts forward (bf16: transformers 5.17 `grouped_mm_experts_forward`; W4A4: ghref's QDQ version of
    it) with the final combine evaluated per block of STATE.moe_block tokens. Up to the down projection this is the
    stock code; the sentinel masks of the bf16 function are kept (no sentinel experts occur: they are identities)."""
    import torch
    from compressed_tensors.quantization.lifecycle.forward import forward_quantize
    from transformers.integrations.moe import _grouped_linear

    stock = self._lean_stock
    num_tokens = hidden_states.size(0)
    if not STATE.enabled or num_tokens <= STATE.moe_block:
        return stock(hidden_states, top_k_index, top_k_weights)
    qdq_mode = hasattr(self, "_qdq_in")
    device = hidden_states.device
    num_top_k = top_k_index.size(-1)
    hidden_dim = hidden_states.size(-1)
    sample_weights = top_k_weights.reshape(-1)
    expert_ids = top_k_index.reshape(-1)
    expert_ids_g, perm = torch.sort(expert_ids)
    selected_hidden_states_g = hidden_states[perm // num_top_k]
    sample_weights_g = sample_weights[perm]
    histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
    tokens_per_expert = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
    assert not self.has_bias and self.has_gate
    if qdq_mode:
        counts = tokens_per_expert.int().tolist()
        args = self._qdq_args

        def qdq(x, holders):
            out, start = torch.empty_like(x), 0
            for e, n in enumerate(counts):
                if n:
                    out[start:start + n] = forward_quantize(holders[e], x[start:start + n], "input", args)
                    start += n
            assert start == x.shape[0]
            return out

        selected_hidden_states_g = qdq(selected_hidden_states_g, self._qdq_in)
        proj_out = _grouped_linear(selected_hidden_states_g, self.gate_up_proj, offsets, bias=None,
                                   is_transposed=self.is_transposed)
        del selected_hidden_states_g
        proj_out = self._apply_gate(proj_out)
        proj_out = qdq(proj_out, self._qdq_down)
        proj_out = _grouped_linear(proj_out, self.down_proj, offsets, bias=None, is_transposed=self.is_transposed)
    else:
        sentinel_mask = (expert_ids_g >= self.num_experts).unsqueeze(-1)
        expert_ids_g.clamp_(max=self.num_experts - 1)
        selected_hidden_states_g.masked_fill_(sentinel_mask, 0.0)
        proj_out = _grouped_linear(selected_hidden_states_g, self.gate_up_proj, offsets, bias=None,
                                   is_transposed=self.is_transposed)
        del selected_hidden_states_g
        proj_out = proj_out.masked_fill(sentinel_mask, 0.0)
        proj_out = self._apply_gate(proj_out)
        proj_out = _grouped_linear(proj_out, self.down_proj, offsets, bias=None, is_transposed=self.is_transposed)
        proj_out = proj_out.masked_fill(sentinel_mask, 0.0)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=device)
    out = torch.empty((num_tokens, hidden_dim), dtype=hidden_states.dtype, device=device)
    B = STATE.moe_block
    for t0 in range(0, num_tokens, B):
        t1 = min(num_tokens, t0 + B)
        rows = inv_perm[t0 * num_top_k:t1 * num_top_k]
        w = proj_out[rows] * sample_weights_g[rows].unsqueeze(-1)  # = (proj_out * w_g)[inv_perm] on these rows
        out[t0:t1] = w.view(t1 - t0, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)
        del w
    del proj_out
    STATE.stats["lean_moe_calls"] += 1
    if STATE.verify:
        ref = stock(hidden_states, top_k_index, top_k_weights)
        if not torch.equal(ref, out):
            raise AssertionError(f"lean MoE combine differs from the stock experts forward at {num_tokens} tokens")
        STATE.stats["verified_moe_calls"] += 1
        return ref
    return out


def install_lean_moe(model) -> int:
    """Route every decoder layer's experts through `_lean_experts_forward`, keeping the stock forward it had (the
    W4A4 QDQ one ghref installed, or transformers' grouped_mm through the experts interface) as `_lean_stock`."""
    lm = model.model.language_model
    n = 0
    for layer in lm.layers:
        ex = layer.experts
        if getattr(ex, "_lean_stock", None) is not None:
            continue
        ex._lean_stock = ex.forward  # bound: the QDQ override or the class forward (experts-interface dispatch)
        ex.forward = _lean_experts_forward.__get__(ex)
        n += 1
    return n


def install(chunk: int = DEFAULT_CHUNK, verify: bool = False) -> dict:
    """Wrap transformers' sdpa mask builder and sdpa attention function (idempotent; `enable` toggles)."""
    from transformers import masking_utils as mu
    from transformers.integrations import sdpa_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    assert chunk >= 128 and chunk % 128 == 0, chunk
    if not STATE.installed:
        _ORIG["sdpa_mask"] = mu.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
        assert _ORIG["sdpa_mask"] is mu.sdpa_mask, "another sdpa mask builder is installed"
        _ORIG["sdpa_attention_forward"] = ALL_ATTENTION_FUNCTIONS["sdpa"]
        assert _ORIG["sdpa_attention_forward"] is sdpa_attention.sdpa_attention_forward
        mu.ALL_MASK_ATTENTION_FUNCTIONS["sdpa"] = _lazy_sdpa_mask
        ALL_ATTENTION_FUNCTIONS["sdpa"] = _chunked_sdpa_attention_forward
        STATE.installed = True
    STATE.enabled, STATE.chunk, STATE.verify = True, chunk, verify
    return describe()


def enable(on: bool) -> None:
    assert STATE.installed or not on
    STATE.enabled = on


def describe() -> dict:
    return {"mode": "query-chunked sdpa, lazy sdpa_mask rows, block-wise MoE combine (reference/groundhog/longctx.py)",
            "chunk_rows": STATE.chunk, "moe_block_tokens": STATE.moe_block, "enabled": STATE.enabled,
            "verify": STATE.verify}


def reset_stats() -> dict:
    old = dict(STATE.stats)
    for k in STATE.stats:
        STATE.stats[k] = 0
    return old
