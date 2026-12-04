//! Gemma 4 decoder kernels (G0, docs/GROUNDHOG.md §1, docs/G0.md): correctness first, every op in the reference's
//! order with its bf16 rounding points (transformers 5.17 `modeling_gemma4.py`, compressed-tensors QDQ for NVFP4).
//!
//! | kernel | reference |
//! |---|---|
//! | [`kernels::g4_rms_norm`] | `Gemma4RMSNorm`: `bf16((x · pow(mean(x²) + eps, -0.5)) · w)` in fp32 (no `1 + w`); without weight (`with_scale=False`) `bf16(x · r)` |
//! | [`kernels::g4_add_norm`] | `residual + post_attention_layernorm(o)`: `r = bf16(r + bf16(norm(o) · w))`, in place |
//! | [`kernels::g4_ffn_out`] | `h1 = bf16(norm(mlp)·w1)`, `h2 = bf16(norm(moe)·w2)`, `m = bf16(h1 + h2)`, `r = bf16(r + bf16(norm(m)·w))`, `r = bf16(r · layer_scalar)`, in place |
//! | [`kernels::g4_router_norm`] | `Gemma4TextRouter`: `bf16(bf16(bf16(norm(x)) · scale) · hidden^-0.5)` |
//! | [`kernels::g4_router_topk`] | fp32 softmax of the bf16 router logits, top-k (ties: lower index), renormalised in fp32, `· per_expert_scale[idx]` |
//! | [`kernels::g4_rms_norm_nvfp4`] | `g4_rms_norm` (weighted) then NVFP4 quantization of the bf16 row (compressed-tensors) |
//! | [`kernels::g4_gelu_mul_nvfp4`] | `bf16(bf16(gelu_tanh(g)) · u)` then NVFP4 quantization, with one global scale per row (per expert) or per launch |
//! | [`kernels::g4_gather_quant`] | rows of `x` gathered by expert order, NVFP4-quantized with each row's expert's input scale |
//! | [`kernels::g4_moe_combine`] | `bf16(Σ_k f32(y[row(t,k)]) · w[t,k])` in fp32, k in top-k order (`grouped_mm_experts_forward`) |
//! | [`kernels::g4_embed_scale`] | `bf16(embed[id] · s)` (`Gemma4TextScaledWordEmbedding`) |
//! | [`kernels::g4_scale_rows`] | `bf16(x · s)` |
//! | [`kernels::g4_gather_rows`] | `out[i] = src[idx[i]]` (the answer rows) |
//! | [`kernels::g4_softcap`] | `tanh(x / cap) · cap` in fp32 (the final logit softcap on the fp32 slot logits) |
//! | [`head_kernels::g4_head_norm_rope`] | per-head `q_norm`/`k_norm` (weighted) or `v_norm` (no weight), then rotate-half RoPE on bf16 tensors |
//! | [`attn_kernels::g4_attn`] | SDPA with the reference's FlashAttention / memory-efficient numerics (key blocks, bf16 P), scale 1.0, GQA, masks from a work list (see [`G4AttnPlan`]) |
//!
//! Tiles must be powers of two: a row of `N` columns (2816 for groundhog-1) is held in a `[1, NP]` tile, `NP` the next
//! power of two; loads past `N` read zeros (the partition views pad with zero) and stores past `N` are clipped, so
//! the padding never changes a statistic (sums of squares and maxima see zeros, means divide by `N`).

pub mod moe;

use crate::contract::Segment;
use anyhow::{Context as _, Result, bail, ensure};
use cuda_async::device_buffer::DevicePointer;
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::half::bf16;
use cutile::prelude::*;

/// Next power of two of a row length (the tile width).
pub fn np2(n: usize) -> usize {
    n.next_power_of_two()
}

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    /// `x · pow(sum(x²)/n + eps, -0.5)` in fp32, `[1, NP]` with zero padding past `n`.
    fn rms_scale<const NP: i32>(xf: Tile<f32, { [1, NP] }>, n: f32, eps: f32) -> Tile<f32, { [1, NP] }> {
        let ss: Tile<f32, { [1] }> = reduce_sum(xf * xf, 1i32);
        let ss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let inv: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ss / n + eps), ftz::Disabled);
        let inv: f32 = tile_to_scalar(inv);
        xf * inv.broadcast(const_shape![1, NP])
    }

    /// `bf16(rms_scale(x) · w)` as f32 values (`wf`: the f32 weight row).
    fn norm_w<const NP: i32>(xf: Tile<f32, { [1, NP] }>, wf: Tile<f32, { [1, NP] }>, n: f32, eps: f32)
        -> Tile<f32, { [1, NP] }> {
        let y: Tile<f32, { [1, NP] }> = rms_scale(xf, n, eps) * wf;
        let yb: Tile<bf16, { [1, NP] }> = convert_tile(y);
        convert_tile(yb)
    }

    /// Quantize a `[R, C]` tile of bf16-valued activations to NVFP4 under global scale `igs` (a copy of
    /// `crate::kernels::nvfp4::kernels::nvfp4_quantize_tile`: cuTile modules cannot share device functions).
    pub fn quant_tile<const R: i32, const C: i32, const G: i32>(
        x: Tile<f32, { [R, C] }>,
        igs: f32,
    ) -> (Tile<f4e2m1fn, { [R, C] }>, Tile<f8e4m3fn, { [R, G] }>) {
        let xg: Tile<f32, { [R, G, 16] }> = x.reshape(const_shape![R, G, 16]);
        let amax: Tile<f32, { [R, G] }> = reduce_max(absf(xg), 2i32);
        let six: Tile<f32, { [R, G] }> = constant(6.0f32, const_shape![R, G]);
        let s_div: Tile<f32, { [R, G] }> = divf(amax, six, rounding::NearestEven, ftz::Disabled);
        let s_bf: Tile<bf16, { [R, G] }> = ftof(s_div, rounding::NearestEven);
        let s_bf32: Tile<f32, { [R, G] }> = convert_tile(s_bf);
        let igs_g: Tile<f32, { [R, G] }> = broadcast_scalar(igs, const_shape![R, G]);
        let t: Tile<f32, { [R, G] }> = mulf(igs_g, s_bf32, rounding::NearestEven, ftz::Disabled);
        let e4m3_max: Tile<f32, { [R, G] }> = constant(448.0f32, const_shape![R, G]);
        let t: Tile<f32, { [R, G] }> = minf(t, e4m3_max, nan::Disabled, ftz::Disabled);
        let s8: Tile<f8e4m3fn, { [R, G] }> = ftof(t, rounding::NearestEven);
        let s8f: Tile<f32, { [R, G] }> = convert_tile(s8);
        let zero: Tile<f32, { [R, G] }> = constant(0.0f32, const_shape![R, G]);
        let is_zero = cmpf(s8f, zero, predicate::Equal, cmp_ordering::Ordered);
        let eps: Tile<f32, { [R, G] }> = constant(0.125f32, const_shape![R, G]);
        let scale: Tile<f32, { [R, G] }> = select(is_zero, eps, s8f);
        let scale8: Tile<f8e4m3fn, { [R, G] }> = ftof(scale, rounding::NearestEven);
        let eff: Tile<f32, { [R, G] }> = divf(scale, igs_g, rounding::NearestEven, ftz::Disabled);
        let eff_b: Tile<f32, { [R, G, 16] }> = eff.reshape(const_shape![R, G, 1]).broadcast(const_shape![R, G, 16]);
        let y: Tile<f32, { [R, G, 16] }> = divf(xg, eff_b, rounding::NearestEven, ftz::Disabled);
        let lim: Tile<f32, { [R, G, 16] }> = constant(6.0f32, const_shape![R, G, 16]);
        let nlim: Tile<f32, { [R, G, 16] }> = constant(-6.0f32, const_shape![R, G, 16]);
        let y: Tile<f32, { [R, G, 16] }> = minf(y, lim, nan::Disabled, ftz::Disabled);
        let y: Tile<f32, { [R, G, 16] }> = maxf(y, nlim, nan::Disabled, ftz::Disabled);
        let pzero: Tile<f32, { [R, G, 16] }> = constant(0.0f32, const_shape![R, G, 16]);
        let y: Tile<f32, { [R, G, 16] }> = addf(y, pzero, rounding::NearestEven, ftz::Disabled);
        let q: Tile<f4e2m1fn, { [R, G, 16] }> = ftof(y, rounding::NearestEven);
        (q.reshape(const_shape![R, C]), scale8)
    }

    fn scalar_i32(part: &Partition<i32, { [1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = part.load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn scalar_f32(part: &Partition<f32, { [1] }>, i: i32) -> f32 {
        let v: Tile<f32, { [1] }> = part.load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn weight_row<const NP: i32>(w: &Partition<bf16, { [NP] }>) -> Tile<f32, { [1, NP] }> {
        let tw: Tile<bf16, { [NP] }> = w.load([0i32]);
        convert_tile(tw.reshape(const_shape![1, NP]))
    }

    /// `out[t] = bf16(rms_scale(x[t]) · w)` (`HW = 1`) or `bf16(rms_scale(x[t]))` (`HW = 0`, `w` unread). One row
    /// per tile block; grid `(T, 1, 1)`. Generics: `NP, HW`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_rms_norm<const NP: i32, const HW: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        w: &Tensor<bf16, { [-1] }>,
        n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<bf16, { [1, NP] }> = x.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let xf: Tile<f32, { [1, NP] }> = convert_tile(tx);
        let y: Tile<f32, { [1, NP] }> = rms_scale(xf, n, eps);
        let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
        if HW == 1i32 {
            let wp: Partition<bf16, { [NP] }> = w.partition(const_shape![NP]);
            let wf: Tile<f32, { [1, NP] }> = weight_row(&wp);
            let yw: Tile<f32, { [1, NP] }> = y * wf;
            let yb: Tile<bf16, { [1, NP] }> = convert_tile(yw);
            po.store(yb, [pid.0, 0i32]);
        } else {
            let yb: Tile<bf16, { [1, NP] }> = convert_tile(y);
            po.store(yb, [pid.0, 0i32]);
        }
    }

    /// `r[t] = bf16(r[t] + bf16(rms_scale(x[t]) · w))` in place. Generics: `NP`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_add_norm<const NP: i32>(
        r: &Tensor<bf16, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        w: &Tensor<bf16, { [-1] }>,
        n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<bf16, { [1, NP] }> = x.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let xf: Tile<f32, { [1, NP] }> = convert_tile(tx);
        let wp: Partition<bf16, { [NP] }> = w.partition(const_shape![NP]);
        let wf: Tile<f32, { [1, NP] }> = weight_row(&wp);
        let y: Tile<f32, { [1, NP] }> = norm_w(xf, wf, n, eps);
        let mut pr = unsafe { r.partition_full_mut(const_shape![1, NP]) };
        let tr: Tile<bf16, { [1, NP] }> = unsafe { pr.load([pid.0, 0i32]) };
        let trf: Tile<f32, { [1, NP] }> = convert_tile(tr);
        let sumf: Tile<f32, { [1, NP] }> = trf + y;
        let sb: Tile<bf16, { [1, NP] }> = convert_tile(sumf);
        pr.store(sb, [pid.0, 0i32]);
    }

    /// The end of a decoder layer, in place on the residual `r`:
    /// `m = bf16(bf16(norm(a)·w1) + bf16(norm(b)·w2))`, `h = bf16(r + bf16(norm(m)·w))`, `r = bf16(h · ls)`.
    /// Generics: `NP`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_ffn_out<const NP: i32>(
        r: &Tensor<bf16, { [-1, -1] }>,
        a: &Tensor<bf16, { [-1, -1] }>,
        b: &Tensor<bf16, { [-1, -1] }>,
        w1: &Tensor<bf16, { [-1] }>,
        w2: &Tensor<bf16, { [-1] }>,
        w: &Tensor<bf16, { [-1] }>,
        n: f32,
        eps: f32,
        ls: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let ta: Tile<bf16, { [1, NP] }> = a.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let tb: Tile<bf16, { [1, NP] }> = b.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let af: Tile<f32, { [1, NP] }> = convert_tile(ta);
        let bf: Tile<f32, { [1, NP] }> = convert_tile(tb);
        let w1p: Partition<bf16, { [NP] }> = w1.partition(const_shape![NP]);
        let w2p: Partition<bf16, { [NP] }> = w2.partition(const_shape![NP]);
        let wp: Partition<bf16, { [NP] }> = w.partition(const_shape![NP]);
        let w1f: Tile<f32, { [1, NP] }> = weight_row(&w1p);
        let w2f: Tile<f32, { [1, NP] }> = weight_row(&w2p);
        let wf: Tile<f32, { [1, NP] }> = weight_row(&wp);
        let h1: Tile<f32, { [1, NP] }> = norm_w(af, w1f, n, eps);
        let h2: Tile<f32, { [1, NP] }> = norm_w(bf, w2f, n, eps);
        let hs: Tile<f32, { [1, NP] }> = h1 + h2;
        let m: Tile<bf16, { [1, NP] }> = convert_tile(hs);
        let mf: Tile<f32, { [1, NP] }> = convert_tile(m);
        let y: Tile<f32, { [1, NP] }> = norm_w(mf, wf, n, eps);
        let mut pr = unsafe { r.partition_full_mut(const_shape![1, NP]) };
        let tr: Tile<bf16, { [1, NP] }> = unsafe { pr.load([pid.0, 0i32]) };
        let trf: Tile<f32, { [1, NP] }> = convert_tile(tr);
        let hsum: Tile<f32, { [1, NP] }> = trf + y;
        let h: Tile<bf16, { [1, NP] }> = convert_tile(hsum);
        let hf: Tile<f32, { [1, NP] }> = convert_tile(h);
        let lsb: Tile<f32, { [1, NP] }> = ls.broadcast(const_shape![1, NP]);
        let hl: Tile<f32, { [1, NP] }> = hf * lsb;
        let o: Tile<bf16, { [1, NP] }> = convert_tile(hl);
        pr.store(o, [pid.0, 0i32]);
    }

    /// The post-attention norms of a layer in one pass per row (G2): `h = bf16(r + bf16(rms_scale(o) · w_post))` in
    /// place on `r`; then from `h` the dense MLP's NVFP4 input `quant(bf16(rms_scale(h) · w_ff), igs)` (`q`, `s`),
    /// the router input `bf16(bf16(bf16(rms_scale(h)) · scale) · root)` (`rn`) and the experts' input
    /// `bf16(rms_scale(h) · w_ff2)` (`xe`). The same arithmetic as `g4_add_norm`, `g4_rms_norm_nvfp4`,
    /// `g4_router_norm` and `g4_rms_norm` (one `rms_scale` of `h` shared by the three), with `h` read once.
    /// One row per tile block. Generics: `NP, NP/2, NP/16`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_post_attn<const NP: i32, const NPP: i32, const G: i32>(
        r: &Tensor<bf16, { [-1, -1] }>,
        o: &Tensor<bf16, { [-1, -1] }>,
        w_post: &Tensor<bf16, { [-1] }>,
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w_ff: &Tensor<bf16, { [-1] }>,
        rn: &Tensor<bf16, { [-1, -1] }>,
        rscale: &Tensor<bf16, { [-1] }>,
        xe: &Tensor<bf16, { [-1, -1] }>,
        w_ff2: &Tensor<bf16, { [-1] }>,
        n: f32,
        eps: f32,
        igs: f32,
        root: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let to: Tile<bf16, { [1, NP] }> = o.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let of: Tile<f32, { [1, NP] }> = convert_tile(to);
        let wpp: Partition<bf16, { [NP] }> = w_post.partition(const_shape![NP]);
        let wpf: Tile<f32, { [1, NP] }> = weight_row(&wpp);
        let y: Tile<f32, { [1, NP] }> = norm_w(of, wpf, n, eps);
        let mut pr = unsafe { r.partition_full_mut(const_shape![1, NP]) };
        let tr: Tile<bf16, { [1, NP] }> = unsafe { pr.load([pid.0, 0i32]) };
        let trf: Tile<f32, { [1, NP] }> = convert_tile(tr);
        let sumf: Tile<f32, { [1, NP] }> = trf + y;
        let h: Tile<bf16, { [1, NP] }> = convert_tile(sumf);
        pr.store(h, [pid.0, 0i32]);
        let hf: Tile<f32, { [1, NP] }> = convert_tile(h);
        let rs: Tile<f32, { [1, NP] }> = rms_scale(hf, n, eps);
        // Dense MLP input, quantized.
        let wfp: Partition<bf16, { [NP] }> = w_ff.partition(const_shape![NP]);
        let wff: Tile<f32, { [1, NP] }> = weight_row(&wfp);
        let y1: Tile<f32, { [1, NP] }> = rs * wff;
        let y1b: Tile<bf16, { [1, NP] }> = convert_tile(y1);
        let y1f: Tile<f32, { [1, NP] }> = convert_tile(y1b);
        let (qt, st) = quant_tile::<1, NP, G>(y1f, igs);
        let mut pq = unsafe { q.partition_full_mut(const_shape![1, NPP]) };
        pq.store(qt.pack(const_shape![1, NPP]), [pid.0, 0i32]);
        let mut ps = unsafe { s.partition_full_mut(const_shape![1, G]) };
        ps.store(st, [pid.0, 0i32]);
        // Router input.
        let rb: Tile<bf16, { [1, NP] }> = convert_tile(rs);
        let rbf: Tile<f32, { [1, NP] }> = convert_tile(rb);
        let sp: Partition<bf16, { [NP] }> = rscale.partition(const_shape![NP]);
        let sf: Tile<f32, { [1, NP] }> = weight_row(&sp);
        let ys: Tile<f32, { [1, NP] }> = rbf * sf;
        let z: Tile<bf16, { [1, NP] }> = convert_tile(ys);
        let zf: Tile<f32, { [1, NP] }> = convert_tile(z);
        let rootb: Tile<f32, { [1, NP] }> = root.broadcast(const_shape![1, NP]);
        let zr: Tile<f32, { [1, NP] }> = zf * rootb;
        let zo: Tile<bf16, { [1, NP] }> = convert_tile(zr);
        let mut prn = unsafe { rn.partition_full_mut(const_shape![1, NP]) };
        prn.store(zo, [pid.0, 0i32]);
        // Experts' input.
        let w2p: Partition<bf16, { [NP] }> = w_ff2.partition(const_shape![NP]);
        let w2f: Tile<f32, { [1, NP] }> = weight_row(&w2p);
        let y2: Tile<f32, { [1, NP] }> = rs * w2f;
        let y2b: Tile<bf16, { [1, NP] }> = convert_tile(y2);
        let mut pxe = unsafe { xe.partition_full_mut(const_shape![1, NP]) };
        pxe.store(y2b, [pid.0, 0i32]);
    }

    /// [`g4_ffn_out`] followed by the next layer's input norm on the new residual (G2): `r` as `g4_ffn_out`, and
    /// `hn = bf16(rms_scale(r) · w_next)` (`g4_rms_norm`'s arithmetic) without reading `r` again. Generics: `NP`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_ffn_out_norm<const NP: i32>(
        r: &Tensor<bf16, { [-1, -1] }>,
        a: &Tensor<bf16, { [-1, -1] }>,
        b: &Tensor<bf16, { [-1, -1] }>,
        w1: &Tensor<bf16, { [-1] }>,
        w2: &Tensor<bf16, { [-1] }>,
        w: &Tensor<bf16, { [-1] }>,
        hn: &Tensor<bf16, { [-1, -1] }>,
        w_next: &Tensor<bf16, { [-1] }>,
        n: f32,
        eps: f32,
        ls: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let ta: Tile<bf16, { [1, NP] }> = a.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let tb: Tile<bf16, { [1, NP] }> = b.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let af: Tile<f32, { [1, NP] }> = convert_tile(ta);
        let bf: Tile<f32, { [1, NP] }> = convert_tile(tb);
        let w1p: Partition<bf16, { [NP] }> = w1.partition(const_shape![NP]);
        let w2p: Partition<bf16, { [NP] }> = w2.partition(const_shape![NP]);
        let wp: Partition<bf16, { [NP] }> = w.partition(const_shape![NP]);
        let w1f: Tile<f32, { [1, NP] }> = weight_row(&w1p);
        let w2f: Tile<f32, { [1, NP] }> = weight_row(&w2p);
        let wf: Tile<f32, { [1, NP] }> = weight_row(&wp);
        let h1: Tile<f32, { [1, NP] }> = norm_w(af, w1f, n, eps);
        let h2: Tile<f32, { [1, NP] }> = norm_w(bf, w2f, n, eps);
        let hs: Tile<f32, { [1, NP] }> = h1 + h2;
        let m: Tile<bf16, { [1, NP] }> = convert_tile(hs);
        let mf: Tile<f32, { [1, NP] }> = convert_tile(m);
        let y: Tile<f32, { [1, NP] }> = norm_w(mf, wf, n, eps);
        let mut pr = unsafe { r.partition_full_mut(const_shape![1, NP]) };
        let tr: Tile<bf16, { [1, NP] }> = unsafe { pr.load([pid.0, 0i32]) };
        let trf: Tile<f32, { [1, NP] }> = convert_tile(tr);
        let hsum: Tile<f32, { [1, NP] }> = trf + y;
        let h: Tile<bf16, { [1, NP] }> = convert_tile(hsum);
        let hf: Tile<f32, { [1, NP] }> = convert_tile(h);
        let lsb: Tile<f32, { [1, NP] }> = ls.broadcast(const_shape![1, NP]);
        let hl: Tile<f32, { [1, NP] }> = hf * lsb;
        let o: Tile<bf16, { [1, NP] }> = convert_tile(hl);
        pr.store(o, [pid.0, 0i32]);
        let of: Tile<f32, { [1, NP] }> = convert_tile(o);
        let rs: Tile<f32, { [1, NP] }> = rms_scale(of, n, eps);
        let wnp: Partition<bf16, { [NP] }> = w_next.partition(const_shape![NP]);
        let wnf: Tile<f32, { [1, NP] }> = weight_row(&wnp);
        let yn: Tile<f32, { [1, NP] }> = rs * wnf;
        let yb: Tile<bf16, { [1, NP] }> = convert_tile(yn);
        let mut ph = unsafe { hn.partition_full_mut(const_shape![1, NP]) };
        ph.store(yb, [pid.0, 0i32]);
    }

    /// Router input: `bf16(bf16(bf16(rms_scale(x)) · scale) · root)`. Generics: `NP`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_router_norm<const NP: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        scale: &Tensor<bf16, { [-1] }>,
        n: f32,
        eps: f32,
        root: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<bf16, { [1, NP] }> = x.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let xf: Tile<f32, { [1, NP] }> = convert_tile(tx);
        let r: Tile<f32, { [1, NP] }> = rms_scale(xf, n, eps);
        let y: Tile<bf16, { [1, NP] }> = convert_tile(r);
        let yf: Tile<f32, { [1, NP] }> = convert_tile(y);
        let sp: Partition<bf16, { [NP] }> = scale.partition(const_shape![NP]);
        let sf: Tile<f32, { [1, NP] }> = weight_row(&sp);
        let ys: Tile<f32, { [1, NP] }> = yf * sf;
        let z: Tile<bf16, { [1, NP] }> = convert_tile(ys);
        let zf: Tile<f32, { [1, NP] }> = convert_tile(z);
        let rootb: Tile<f32, { [1, NP] }> = root.broadcast(const_shape![1, NP]);
        let zr: Tile<f32, { [1, NP] }> = zf * rootb;
        let o: Tile<bf16, { [1, NP] }> = convert_tile(zr);
        let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
        po.store(o, [pid.0, 0i32]);
    }

    /// Top-`TK` routing of one token per tile block: `p = softmax(f32(logits))` over the `NE` experts, the `TK`
    /// largest (descending, ties to the lower expert index), `w = p_k / Σ p_k`, `w · f32(pes[idx])`. Writes
    /// `idx [T, TK]` i32 and `w [T, TK]` f32. Generics: `NE, TK`. (A const generic named `E` collides with the element
    /// type parameter of cuTile's core functions in the cuTile compiler.)
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_router_topk<const NE: i32, const TK: i32>(
        idx: &Tensor<i32, { [-1, -1] }>,
        wout: &Tensor<f32, { [-1, -1] }>,
        logits: &Tensor<bf16, { [-1, -1] }>,
        pes: &Tensor<bf16, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tl: Tile<bf16, { [1, NE] }> = logits.partition(const_shape![1, NE]).load([pid.0, 0i32]);
        let l: Tile<f32, { [1, NE] }> = convert_tile(tl);
        let mxt: Tile<f32, { [1] }> = reduce_max(l, 1i32);
        let mxv: f32 = tile_to_scalar(mxt.reshape(const_shape![]));
        let mxb: Tile<f32, { [1, NE] }> = mxv.broadcast(const_shape![1, NE]);
        let lm: Tile<f32, { [1, NE] }> = l - mxb;
        let e: Tile<f32, { [1, NE] }> = exp(lm);
        let set: Tile<f32, { [1] }> = reduce_sum(e, 1i32);
        let sev: f32 = tile_to_scalar(set.reshape(const_shape![]));
        let seb: Tile<f32, { [1, NE] }> = sev.broadcast(const_shape![1, NE]);
        let p: Tile<f32, { [1, NE] }> = true_div(e, seb);
        let pesp: Partition<bf16, { [NE] }> = pes.partition(const_shape![NE]);
        let pesf: Tile<f32, { [1, NE] }> = weight_row(&pesp);
        let ids1: Tile<i32, { [NE] }> = iota(const_shape![NE]);
        let ids: Tile<i32, { [1, NE] }> = ids1.reshape(const_shape![1, NE]);
        let kk1: Tile<i32, { [TK] }> = iota(const_shape![TK]);
        let kk: Tile<i32, { [1, TK] }> = kk1.reshape(const_shape![1, TK]);
        let big: Tile<i32, { [1, NE] }> = constant(1073741824i32, const_shape![1, NE]);
        let gone: Tile<f32, { [1, NE] }> = constant(-1.0f32, const_shape![1, NE]);
        let zero_e: Tile<f32, { [1, NE] }> = constant(0.0f32, const_shape![1, NE]);
        let mut rem: Tile<f32, { [1, NE] }> = p;
        let mut sel_i: Tile<i32, { [1, TK] }> = constant(0i32, const_shape![1, TK]);
        let mut sel_p: Tile<f32, { [1, TK] }> = constant(0.0f32, const_shape![1, TK]);
        let mut sel_s: Tile<f32, { [1, TK] }> = constant(0.0f32, const_shape![1, TK]);
        for j in 0i32..TK {
            let mt: Tile<f32, { [1] }> = reduce_max(rem, 1i32);
            let mv: f32 = tile_to_scalar(mt.reshape(const_shape![]));
            let mb: Tile<f32, { [1, NE] }> = mv.broadcast(const_shape![1, NE]);
            let hit: Tile<bool, { [1, NE] }> = eq_tile(rem, mb);
            let cand: Tile<i32, { [1, NE] }> = select(hit, ids, big);
            let it: Tile<i32, { [1] }> = reduce_min(cand, 1i32);
            let iv: i32 = tile_to_scalar(it.reshape(const_shape![]));
            let ib: Tile<i32, { [1, NE] }> = iv.broadcast(const_shape![1, NE]);
            let at: Tile<bool, { [1, NE] }> = eq_tile(ids, ib);
            let pe: Tile<f32, { [1, NE] }> = select(at, pesf, zero_e);
            let st: Tile<f32, { [1] }> = reduce_sum(pe, 1i32);
            let sv: f32 = tile_to_scalar(st.reshape(const_shape![]));
            // (A bare loop variable as the receiver of `broadcast` does not type-check in the cuTile compiler.)
            let jb: Tile<i32, { [1, TK] }> = (j + 0i32).broadcast(const_shape![1, TK]);
            let slot: Tile<bool, { [1, TK] }> = eq_tile(kk, jb);
            let ik: Tile<i32, { [1, TK] }> = iv.broadcast(const_shape![1, TK]);
            let mk: Tile<f32, { [1, TK] }> = mv.broadcast(const_shape![1, TK]);
            let sk: Tile<f32, { [1, TK] }> = sv.broadcast(const_shape![1, TK]);
            sel_i = select(slot, ik, sel_i);
            sel_p = select(slot, mk, sel_p);
            sel_s = select(slot, sk, sel_s);
            rem = select(at, gone, rem);
        }
        let sumt: Tile<f32, { [1] }> = reduce_sum(sel_p, 1i32);
        let sumv: f32 = tile_to_scalar(sumt.reshape(const_shape![]));
        let sumb: Tile<f32, { [1, TK] }> = sumv.broadcast(const_shape![1, TK]);
        let wn: Tile<f32, { [1, TK] }> = true_div(sel_p, sumb);
        let wk: Tile<f32, { [1, TK] }> = wn * sel_s;
        let mut pi = unsafe { idx.partition_full_mut(const_shape![1, TK]) };
        pi.store(sel_i, [pid.0, 0i32]);
        let mut pw = unsafe { wout.partition_full_mut(const_shape![1, TK]) };
        pw.store(wk, [pid.0, 0i32]);
    }

    /// `g4_rms_norm` (weighted) with the NVFP4 quantization of the bf16 row: `q [T, N/2]`, `s [T, N/16]`.
    /// Generics: `NP, NP/2, NP/16`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_rms_norm_nvfp4<const NP: i32, const NPP: i32, const G: i32>(
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        w: &Tensor<bf16, { [-1] }>,
        n: f32,
        eps: f32,
        igs: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<bf16, { [1, NP] }> = x.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let xf: Tile<f32, { [1, NP] }> = convert_tile(tx);
        let wp: Partition<bf16, { [NP] }> = w.partition(const_shape![NP]);
        let wf: Tile<f32, { [1, NP] }> = weight_row(&wp);
        let y: Tile<f32, { [1, NP] }> = norm_w(xf, wf, n, eps);
        let (qt, st) = quant_tile::<1, NP, G>(y, igs);
        let mut pq = unsafe { q.partition_full_mut(const_shape![1, NPP]) };
        pq.store(qt.pack(const_shape![1, NPP]), [pid.0, 0i32]);
        let mut ps = unsafe { s.partition_full_mut(const_shape![1, G]) };
        ps.store(st, [pid.0, 0i32]);
    }

    /// `o = bf16(bf16(gelu_tanh(g)) · u)` for `B` columns of row `t` (`g = gu[t, cb·B..]`, `u = gu[t, I + cb·B..]`),
    /// quantized to NVFP4 under the row's global scale (`PR = 1`: `igs_row[t]`; `PR = 0`: `igs`). gelu_tanh as
    /// torch's CUDA kernel: `0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))` in fp32. Grid `(rows, I / B)`.
    /// Generics: `B, B/2, B/16, PR`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_gelu_mul_nvfp4<const B: i32, const BP: i32, const G: i32, const PR: i32>(
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gu: &Tensor<bf16, { [-1, -1] }>,
        igs_row: &Tensor<f32, { [-1] }>,
        inter: i32,
        igs: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let part: Partition<bf16, { [1, B] }> = gu.partition(const_shape![1, B]);
        let tg: Tile<bf16, { [1, B] }> = part.load([pid.0, pid.1]);
        let tu: Tile<bf16, { [1, B] }> = part.load([pid.0, pid.1 + inter / B]);
        let g: Tile<f32, { [1, B] }> = convert_tile(tg);
        let u: Tile<f32, { [1, B] }> = convert_tile(tu);
        let x3: Tile<f32, { [1, B] }> = g * g * g;
        let kappa: Tile<f32, { [1, B] }> = constant(0.044715f32, const_shape![1, B]);
        let beta: Tile<f32, { [1, B] }> = constant(0.7978845608028654f32, const_shape![1, B]);
        let half: Tile<f32, { [1, B] }> = constant(0.5f32, const_shape![1, B]);
        let one: Tile<f32, { [1, B] }> = constant(1.0f32, const_shape![1, B]);
        let kx3: Tile<f32, { [1, B] }> = kappa * x3;
        let gk: Tile<f32, { [1, B] }> = g + kx3;
        let inner: Tile<f32, { [1, B] }> = beta * gk;
        let th: Tile<f32, { [1, B] }> = tanh(inner);
        let opt: Tile<f32, { [1, B] }> = one + th;
        let hg: Tile<f32, { [1, B] }> = half * g;
        let ge: Tile<f32, { [1, B] }> = hg * opt;
        let geb: Tile<bf16, { [1, B] }> = convert_tile(ge);
        let gef: Tile<f32, { [1, B] }> = convert_tile(geb);
        let gu_f: Tile<f32, { [1, B] }> = gef * u;
        let o: Tile<bf16, { [1, B] }> = convert_tile(gu_f);
        let of: Tile<f32, { [1, B] }> = convert_tile(o);
        let igs_p: Partition<f32, { [1] }> = igs_row.partition(const_shape![1]);
        let a: f32 = if PR == 1i32 { scalar_f32(&igs_p, pid.0) } else { igs };
        let (qt, st) = quant_tile::<1, B, G>(of, a);
        let mut pq = unsafe { q.partition_full_mut(const_shape![1, BP]) };
        pq.store(qt.pack(const_shape![1, BP]), [pid.0, pid.1]);
        let mut ps = unsafe { s.partition_full_mut(const_shape![1, G]) };
        ps.store(st, [pid.0, pid.1]);
    }

    /// `q[r], s[r] = quantize(x[perm[r]], igs_row[r])` (the expert-ordered copy of the MoE input). Generics:
    /// `NP, NP/2, NP/16`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_gather_quant<const NP: i32, const NPP: i32, const G: i32>(
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        perm: &Tensor<i32, { [-1] }>,
        igs_row: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let perm_p: Partition<i32, { [1] }> = perm.partition(const_shape![1]);
        let igs_p: Partition<f32, { [1] }> = igs_row.partition(const_shape![1]);
        let src: i32 = scalar_i32(&perm_p, pid.0);
        let a: f32 = scalar_f32(&igs_p, pid.0);
        let tx: Tile<bf16, { [1, NP] }> = x.partition(const_shape![1, NP]).load([src, 0i32]);
        let xf: Tile<f32, { [1, NP] }> = convert_tile(tx);
        let (qt, st) = quant_tile::<1, NP, G>(xf, a);
        let mut pq = unsafe { q.partition_full_mut(const_shape![1, NPP]) };
        pq.store(qt.pack(const_shape![1, NPP]), [pid.0, 0i32]);
        let mut ps = unsafe { s.partition_full_mut(const_shape![1, G]) };
        ps.store(st, [pid.0, 0i32]);
    }

    /// `out[t] = bf16(Σ_{j<K} f32(y[inv[t·K + j]]) · w[t·K + j])`, the sum in fp32 in `j` order. Generics: `NP, K`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_combine<const NP: i32, const K: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
        y: &Tensor<bf16, { [-1, -1] }>,
        inv: &Tensor<i32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let part: Partition<bf16, { [1, NP] }> = y.partition(const_shape![1, NP]);
        let inv_p: Partition<i32, { [1] }> = inv.partition(const_shape![1]);
        let w_p: Partition<f32, { [1] }> = w.partition(const_shape![1]);
        let mut acc: Tile<f32, { [1, NP] }> = constant(0.0f32, const_shape![1, NP]);
        for j in 0i32..K {
            let r: i32 = scalar_i32(&inv_p, pid.0 * K + j);
            let wj: f32 = scalar_f32(&w_p, pid.0 * K + j);
            let ty: Tile<bf16, { [1, NP] }> = part.load([r, 0i32]);
            let yf: Tile<f32, { [1, NP] }> = convert_tile(ty);
            let wb: Tile<f32, { [1, NP] }> = wj.broadcast(const_shape![1, NP]);
            let yw: Tile<f32, { [1, NP] }> = yf * wb;
            acc = acc + yw;
        }
        let o: Tile<bf16, { [1, NP] }> = convert_tile(acc);
        let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
        po.store(o, [pid.0, 0i32]);
    }

    /// `out[i] = src[idx[i]]`. Generics: `NP`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_gather_rows<const NP: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
        src: &Tensor<bf16, { [-1, -1] }>,
        idx: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let idx_p: Partition<i32, { [1] }> = idx.partition(const_shape![1]);
        let row: i32 = scalar_i32(&idx_p, pid.0);
        let t: Tile<bf16, { [1, NP] }> = src.partition(const_shape![1, NP]).load([row, 0i32]);
        let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
        po.store(t, [pid.0, 0i32]);
    }

    /// The scaled word embedding: `out[t] = bf16(f32(table[ids[t]]) · s)`. Generics: `NP`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_embed_scale<const NP: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
        table: &Tensor<bf16, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1] }>,
        s: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let ids_p: Partition<i32, { [1] }> = ids.partition(const_shape![1]);
        let row: i32 = scalar_i32(&ids_p, pid.0);
        let tx: Tile<bf16, { [1, NP] }> = table.partition(const_shape![1, NP]).load([row, 0i32]);
        let xf: Tile<f32, { [1, NP] }> = convert_tile(tx);
        let sb: Tile<f32, { [1, NP] }> = s.broadcast(const_shape![1, NP]);
        let xs: Tile<f32, { [1, NP] }> = xf * sb;
        let o: Tile<bf16, { [1, NP] }> = convert_tile(xs);
        let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
        po.store(o, [pid.0, 0i32]);
    }

    /// `out[t] = bf16(f32(x[t]) · s)`. Generics: `NP`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_scale_rows<const NP: i32>(out: &Tensor<bf16, { [-1, -1] }>, x: &Tensor<bf16, { [-1, -1] }>, s: f32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<bf16, { [1, NP] }> = x.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let xf: Tile<f32, { [1, NP] }> = convert_tile(tx);
        let sb: Tile<f32, { [1, NP] }> = s.broadcast(const_shape![1, NP]);
        let xs: Tile<f32, { [1, NP] }> = xf * sb;
        let o: Tile<bf16, { [1, NP] }> = convert_tile(xs);
        let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
        po.store(o, [pid.0, 0i32]);
    }

    /// NVFP4 dequantization of one row (tile block = row), compressed-tensors' `_dequantize` as the QDQ reference
    /// applies it to weights and activations: `out[k] = bf16(e2m1[k] · (f32(s8[k/16]) / gs))` (f32 division, f32
    /// product, one bf16 rounding). Generics: `NP` (columns, power of two), `NPP = NP/2`, `G = NP/16`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_dequant_nvfp4<const NP: i32, const NPP: i32, const G: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gs: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tq: Tile<f4e2m1fnx2, { [1, NPP] }> = q.partition(const_shape![1, NPP]).load([pid.0, 0i32]);
        let e: Tile<f4e2m1fn, { [1, NP] }> = tq.unpack(const_shape![1, NP]);
        let ef: Tile<f32, { [1, NP] }> = convert_tile(e);
        let ts: Tile<f8e4m3fn, { [1, G] }> = s.partition(const_shape![1, G]).load([pid.0, 0i32]);
        let sf: Tile<f32, { [1, G] }> = convert_tile(ts);
        let gst: Tile<f32, { [1, G] }> = gs.broadcast(const_shape![1, G]);
        let eff: Tile<f32, { [1, G] }> = divf(sf, gst, rounding::NearestEven, ftz::Disabled);
        let effb: Tile<f32, { [1, G, 16] }> = eff.reshape(const_shape![1, G, 1]).broadcast(const_shape![1, G, 16]);
        let y: Tile<f32, { [1, G, 16] }> =
            mulf(ef.reshape(const_shape![1, G, 16]), effb, rounding::NearestEven, ftz::Disabled);
        let o: Tile<bf16, { [1, NP] }> = ftof(y.reshape(const_shape![1, NP]), rounding::NearestEven);
        let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
        po.store(o, [pid.0, 0i32]);
    }

    /// `out[t] = tanh(x[t] / cap) · cap` in fp32. Generics: `NP`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_softcap<const NP: i32>(out: &Tensor<f32, { [-1, -1] }>, x: &Tensor<f32, { [-1, -1] }>, cap: f32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<f32, { [1, NP] }> = x.partition(const_shape![1, NP]).load([pid.0, 0i32]);
        let c: Tile<f32, { [1, NP] }> = cap.broadcast(const_shape![1, NP]);
        let q: Tile<f32, { [1, NP] }> = true_div(tx, c);
        let th: Tile<f32, { [1, NP] }> = tanh(q);
        let o: Tile<f32, { [1, NP] }> = th * c;
        let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
        po.store(o, [pid.0, 0i32]);
    }
}

#[cutile::module]
pub mod head_kernels {
    use cutile::core::*;

    /// Per-head RMSNorm and rotate-half RoPE of one token's `H` heads of `D = 2·D2` dims (tile block = token).
    /// `x` is read as `[T, H, D]` from `x_ptr` with row stride `x_stride` (a column range of a projection output),
    /// `out` written contiguous `[T, H, D]`. `HW = 1`: `n = bf16(x·r·w)` (`q_norm`/`k_norm`); `HW = 0`:
    /// `n = bf16(x·r)` (`v_norm`). `ROPE = 1`: `cos`/`sin` of the fp32 angle `pos·inv_freq` rounded to bf16, then
    /// `lo' = bf16(bf16(lo·c) + bf16(-hi·s))`, `hi' = bf16(bf16(hi·c) + bf16(lo·s))`; `ROPE = 0`: `n` as is. The
    /// two halves are loaded separately (no tile slicing); the sum of squares is over both.
    /// Generics: `H, D, D2, HW, ROPE`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_head_norm_rope<const H: i32, const D: i32, const D2: i32, const HW: i32, const ROPE: i32>(
        out_ptr: *mut bf16,
        x_ptr: *mut bf16,
        x_stride: i32,
        rows: i32,
        w: &Tensor<bf16, { [-1] }>,
        pos: &Tensor<i32, { [-1] }>,
        inv_freq: &Tensor<f32, { [-1] }>,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let tok: Token = new_token_unordered();
        let x_shape: Shape<{ [-1, H, D] }> = Shape::<{ [-1, H, D] }> { dims: &[rows] };
        let x_strides: Array<{ [-1, -1, 1] }> = Array::<{ [-1, -1, 1] }> { dims: &[x_stride, D] };
        let x_tv: Tensor<bf16, { [-1, H, D] }> =
            unsafe { make_tensor_view(pointer_to_tile(x_ptr), x_shape, x_strides, tok) };
        let xp: Partition<bf16, { [1, H, D2] }> = x_tv.partition(const_shape![1, H, D2]);
        let lo: Tile<bf16, { [1, H, D2] }> = xp.load([t, 0i32, 0i32]);
        let hi: Tile<bf16, { [1, H, D2] }> = xp.load([t, 0i32, 1i32]);
        let lo2: Tile<bf16, { [H, D2] }> = lo.reshape(const_shape![H, D2]);
        let hi2: Tile<bf16, { [H, D2] }> = hi.reshape(const_shape![H, D2]);
        let xlo: Tile<f32, { [H, D2] }> = convert_tile(lo2);
        let xhi: Tile<f32, { [H, D2] }> = convert_tile(hi2);
        let sqlo: Tile<f32, { [H, D2] }> = xlo * xlo;
        let sqhi: Tile<f32, { [H, D2] }> = xhi * xhi;
        let ss_lo: Tile<f32, { [H] }> = reduce_sum(sqlo, 1i32);
        let ss_hi: Tile<f32, { [H] }> = reduce_sum(sqhi, 1i32);
        let ss: Tile<f32, { [H] }> = ss_lo + ss_hi;
        let d: f32 = convert_scalar(D);
        let db: Tile<f32, { [H] }> = broadcast_scalar(d, const_shape![H]);
        let mean: Tile<f32, { [H] }> = true_div(ss, db);
        let epsb: Tile<f32, { [H] }> = broadcast_scalar(eps, const_shape![H]);
        let me: Tile<f32, { [H] }> = mean + epsb;
        let inv1: Tile<f32, { [H] }> = rsqrt(me, ftz::Disabled);
        let inv2: Tile<f32, { [H, 1] }> = inv1.reshape(const_shape![H, 1]);
        let inv: Tile<f32, { [H, D2] }> = inv2.broadcast(const_shape![H, D2]);
        let rlo: Tile<f32, { [H, D2] }> = xlo * inv;
        let rhi: Tile<f32, { [H, D2] }> = xhi * inv;
        let wp: Partition<bf16, { [D2] }> = w.partition(const_shape![D2]);
        let o_shape: Shape<{ [-1, H, D] }> = Shape::<{ [-1, H, D] }> { dims: &[rows] };
        let o_strides: Array<{ [-1, -1, 1] }> = Array::<{ [-1, -1, 1] }> { dims: &[H * D, D] };
        let o_tv: Tensor<bf16, { [-1, H, D] }> =
            unsafe { make_tensor_view(pointer_to_tile(out_ptr), o_shape, o_strides, tok) };
        let mut op: PartitionMut<bf16, { [1, H, D2] }> = unsafe { o_tv.partition_full_mut(const_shape![1, H, D2]) };
        // Weighted (q_norm / k_norm) or not (v_norm), then RoPE or not: four straight-line variants.
        if HW == 1i32 {
            let wlo1: Tile<bf16, { [D2] }> = wp.load([0i32]);
            let whi1: Tile<bf16, { [D2] }> = wp.load([1i32]);
            let wlo2: Tile<f32, { [D2] }> = convert_tile(wlo1);
            let whi2: Tile<f32, { [D2] }> = convert_tile(whi1);
            let wlo3: Tile<f32, { [1, D2] }> = wlo2.reshape(const_shape![1, D2]);
            let whi3: Tile<f32, { [1, D2] }> = whi2.reshape(const_shape![1, D2]);
            let wlo: Tile<f32, { [H, D2] }> = wlo3.broadcast(const_shape![H, D2]);
            let whi: Tile<f32, { [H, D2] }> = whi3.broadcast(const_shape![H, D2]);
            let nlo: Tile<f32, { [H, D2] }> = rlo * wlo;
            let nhi: Tile<f32, { [H, D2] }> = rhi * whi;
            let blo: Tile<bf16, { [H, D2] }> = convert_tile(nlo);
            let bhi: Tile<bf16, { [H, D2] }> = convert_tile(nhi);
            if ROPE == 1i32 {
                let tp: Tile<i32, { [1] }> = pos.partition(const_shape![1]).load([t]);
                let p: i32 = tile_to_scalar(tp.reshape(const_shape![]));
                let pf: f32 = convert_scalar(p);
                let invf: Tile<f32, { [D2] }> = inv_freq.partition(const_shape![D2]).load([0i32]);
                let pfb: Tile<f32, { [D2] }> = pf.broadcast(const_shape![D2]);
                let ang: Tile<f32, { [D2] }> = invf * pfb;
                let ca: Tile<f32, { [D2] }> = cos(ang);
                let sa: Tile<f32, { [D2] }> = sin(ang);
                let cb: Tile<bf16, { [D2] }> = convert_tile(ca);
                let sb: Tile<bf16, { [D2] }> = convert_tile(sa);
                let cf: Tile<f32, { [D2] }> = convert_tile(cb);
                let sf: Tile<f32, { [D2] }> = convert_tile(sb);
                let c2: Tile<f32, { [1, D2] }> = cf.reshape(const_shape![1, D2]);
                let s2: Tile<f32, { [1, D2] }> = sf.reshape(const_shape![1, D2]);
                let c: Tile<f32, { [H, D2] }> = c2.broadcast(const_shape![H, D2]);
                let sn: Tile<f32, { [H, D2] }> = s2.broadcast(const_shape![H, D2]);
                let flo: Tile<f32, { [H, D2] }> = convert_tile(blo);
                let fhi: Tile<f32, { [H, D2] }> = convert_tile(bhi);
                let nfhi: Tile<f32, { [H, D2] }> = negf(fhi);
                let p1: Tile<f32, { [H, D2] }> = flo * c;
                let p2: Tile<f32, { [H, D2] }> = nfhi * sn;
                let p3: Tile<f32, { [H, D2] }> = fhi * c;
                let p4: Tile<f32, { [H, D2] }> = flo * sn;
                let a_lo: Tile<bf16, { [H, D2] }> = convert_tile(p1);
                let b_lo: Tile<bf16, { [H, D2] }> = convert_tile(p2);
                let a_hi: Tile<bf16, { [H, D2] }> = convert_tile(p3);
                let b_hi: Tile<bf16, { [H, D2] }> = convert_tile(p4);
                let a_lof: Tile<f32, { [H, D2] }> = convert_tile(a_lo);
                let b_lof: Tile<f32, { [H, D2] }> = convert_tile(b_lo);
                let a_hif: Tile<f32, { [H, D2] }> = convert_tile(a_hi);
                let b_hif: Tile<f32, { [H, D2] }> = convert_tile(b_hi);
                let slo: Tile<f32, { [H, D2] }> = a_lof + b_lof;
                let shi: Tile<f32, { [H, D2] }> = a_hif + b_hif;
                let olo: Tile<bf16, { [H, D2] }> = convert_tile(slo);
                let ohi: Tile<bf16, { [H, D2] }> = convert_tile(shi);
                let olo3: Tile<bf16, { [1, H, D2] }> = olo.reshape(const_shape![1, H, D2]);
                let ohi3: Tile<bf16, { [1, H, D2] }> = ohi.reshape(const_shape![1, H, D2]);
                unsafe {
                    store_view_tko_mut(&mut op, olo3, [t, 0i32, 0i32], ordering::Weak, scope::TileBlock, None,
                                       tma::Disabled)
                };
                unsafe {
                    store_view_tko_mut(&mut op, ohi3, [t, 0i32, 1i32], ordering::Weak, scope::TileBlock, None,
                                       tma::Disabled)
                };
            } else {
                let blo3: Tile<bf16, { [1, H, D2] }> = blo.reshape(const_shape![1, H, D2]);
                let bhi3: Tile<bf16, { [1, H, D2] }> = bhi.reshape(const_shape![1, H, D2]);
                unsafe {
                    store_view_tko_mut(&mut op, blo3, [t, 0i32, 0i32], ordering::Weak, scope::TileBlock, None,
                                       tma::Disabled)
                };
                unsafe {
                    store_view_tko_mut(&mut op, bhi3, [t, 0i32, 1i32], ordering::Weak, scope::TileBlock, None,
                                       tma::Disabled)
                };
            }
        } else {
            let blo: Tile<bf16, { [H, D2] }> = convert_tile(rlo);
            let bhi: Tile<bf16, { [H, D2] }> = convert_tile(rhi);
            let blo3: Tile<bf16, { [1, H, D2] }> = blo.reshape(const_shape![1, H, D2]);
            let bhi3: Tile<bf16, { [1, H, D2] }> = bhi.reshape(const_shape![1, H, D2]);
            unsafe {
                store_view_tko_mut(&mut op, blo3, [t, 0i32, 0i32], ordering::Weak, scope::TileBlock, None,
                                   tma::Disabled)
            };
            unsafe {
                store_view_tko_mut(&mut op, bhi3, [t, 0i32, 1i32], ordering::Weak, scope::TileBlock, None,
                                   tma::Disabled)
            };
        }
    }
}

/// Fields per [`G4AttnPlan`] work item.
pub const G4_WORK_FIELDS: usize = 10;
/// "No limit" for the mask offsets of unmasked ranges (any key index difference is far smaller).
pub const NO_MASK: i32 = 1 << 28;

#[cutile::module]
pub mod attn_kernels {
    use cutile::core::*;

    fn scalar_at(part: &Partition<i32, { [1] }>, i: i32) -> i32 {
        let t: Tile<i32, { [1] }> = load_view_tko(part, [i], ordering::Weak, scope::TileBlock, None, tma::Disabled);
        tile_to_scalar(t.reshape(const_shape![]))
    }

    /// Masked segment attention for Gemma 4 (no gate), with the reference's SDPA numerics (G0, docs/G0.md): online
    /// softmax over key blocks of `sb` keys aligned to key index 0 (the reference's kv index; see
    /// [`super::G4AttnPlan`] for items whose index 0 is not position 0), P rounded to bf16
    /// before the P·V MMA (`PS = 1`; `PS = 2, 3` split P into more bf16 parts, approximating an fp32 P), the row sum
    /// of the fp32 P, the output divided by it at the end. Grid `(num_items, HK, D / DV)`. A work item is
    /// `q0, q_len, qp0, a_row0, a_lo, a_hi, b_row0, b_lo, b_hi, sb` (see [`super::G4AttnPlan`]): query rows
    /// `[q0, q0 + q_len)` (positions from `qp0`) attend to key positions `[a_lo, a_hi)` of range A (packed row
    /// `a_row0 + position`) and `[b_lo, b_hi)` of range B (row `b_row0 + position`), with key position `k` visible
    /// to the query at position `p` iff `k <= p` (when `causal`) and `k > p - window`. A super-block of `sb` keys
    /// (a multiple of `BN`) takes two passes over its `BN`-key sub-blocks: the block's row maximum, then P and P·V.
    /// q `[T, HQ, D]`, k and v `[T, HK, D]`, out `[T, HQ, D]`, all contiguous. Output rounded to bf16.
    /// Generics: `BM, BN, D, G (= HQ/HK), ME (= BM·G), HQ, HK, LAT, PS, DV`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_attn<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const G: i32,
        const ME: i32,
        const HQ: i32,
        const HK: i32,
        const LAT: i32,
        const PS: i32,
        const DV: i32,
    >(
        out_ptr: *mut bf16,
        q_ptr: *mut bf16,
        k_ptr: *mut bf16,
        v_ptr: *mut bf16,
        work_ptr: *mut i32,
        num_items: i32,
        qk_scale: f32,
        causal: i32,
        window: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let item: i32 = pid.0;
        let kvh: i32 = pid.1;
        let dz: i32 = pid.2;
        let tok: Token = new_token_unordered();

        let work_shape: Shape<{ [-1] }> = Shape::<{ [-1] }> { dims: &[num_items * 10i32] };
        let work_strides: Array<{ [1] }> = Array::<{ [1] }> { dims: &[] };
        let work_tv: Tensor<i32, { [-1] }> =
            unsafe { make_tensor_view(pointer_to_tile(work_ptr), work_shape, work_strides, tok) };
        let work_part: Partition<i32, { [1] }> = work_tv.partition(const_shape![1]);
        let w0: i32 = item * 10i32;
        let q0: i32 = scalar_at(&work_part, w0);
        let q_len: i32 = scalar_at(&work_part, w0 + 1i32);
        let qp0: i32 = scalar_at(&work_part, w0 + 2i32);
        let a_row0: i32 = scalar_at(&work_part, w0 + 3i32);
        let a_lo: i32 = scalar_at(&work_part, w0 + 4i32);
        let a_hi: i32 = scalar_at(&work_part, w0 + 5i32);
        let b_row0: i32 = scalar_at(&work_part, w0 + 6i32);
        let b_lo: i32 = scalar_at(&work_part, w0 + 7i32);
        let b_hi: i32 = scalar_at(&work_part, w0 + 8i32);
        let sb: i32 = scalar_at(&work_part, w0 + 9i32);

        if q_len > 0i32 {
            let scale_log2: f32 = qk_scale * 1.4426950408889634f32;
            let scale_t: Tile<f32, { [ME, BN] }> = scale_log2.broadcast(const_shape![ME, BN]);
            let neg_big: Tile<f32, { [ME, BN] }> = constant(-1.0e30f32, const_shape![ME, BN]);
            let zero_mn: Tile<f32, { [ME, BN] }> = constant(0.0f32, const_shape![ME, BN]);
            let zero_md: Tile<f32, { [ME, DV] }> = constant(0.0f32, const_shape![ME, DV]);
            let one_i: Tile<i32, { [ME, BN] }> = constant(1i32, const_shape![ME, BN]);
            let zero_i: Tile<i32, { [ME, BN] }> = constant(0i32, const_shape![ME, BN]);
            let zero_kf: Tile<f32, { [BN, D] }> = constant(0.0f32, const_shape![BN, D]);
            let zero_kd: Tile<bf16, { [BN, D] }> = convert_tile(zero_kf);
            let zero_vf: Tile<f32, { [BN, DV] }> = constant(0.0f32, const_shape![BN, DV]);
            let zero_vd: Tile<bf16, { [BN, DV] }> = convert_tile(zero_vf);
            let offs_n: Tile<i32, { [BN] }> = iota(const_shape![BN]);
            let offs_kd: Tile<i32, { [BN, D] }> = offs_n.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, D]);
            let offs_vd: Tile<i32, { [BN, DV] }> = offs_n.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, DV]);
            let offs_n: Tile<i32, { [ME, BN] }> = offs_n.reshape(const_shape![1, BN]).broadcast(const_shape![ME, BN]);
            // Query position of every MMA row: row = tok * G + g.
            let offs_m: Tile<i32, { [BM] }> = iota(const_shape![BM]);
            let offs_m: Tile<i32, { [ME, BN] }> = offs_m
                .reshape(const_shape![BM, 1, 1])
                .broadcast(const_shape![BM, G, BN])
                .reshape(const_shape![ME, BN]);
            let qpos: Tile<i32, { [ME, BN] }> = qp0.broadcast(const_shape![ME, BN]) + offs_m;
            let cadd: i32 = if causal != 0i32 { 0i32 } else { 1i32 << 29i32 };
            let qlim: Tile<i32, { [ME, BN] }> = qpos + cadd.broadcast(const_shape![ME, BN]);
            let wlo: Tile<i32, { [ME, BN] }> = qpos - window.broadcast(const_shape![ME, BN]);
            let a_lo_t: Tile<i32, { [ME, BN] }> = a_lo.broadcast(const_shape![ME, BN]);
            let a_hi_t: Tile<i32, { [ME, BN] }> = a_hi.broadcast(const_shape![ME, BN]);
            let b_lo_t: Tile<i32, { [ME, BN] }> = b_lo.broadcast(const_shape![ME, BN]);
            let b_hi_t: Tile<i32, { [ME, BN] }> = b_hi.broadcast(const_shape![ME, BN]);

            let q_shape: Shape<{ [-1, HQ, D] }> = Shape::<{ [-1, HQ, D] }> { dims: &[q_len] };
            let q_strides: Array<{ [-1, -1, 1] }> = Array::<{ [-1, -1, 1] }> { dims: &[HQ * D, D] };
            let q_base: PointerTile<*mut bf16, { [] }> = pointer_to_tile(q_ptr).offset(q0 * HQ * D);
            let q_tv: Tensor<bf16, { [-1, HQ, D] }> = unsafe { make_tensor_view(q_base, q_shape, q_strides, tok) };
            let q_part: Partition<bf16, { [BM, G, D] }> = q_tv.partition(const_shape![BM, G, D]);
            let tq: Tile<bf16, { [BM, G, D] }> =
                load_view_tko(&q_part, [0i32, kvh, 0i32], ordering::Weak, scope::TileBlock, Some(LAT), tma::Enabled);
            let tq: Tile<bf16, { [ME, D] }> = tq.reshape(const_shape![ME, D]);

            let mut m_i: Tile<f32, { [ME, 1] }> = constant(-1.0e30f32, const_shape![ME, 1]);
            let mut l_i: Tile<f32, { [ME, 1] }> = constant(0.0f32, const_shape![ME, 1]);
            let mut acc: Tile<f32, { [ME, DV] }> = constant(0.0f32, const_shape![ME, DV]);
            let transpose: Array<{ [1, 0] }> = Array::<{ [1, 0] }> { dims: &[1i32, 0i32] };
            let kv_strides: Array<{ [-1, 1] }> = Array::<{ [-1, 1] }> { dims: &[HK * D] };
            let dv_off: i32 = dz * DV;

            // Key views anchored at position 0 of each range (row = row0 + position); rows past `hi` read as 0.
            let has_a: bool = a_hi > a_lo;
            let has_b: bool = b_hi > b_lo;
            let lo: i32 = if has_a { a_lo } else { b_lo };
            let hi: i32 = if has_b { b_hi } else { a_hi };
            // Positions below `split` come from range A, the rest from range B.
            let split: i32 = if has_b { b_lo } else { hi + BN };
            let a_rows: i32 = max(a_hi, 1i32);
            let b_rows: i32 = max(b_hi, 1i32);
            let a_kshape: Shape<{ [-1, D] }> = Shape::<{ [-1, D] }> { dims: &[a_rows] };
            let b_kshape: Shape<{ [-1, D] }> = Shape::<{ [-1, D] }> { dims: &[b_rows] };
            let a_vshape: Shape<{ [-1, DV] }> = Shape::<{ [-1, DV] }> { dims: &[a_rows] };
            let b_vshape: Shape<{ [-1, DV] }> = Shape::<{ [-1, DV] }> { dims: &[b_rows] };
            let ka_base: PointerTile<*mut bf16, { [] }> = pointer_to_tile(k_ptr).offset((a_row0 * HK + kvh) * D);
            let kb_base: PointerTile<*mut bf16, { [] }> = pointer_to_tile(k_ptr).offset((b_row0 * HK + kvh) * D);
            let va_base: PointerTile<*mut bf16, { [] }> =
                pointer_to_tile(v_ptr).offset((a_row0 * HK + kvh) * D + dv_off);
            let vb_base: PointerTile<*mut bf16, { [] }> =
                pointer_to_tile(v_ptr).offset((b_row0 * HK + kvh) * D + dv_off);
            let ka_tv: Tensor<bf16, { [-1, D] }> = unsafe { make_tensor_view(ka_base, a_kshape, kv_strides, tok) };
            let kb_tv: Tensor<bf16, { [-1, D] }> = unsafe { make_tensor_view(kb_base, b_kshape, kv_strides, tok) };
            let va_tv: Tensor<bf16, { [-1, DV] }> = unsafe { make_tensor_view(va_base, a_vshape, kv_strides, tok) };
            let vb_tv: Tensor<bf16, { [-1, DV] }> = unsafe { make_tensor_view(vb_base, b_vshape, kv_strides, tok) };
            let ka_part: Partition<bf16, { [BN, D] }> = ka_tv.partition(const_shape![BN, D]);
            let kb_part: Partition<bf16, { [BN, D] }> = kb_tv.partition(const_shape![BN, D]);
            let va_part: Partition<bf16, { [BN, DV] }> = va_tv.partition(const_shape![BN, DV]);
            let vb_part: Partition<bf16, { [BN, DV] }> = vb_tv.partition(const_shape![BN, DV]);
            let nsub: i32 = sb / BN;
            let s0: i32 = (lo / sb) * sb;
            let n_super: i32 = ceil_div(hi - s0, sb);
            for si in 0i32..n_super {
                let base: i32 = s0 + si * sb;
                // Pass 1: the super-block's row maximum.
                let mut m_blk: Tile<f32, { [ME, 1] }> = constant(-1.0e30f32, const_shape![ME, 1]);
                for i in 0i32..nsub {
                    let u: i32 = base + i * BN;
                    if u < hi {
                        let j: i32 = u / BN;
                        let mut tk: Tile<bf16, { [BN, D] }> = zero_kd;
                        if u < split {
                            tk = load_view_tko(&ka_part, [j, 0i32], ordering::Weak, scope::TileBlock, Some(LAT),
                                               tma::Enabled);
                        }
                        if u + BN > split {
                            let tb: Tile<bf16, { [BN, D] }> = load_view_tko(&kb_part, [j, 0i32], ordering::Weak,
                                                                            scope::TileBlock, Some(LAT), tma::Enabled);
                            let from_a: Tile<bool, { [BN, D] }> =
                                lt_tile(offs_kd + u.broadcast(const_shape![BN, D]), split.broadcast(const_shape![BN, D]));
                            tk = select(from_a, tk, tb);
                        }
                        let tkt: Tile<bf16, { [D, BN] }> = permute(tk, transpose);
                        let qk: Tile<f32, { [ME, BN] }> = mma(tq, tkt, zero_mn);
                        let kp: Tile<i32, { [ME, BN] }> = u.broadcast(const_shape![ME, BN]) + offs_n;
                        let ina: Tile<i32, { [ME, BN] }> =
                            select(ge_tile(kp, a_lo_t), select(lt_tile(kp, a_hi_t), one_i, zero_i), zero_i);
                        let inb: Tile<i32, { [ME, BN] }> =
                            select(ge_tile(kp, b_lo_t), select(lt_tile(kp, b_hi_t), one_i, zero_i), zero_i);
                        let v1: Tile<i32, { [ME, BN] }> = select(le_tile(kp, qlim), ina + inb, zero_i);
                        let v2: Tile<i32, { [ME, BN] }> = select(gt_tile(kp, wlo), v1, zero_i);
                        let valid: Tile<bool, { [ME, BN] }> = eq_tile(v2, one_i);
                        let qk: Tile<f32, { [ME, BN] }> = select(valid, qk, neg_big);
                        let qk_max: Tile<f32, { [ME] }> = reduce_max(qk, 1i32);
                        m_blk = max_tile(m_blk, qk_max.reshape(const_shape![ME, 1]));
                    }
                }
                let m_new: Tile<f32, { [ME, 1] }> = max_tile(m_i, m_blk * scale_log2.broadcast(const_shape![ME, 1]));
                let alpha: Tile<f32, { [ME, 1] }> = exp2(m_i - m_new, ftz::Disabled);
                // Pass 2: P (fp32, its row sum) and P·V over the super-block (P rounded to bf16 for the MMA).
                let mut l_blk: Tile<f32, { [ME, 1] }> = constant(0.0f32, const_shape![ME, 1]);
                let mut pv: Tile<f32, { [ME, DV] }> = zero_md;
                for i in 0i32..nsub {
                    let u: i32 = base + i * BN;
                    if u < hi {
                        let j: i32 = u / BN;
                        let mut tk: Tile<bf16, { [BN, D] }> = zero_kd;
                        let mut tv: Tile<bf16, { [BN, DV] }> = zero_vd;
                        if u < split {
                            tk = load_view_tko(&ka_part, [j, 0i32], ordering::Weak, scope::TileBlock, Some(LAT),
                                               tma::Enabled);
                            tv = load_view_tko(&va_part, [j, 0i32], ordering::Weak, scope::TileBlock, Some(LAT),
                                               tma::Enabled);
                        }
                        if u + BN > split {
                            let tb: Tile<bf16, { [BN, D] }> = load_view_tko(&kb_part, [j, 0i32], ordering::Weak,
                                                                            scope::TileBlock, Some(LAT), tma::Enabled);
                            let vb: Tile<bf16, { [BN, DV] }> = load_view_tko(&vb_part, [j, 0i32], ordering::Weak,
                                                                             scope::TileBlock, Some(LAT), tma::Enabled);
                            let from_a: Tile<bool, { [BN, D] }> =
                                lt_tile(offs_kd + u.broadcast(const_shape![BN, D]), split.broadcast(const_shape![BN, D]));
                            let from_av: Tile<bool, { [BN, DV] }> =
                                lt_tile(offs_vd + u.broadcast(const_shape![BN, DV]), split.broadcast(const_shape![BN, DV]));
                            tk = select(from_a, tk, tb);
                            tv = select(from_av, tv, vb);
                        }
                        let tkt: Tile<bf16, { [D, BN] }> = permute(tk, transpose);
                        let qk: Tile<f32, { [ME, BN] }> = mma(tq, tkt, zero_mn);
                        let kp: Tile<i32, { [ME, BN] }> = u.broadcast(const_shape![ME, BN]) + offs_n;
                        let ina: Tile<i32, { [ME, BN] }> =
                            select(ge_tile(kp, a_lo_t), select(lt_tile(kp, a_hi_t), one_i, zero_i), zero_i);
                        let inb: Tile<i32, { [ME, BN] }> =
                            select(ge_tile(kp, b_lo_t), select(lt_tile(kp, b_hi_t), one_i, zero_i), zero_i);
                        let v1: Tile<i32, { [ME, BN] }> = select(le_tile(kp, qlim), ina + inb, zero_i);
                        let v2: Tile<i32, { [ME, BN] }> = select(gt_tile(kp, wlo), v1, zero_i);
                        let valid: Tile<bool, { [ME, BN] }> = eq_tile(v2, one_i);
                        let p: Tile<f32, { [ME, BN] }> =
                            exp2(qk * scale_t - m_new.broadcast(const_shape![ME, BN]), ftz::Disabled);
                        // Masked keys contribute exactly zero (also when a whole block is masked for a row).
                        let p: Tile<f32, { [ME, BN] }> = select(valid, p, zero_mn);
                        let l_ij: Tile<f32, { [ME] }> = reduce_sum(p, 1i32);
                        l_blk = l_blk + l_ij.reshape(const_shape![ME, 1]);
                        let p_hi: Tile<bf16, { [ME, BN] }> = convert_tile(p);
                        if PS > 1i32 {
                            let p_hi_f: Tile<f32, { [ME, BN] }> = convert_tile(p_hi);
                            let p_r1: Tile<f32, { [ME, BN] }> = p - p_hi_f;
                            let p_mid: Tile<bf16, { [ME, BN] }> = convert_tile(p_r1);
                            if PS > 2i32 {
                                let p_mid_f: Tile<f32, { [ME, BN] }> = convert_tile(p_mid);
                                let p_lo: Tile<bf16, { [ME, BN] }> = convert_tile(p_r1 - p_mid_f);
                                pv = mma(p_lo, tv, pv);
                            }
                            pv = mma(p_mid, tv, pv);
                        }
                        pv = mma(p_hi, tv, pv);
                    }
                }
                l_i = l_i * alpha + l_blk;
                let alpha_md: Tile<f32, { [ME, DV] }> = alpha.broadcast(const_shape![ME, DV]);
                acc = fma(acc, alpha_md, pv, rounding::NearestEven, ftz::Disabled);
                m_i = m_new;
            }

            let o: Tile<f32, { [ME, DV] }> = true_div(acc, l_i.broadcast(const_shape![ME, DV]));
            let o: Tile<bf16, { [ME, DV] }> = convert_tile(o);
            let o_shape: Shape<{ [-1, HQ, DV] }> = Shape::<{ [-1, HQ, DV] }> { dims: &[q_len] };
            let o_base: PointerTile<*mut bf16, { [] }> = pointer_to_tile(out_ptr).offset(q0 * HQ * D + dv_off);
            let o_tv: Tensor<bf16, { [-1, HQ, DV] }> = unsafe { make_tensor_view(o_base, o_shape, q_strides, tok) };
            let mut o_part: PartitionMut<bf16, { [BM, G, DV] }> =
                unsafe { o_tv.partition_full_mut(const_shape![BM, G, DV]) };
            let y: Tile<bf16, { [BM, G, DV] }> = o.reshape(const_shape![BM, G, DV]);
            unsafe {
                store_view_tko_mut(&mut o_part, y, [0i32, kvh, 0i32], ordering::Weak, scope::TileBlock, None,
                                   tma::Enabled)
            };
        }
    }

    /// Single-pass form of [`g4_attn`] (G2): the same work items, masks and numerics (online softmax over key blocks
    /// aligned to key index 0, P rounded to bf16 before P·V, the fp32 row sum of P), but each key block of `BN` keys
    /// is one tile: its scores are computed once (`[ME, BN]`), its maximum taken, then P and P·V, instead of two
    /// passes over 32-key sub-blocks. Every item of a launch must have `sb == BN` (the host splits the work list by
    /// block size, [`super::G4AttnPlan::split_by_block`]). Grid `(num_items, HK, D / DV)`.
    /// Generics: `BM, BN, D, G (= HQ/HK), ME (= BM·G), HQ, HK, LAT, DV`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_attn1<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const G: i32,
        const ME: i32,
        const HQ: i32,
        const HK: i32,
        const LAT: i32,
        const DV: i32,
    >(
        out_ptr: *mut bf16,
        q_ptr: *mut bf16,
        k_ptr: *mut bf16,
        v_ptr: *mut bf16,
        work_ptr: *mut i32,
        num_items: i32,
        qk_scale: f32,
        causal: i32,
        window: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let item: i32 = pid.0;
        let kvh: i32 = pid.1;
        let dz: i32 = pid.2;
        let tok: Token = new_token_unordered();

        let work_shape: Shape<{ [-1] }> = Shape::<{ [-1] }> { dims: &[num_items * 10i32] };
        let work_strides: Array<{ [1] }> = Array::<{ [1] }> { dims: &[] };
        let work_tv: Tensor<i32, { [-1] }> =
            unsafe { make_tensor_view(pointer_to_tile(work_ptr), work_shape, work_strides, tok) };
        let work_part: Partition<i32, { [1] }> = work_tv.partition(const_shape![1]);
        let w0: i32 = item * 10i32;
        let q0: i32 = scalar_at(&work_part, w0);
        let q_len: i32 = scalar_at(&work_part, w0 + 1i32);
        let qp0: i32 = scalar_at(&work_part, w0 + 2i32);
        let a_row0: i32 = scalar_at(&work_part, w0 + 3i32);
        let a_lo: i32 = scalar_at(&work_part, w0 + 4i32);
        let a_hi: i32 = scalar_at(&work_part, w0 + 5i32);
        let b_row0: i32 = scalar_at(&work_part, w0 + 6i32);
        let b_lo: i32 = scalar_at(&work_part, w0 + 7i32);
        let b_hi: i32 = scalar_at(&work_part, w0 + 8i32);

        if q_len > 0i32 {
            let scale_log2: f32 = qk_scale * 1.4426950408889634f32;
            let scale_t: Tile<f32, { [ME, BN] }> = scale_log2.broadcast(const_shape![ME, BN]);
            let neg_big: Tile<f32, { [ME, BN] }> = constant(-1.0e30f32, const_shape![ME, BN]);
            let zero_mn: Tile<f32, { [ME, BN] }> = constant(0.0f32, const_shape![ME, BN]);
            let zero_md: Tile<f32, { [ME, DV] }> = constant(0.0f32, const_shape![ME, DV]);
            let one_i: Tile<i32, { [ME, BN] }> = constant(1i32, const_shape![ME, BN]);
            let zero_i: Tile<i32, { [ME, BN] }> = constant(0i32, const_shape![ME, BN]);
            let zero_kf: Tile<f32, { [BN, D] }> = constant(0.0f32, const_shape![BN, D]);
            let zero_kd: Tile<bf16, { [BN, D] }> = convert_tile(zero_kf);
            let zero_vf: Tile<f32, { [BN, DV] }> = constant(0.0f32, const_shape![BN, DV]);
            let zero_vd: Tile<bf16, { [BN, DV] }> = convert_tile(zero_vf);
            let offs_n: Tile<i32, { [BN] }> = iota(const_shape![BN]);
            let offs_kd: Tile<i32, { [BN, D] }> = offs_n.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, D]);
            let offs_vd: Tile<i32, { [BN, DV] }> = offs_n.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, DV]);
            let offs_n: Tile<i32, { [ME, BN] }> = offs_n.reshape(const_shape![1, BN]).broadcast(const_shape![ME, BN]);
            let offs_m: Tile<i32, { [BM] }> = iota(const_shape![BM]);
            let offs_m: Tile<i32, { [ME, BN] }> = offs_m
                .reshape(const_shape![BM, 1, 1])
                .broadcast(const_shape![BM, G, BN])
                .reshape(const_shape![ME, BN]);
            let qpos: Tile<i32, { [ME, BN] }> = qp0.broadcast(const_shape![ME, BN]) + offs_m;
            let cadd: i32 = if causal != 0i32 { 0i32 } else { 1i32 << 29i32 };
            let qlim: Tile<i32, { [ME, BN] }> = qpos + cadd.broadcast(const_shape![ME, BN]);
            let wlo: Tile<i32, { [ME, BN] }> = qpos - window.broadcast(const_shape![ME, BN]);
            let a_lo_t: Tile<i32, { [ME, BN] }> = a_lo.broadcast(const_shape![ME, BN]);
            let a_hi_t: Tile<i32, { [ME, BN] }> = a_hi.broadcast(const_shape![ME, BN]);
            let b_lo_t: Tile<i32, { [ME, BN] }> = b_lo.broadcast(const_shape![ME, BN]);
            let b_hi_t: Tile<i32, { [ME, BN] }> = b_hi.broadcast(const_shape![ME, BN]);

            let q_shape: Shape<{ [-1, HQ, D] }> = Shape::<{ [-1, HQ, D] }> { dims: &[q_len] };
            let q_strides: Array<{ [-1, -1, 1] }> = Array::<{ [-1, -1, 1] }> { dims: &[HQ * D, D] };
            let q_base: PointerTile<*mut bf16, { [] }> = pointer_to_tile(q_ptr).offset(q0 * HQ * D);
            let q_tv: Tensor<bf16, { [-1, HQ, D] }> = unsafe { make_tensor_view(q_base, q_shape, q_strides, tok) };
            let q_part: Partition<bf16, { [BM, G, D] }> = q_tv.partition(const_shape![BM, G, D]);
            let tq: Tile<bf16, { [BM, G, D] }> =
                load_view_tko(&q_part, [0i32, kvh, 0i32], ordering::Weak, scope::TileBlock, Some(LAT), tma::Enabled);
            let tq: Tile<bf16, { [ME, D] }> = tq.reshape(const_shape![ME, D]);

            let mut m_i: Tile<f32, { [ME, 1] }> = constant(-1.0e30f32, const_shape![ME, 1]);
            let mut l_i: Tile<f32, { [ME, 1] }> = constant(0.0f32, const_shape![ME, 1]);
            let mut acc: Tile<f32, { [ME, DV] }> = constant(0.0f32, const_shape![ME, DV]);
            let transpose: Array<{ [1, 0] }> = Array::<{ [1, 0] }> { dims: &[1i32, 0i32] };
            let kv_strides: Array<{ [-1, 1] }> = Array::<{ [-1, 1] }> { dims: &[HK * D] };
            let dv_off: i32 = dz * DV;

            let has_a: bool = a_hi > a_lo;
            let has_b: bool = b_hi > b_lo;
            let lo: i32 = if has_a { a_lo } else { b_lo };
            let hi: i32 = if has_b { b_hi } else { a_hi };
            let split: i32 = if has_b { b_lo } else { hi + BN };
            let a_rows: i32 = max(a_hi, 1i32);
            let b_rows: i32 = max(b_hi, 1i32);
            let a_kshape: Shape<{ [-1, D] }> = Shape::<{ [-1, D] }> { dims: &[a_rows] };
            let b_kshape: Shape<{ [-1, D] }> = Shape::<{ [-1, D] }> { dims: &[b_rows] };
            let a_vshape: Shape<{ [-1, DV] }> = Shape::<{ [-1, DV] }> { dims: &[a_rows] };
            let b_vshape: Shape<{ [-1, DV] }> = Shape::<{ [-1, DV] }> { dims: &[b_rows] };
            let ka_base: PointerTile<*mut bf16, { [] }> = pointer_to_tile(k_ptr).offset((a_row0 * HK + kvh) * D);
            let kb_base: PointerTile<*mut bf16, { [] }> = pointer_to_tile(k_ptr).offset((b_row0 * HK + kvh) * D);
            let va_base: PointerTile<*mut bf16, { [] }> =
                pointer_to_tile(v_ptr).offset((a_row0 * HK + kvh) * D + dv_off);
            let vb_base: PointerTile<*mut bf16, { [] }> =
                pointer_to_tile(v_ptr).offset((b_row0 * HK + kvh) * D + dv_off);
            let ka_tv: Tensor<bf16, { [-1, D] }> = unsafe { make_tensor_view(ka_base, a_kshape, kv_strides, tok) };
            let kb_tv: Tensor<bf16, { [-1, D] }> = unsafe { make_tensor_view(kb_base, b_kshape, kv_strides, tok) };
            let va_tv: Tensor<bf16, { [-1, DV] }> = unsafe { make_tensor_view(va_base, a_vshape, kv_strides, tok) };
            let vb_tv: Tensor<bf16, { [-1, DV] }> = unsafe { make_tensor_view(vb_base, b_vshape, kv_strides, tok) };
            let ka_part: Partition<bf16, { [BN, D] }> = ka_tv.partition(const_shape![BN, D]);
            let kb_part: Partition<bf16, { [BN, D] }> = kb_tv.partition(const_shape![BN, D]);
            let va_part: Partition<bf16, { [BN, DV] }> = va_tv.partition(const_shape![BN, DV]);
            let vb_part: Partition<bf16, { [BN, DV] }> = vb_tv.partition(const_shape![BN, DV]);
            let s0: i32 = (lo / BN) * BN;
            let nblk: i32 = ceil_div(hi - s0, BN);
            for bi in 0i32..nblk {
                let u: i32 = s0 + bi * BN;
                let j: i32 = u / BN;
                let mut tk: Tile<bf16, { [BN, D] }> = zero_kd;
                let mut tv: Tile<bf16, { [BN, DV] }> = zero_vd;
                if u < split {
                    tk = load_view_tko(&ka_part, [j, 0i32], ordering::Weak, scope::TileBlock, Some(LAT), tma::Enabled);
                    tv = load_view_tko(&va_part, [j, 0i32], ordering::Weak, scope::TileBlock, Some(LAT), tma::Enabled);
                }
                if u + BN > split {
                    let tb: Tile<bf16, { [BN, D] }> =
                        load_view_tko(&kb_part, [j, 0i32], ordering::Weak, scope::TileBlock, Some(LAT), tma::Enabled);
                    let vb: Tile<bf16, { [BN, DV] }> =
                        load_view_tko(&vb_part, [j, 0i32], ordering::Weak, scope::TileBlock, Some(LAT), tma::Enabled);
                    let from_a: Tile<bool, { [BN, D] }> =
                        lt_tile(offs_kd + u.broadcast(const_shape![BN, D]), split.broadcast(const_shape![BN, D]));
                    let from_av: Tile<bool, { [BN, DV] }> =
                        lt_tile(offs_vd + u.broadcast(const_shape![BN, DV]), split.broadcast(const_shape![BN, DV]));
                    tk = select(from_a, tk, tb);
                    tv = select(from_av, tv, vb);
                }
                let tkt: Tile<bf16, { [D, BN] }> = permute(tk, transpose);
                let qk: Tile<f32, { [ME, BN] }> = mma(tq, tkt, zero_mn);
                let kp: Tile<i32, { [ME, BN] }> = u.broadcast(const_shape![ME, BN]) + offs_n;
                let ina: Tile<i32, { [ME, BN] }> =
                    select(ge_tile(kp, a_lo_t), select(lt_tile(kp, a_hi_t), one_i, zero_i), zero_i);
                let inb: Tile<i32, { [ME, BN] }> =
                    select(ge_tile(kp, b_lo_t), select(lt_tile(kp, b_hi_t), one_i, zero_i), zero_i);
                let v1: Tile<i32, { [ME, BN] }> = select(le_tile(kp, qlim), ina + inb, zero_i);
                let v2: Tile<i32, { [ME, BN] }> = select(gt_tile(kp, wlo), v1, zero_i);
                let valid: Tile<bool, { [ME, BN] }> = eq_tile(v2, one_i);
                let qk: Tile<f32, { [ME, BN] }> = select(valid, qk, neg_big);
                let qk_max: Tile<f32, { [ME] }> = reduce_max(qk, 1i32);
                let m_blk: Tile<f32, { [ME, 1] }> = qk_max.reshape(const_shape![ME, 1]);
                let m_new: Tile<f32, { [ME, 1] }> = max_tile(m_i, m_blk * scale_log2.broadcast(const_shape![ME, 1]));
                let alpha: Tile<f32, { [ME, 1] }> = exp2(m_i - m_new, ftz::Disabled);
                let p: Tile<f32, { [ME, BN] }> = exp2(qk * scale_t - m_new.broadcast(const_shape![ME, BN]), ftz::Disabled);
                let p: Tile<f32, { [ME, BN] }> = select(valid, p, zero_mn);
                let l_blk: Tile<f32, { [ME] }> = reduce_sum(p, 1i32);
                l_i = l_i * alpha + l_blk.reshape(const_shape![ME, 1]);
                let p_b: Tile<bf16, { [ME, BN] }> = convert_tile(p);
                let pv: Tile<f32, { [ME, DV] }> = mma(p_b, tv, zero_md);
                let alpha_md: Tile<f32, { [ME, DV] }> = alpha.broadcast(const_shape![ME, DV]);
                acc = fma(acc, alpha_md, pv, rounding::NearestEven, ftz::Disabled);
                m_i = m_new;
            }

            let o: Tile<f32, { [ME, DV] }> = true_div(acc, l_i.broadcast(const_shape![ME, DV]));
            let o: Tile<bf16, { [ME, DV] }> = convert_tile(o);
            let o_shape: Shape<{ [-1, HQ, DV] }> = Shape::<{ [-1, HQ, DV] }> { dims: &[q_len] };
            let o_base: PointerTile<*mut bf16, { [] }> = pointer_to_tile(out_ptr).offset(q0 * HQ * D + dv_off);
            let o_tv: Tensor<bf16, { [-1, HQ, DV] }> = unsafe { make_tensor_view(o_base, o_shape, q_strides, tok) };
            let mut o_part: PartitionMut<bf16, { [BM, G, DV] }> =
                unsafe { o_tv.partition_full_mut(const_shape![BM, G, DV]) };
            let y: Tile<bf16, { [BM, G, DV] }> = o.reshape(const_shape![BM, G, DV]);
            unsafe {
                store_view_tko_mut(&mut o_part, y, [0i32, kvh, 0i32], ordering::Weak, scope::TileBlock, None,
                                   tma::Enabled)
            };
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Attention schedule.

/// The work list of [`attn_kernels::g4_attn`] for one packed batch and one layer kind.
///
/// Each item covers up to `bm` consecutive query rows of one segment (tiles start at the segment start, so a row's
/// keys and their block boundaries depend only on its own segment and its parent: a branch is bit-identical alone
/// or packed). Positions are `pos0 + offset` (the suffix continues its prefix's positions). For a query at
/// position `p` and a key at position `k` the masks are:
/// - **sliding** (window `W`): `p - W < k <= p` over the prefix (for a prefix row: its own segment) and the
///   suffix itself (causal);
/// - **full, block-bidirectional**: a prefix row sees its whole prefix; a suffix row its parent prefix and its
///   whole suffix (serve.patch's `noncausal` blocks);
/// - **full, causal**: `k <= p`.
///
/// Range A is the prefix keys, range B the suffix keys (empty for a prefix tile), each as a position interval
/// clipped to the keys some row of the tile can see; a key's packed row is `a_row0 + k` (A) or `b_row0 + k` (B).
///
/// **Super-block size `sb`** (the reference's SDPA kernel, measured on the R1 reference, docs/G0.md): the reference
/// runs the prefix forward and the suffix forward separately with keys indexed by position. A sliding layer's
/// prefix forward of at most `W` tokens passes no mask (`is_causal`) and runs FlashAttention (key blocks of 64);
/// every other call passes a mask and runs the memory-efficient kernel (key blocks of 128). Both round P to bf16
/// before P·V and rescale per key block, so the block boundaries (multiples of `sb` in key index) are matched. The
/// key index is the position except in a sliding layer's suffix forward when the prefix has `P >= W` tokens: the
/// reference's sliding cache then holds only the last `W - 1` prefix keys, so key index 0 is position `kv0 = P - W +
/// 1`. Such items are written with every position shifted by `-kv0` (`qp0`, the ranges) and the row bases by `+kv0`,
/// so the kernel's position-0-aligned blocks are the reference's; `qp0` is therefore a key index, not a position.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct G4AttnPlan {
    /// `[n, G4_WORK_FIELDS]`: `q0, q_len, qp0, a_row0, a_lo, a_hi, b_row0, b_lo, b_hi, sb`; `q_len == 0` marks an
    /// empty item.
    pub work: Vec<i32>,
}

/// Key block of the reference's FlashAttention path (sliding prefix forward without a mask).
pub const SDPA_FLASH_BLOCK: usize = 64;
/// Key block of the reference's memory-efficient path (every masked call).
pub const SDPA_EFFICIENT_BLOCK: usize = 128;

/// How a layer masks (see [`G4AttnPlan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G4Mask {
    Sliding(usize),
    BlockBidirectional,
    Causal,
}

impl G4Mask {
    /// The kernel's `window` argument.
    pub fn window(self) -> i32 {
        match self {
            G4Mask::Sliding(w) => w as i32,
            _ => 1 << 30,
        }
    }

    /// The kernel's `causal` argument.
    pub fn causal(self) -> bool {
        !matches!(self, G4Mask::BlockBidirectional)
    }
}

impl G4AttnPlan {
    pub fn num_items(&self) -> usize {
        self.work.len() / G4_WORK_FIELDS
    }

    /// Upper bound on the items of any batch of `t` tokens and `segments` segments.
    pub fn max_items(t: usize, segments: usize, bm: usize) -> usize {
        t.div_ceil(bm) + segments
    }

    /// The items whose key block is `sb` (for [`attn_kernels::g4_attn1`], one launch per block size), in order.
    pub fn with_block(&self, sb: usize) -> G4AttnPlan {
        let work = self.work.chunks_exact(G4_WORK_FIELDS).filter(|w| w[1] > 0 && w[9] as usize == sb).flatten()
            .copied().collect();
        G4AttnPlan { work }
    }

    pub fn pad_to(&mut self, n: usize) {
        assert!(n >= self.num_items(), "plan has {} items, more than {n}", self.num_items());
        self.work.resize(n * G4_WORK_FIELDS, 0);
    }

    pub fn new(segments: &[Segment], bm: usize, mask: G4Mask) -> Self {
        let mut items: Vec<[i32; G4_WORK_FIELDS]> = Vec::new();
        for s in segments {
            if s.parent < -1 {
                continue; // the padding segment
            }
            let parent = (!s.is_prefix()).then(|| segments[s.parent as usize]);
            let sb = match (mask, parent) {
                // transformers' `_ignore_causal_mask_sdpa`: no mask (FlashAttention) only while kv_length < W
                (G4Mask::Sliding(w), None) if (s.len as usize) < w => SDPA_FLASH_BLOCK,
                _ => SDPA_EFFICIENT_BLOCK,
            } as i64;
            // Key index 0 of the reference's call, as a position: a sliding layer's cache keeps only the last W - 1
            // prefix keys (`DynamicSlidingWindowLayer`), so a suffix forward's keys start at position P - (W - 1).
            let kv0 = match (mask, parent) {
                (G4Mask::Sliding(w), Some(p)) => (p.len as i64 - (w as i64 - 1)).max(0),
                _ => 0,
            };
            let mut q = s.start;
            while q < s.end() {
                let n = (s.end() - q).min(bm as u32);
                let p_first = (s.pos0 + (q - s.start)) as i64; // position of the tile's first query
                let p_last = p_first + n as i64 - 1;
                // Position intervals [lo, hi) of the prefix (A) and suffix (B) keys some row of the tile may see.
                let (lo, hi) = match mask {
                    G4Mask::Sliding(w) => ((p_first - w as i64 + 1).max(0), p_last + 1),
                    G4Mask::Causal => (0, p_last + 1),
                    G4Mask::BlockBidirectional => (0, s.pos0 as i64 + s.len as i64),
                };
                let item = match parent {
                    None => {
                        let (a_lo, a_hi) = (lo, hi.min(s.len as i64));
                        [q as i64, n as i64, p_first, s.start as i64, a_lo, a_hi, 0, 0, 0, sb]
                    }
                    Some(p) => {
                        let plen = p.len as i64;
                        let (a_lo, a_hi) = (lo.min(plen), hi.min(plen));
                        let (b_lo, b_hi) = (lo.max(s.pos0 as i64), hi);
                        let b_row0 = s.start as i64 - s.pos0 as i64;
                        // Shift every position by kv0 (rows by +kv0) so the kernel's blocks start at key index 0
                        // of the reference's call; the masks only compare position differences.
                        let (a_lo, a_hi) = if a_hi > a_lo { (a_lo - kv0, a_hi - kv0) } else { (0, 0) };
                        let (b_lo, b_hi) = if b_hi > b_lo { (b_lo - kv0, b_hi - kv0) } else { (0, 0) };
                        debug_assert!(a_lo >= 0 && b_lo >= 0);
                        [q as i64, n as i64, p_first - kv0, p.start as i64 + kv0, a_lo, a_hi, b_row0 + kv0, b_lo,
                         b_hi, sb]
                    }
                };
                items.push(item.map(|v| v as i32));
                q += n;
            }
        }
        items.sort_by_key(|w| std::cmp::Reverse((w[5] - w[4]) + (w[8] - w[7])));
        G4AttnPlan { work: items.into_iter().flatten().collect() }
    }
}

/// Tiles of [`attn_kernels::g4_attn`] for a head dim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct G4AttnTiles {
    pub bm: usize,
    pub bn: usize,
    pub latency: usize,
    pub p_split: usize,
    pub d_split: usize,
    pub warps: usize,
}

impl G4AttnTiles {
    /// Tiles for `head_dim` and `g = heads / kv_heads` query heads per kv head: `bm · g = 32` MMA rows, 32-key
    /// sub-blocks, 8 warps (G2: measured on GB10, `bench_attention`, docs/G2.md: 5.6 ms per sliding layer and
    /// 32.5 ms per full layer at 16k tokens, against 6.8 and 55.6 ms with G0's 4 warps).
    pub fn for_head_dim(head_dim: usize, g: usize) -> Self {
        let bm = (32 / g).max(1);
        let d_split = if head_dim >= 512 { 2 } else { 1 };
        G4AttnTiles { bm, bn: 32, latency: 2, p_split: 1, d_split, warps: 8 }
    }
}

/// Tiles of the single-pass [`attn_kernels::g4_attn1`]: `bm` query tokens per item (`bm · g` MMA rows), the
/// value dims split `d_split` ways over the grid's z, `warps` per tile block. The key block is the item's `sb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct G4Attn1Tiles {
    pub bm: usize,
    pub latency: usize,
    pub d_split: usize,
    pub warps: usize,
}

impl G4Attn1Tiles {
    /// The measured choice for `head_dim` and `g = heads / kv_heads` (docs/G2.md, `bench_attention`).
    pub fn for_head_dim(head_dim: usize, g: usize) -> Self {
        if head_dim >= 512 {
            G4Attn1Tiles { bm: (32 / g).max(1), latency: 2, d_split: 2, warps: 4 }
        } else {
            G4Attn1Tiles { bm: (32 / g).max(1), latency: 2, d_split: 1, warps: 4 }
        }
    }

    /// `$SYSONE_G4_ATTN_TILES` = `bm,d_split,warps[,latency]` overrides (tuning only); a malformed value is an error,
    /// not silently ignored. Unset or empty: `self`.
    pub fn with_env(self, var: &str) -> Result<Self> {
        match std::env::var(var) {
            Err(_) => Ok(self),
            Ok(v) => self.with_override(&v).with_context(|| format!("{var}={v:?}")),
        }
    }

    /// [`G4Attn1Tiles::with_env`] for a given value.
    pub fn with_override(self, v: &str) -> Result<Self> {
        if v.trim().is_empty() {
            return Ok(self);
        }
        let f = v.split(',').map(|x| x.trim().parse::<usize>()).collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("expected bm,d_split,warps[,latency]: {e}"))?;
        match f.as_slice() {
            [bm, ds, w] => Ok(G4Attn1Tiles { bm: *bm, d_split: *ds, warps: *w, ..self }),
            [bm, ds, w, l] => Ok(G4Attn1Tiles { bm: *bm, d_split: *ds, warps: *w, latency: *l }),
            _ => bail!("expected bm,d_split,warps[,latency] (3 or 4 numbers), got {}", f.len()),
        }
    }
}

/// Launch the single-pass [`attn_kernels::g4_attn1`] over a work list whose items all have key block `bn`.
///
/// # Safety
/// As [`g4_attn`].
pub unsafe fn g4_attn1(a: G4AttnArgs, tiles: G4Attn1Tiles, bn: usize) -> Result<impl GraphNode> {
    ensure!(a.heads % a.kv_heads == 0, "{} heads over {} kv heads", a.heads, a.kv_heads);
    let g = a.heads / a.kv_heads;
    ensure!(g.is_power_of_two() && tiles.bm.is_power_of_two() && (tiles.bm * g) >= 16,
            "g4_attn1: bm {} x g {g} must be a power of two >= 16", tiles.bm);
    ensure!(a.head_dim.is_power_of_two() && a.head_dim % tiles.d_split == 0, "head_dim {}", a.head_dim);
    ensure!(bn.is_power_of_two() && (16..=SDPA_EFFICIENT_BLOCK).contains(&bn), "g4_attn1: key block {bn}");
    let generics = vec![
        tiles.bm.to_string(),
        bn.to_string(),
        a.head_dim.to_string(),
        g.to_string(),
        (tiles.bm * g).to_string(),
        a.heads.to_string(),
        a.kv_heads.to_string(),
        tiles.latency.to_string(),
        (a.head_dim / tiles.d_split).to_string(),
    ];
    let mut opts = cutile::tile_kernel::CompileOptions::default();
    if tiles.warps > 0 {
        opts = opts.num_worker_warps_per_cta(tiles.warps as i32);
    }
    Ok(unsafe { attn_kernels::g4_attn1(a.out, a.q, a.k, a.v, a.work, a.num_items as i32, a.scale, a.causal as i32, a.window) }
        .generics(generics)
        .compile_options(opts)
        .grid((a.num_items.max(1) as u32, a.kv_heads as u32, tiles.d_split as u32)))
}

/// Device buffers of one [`attn_kernels::g4_attn`] launch.
#[derive(Clone, Copy, Debug)]
pub struct G4AttnArgs {
    pub out: DevicePointer<bf16>,
    pub q: DevicePointer<bf16>,
    pub k: DevicePointer<bf16>,
    pub v: DevicePointer<bf16>,
    pub work: DevicePointer<i32>,
    pub num_items: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub causal: bool,
    pub window: i32,
}

/// Launch [`attn_kernels::g4_attn`].
///
/// # Safety
/// Every pointer must reference a live device buffer of the documented shape for the batch the plan was built
/// from (with `tiles.bm`), and `out` must not alias any input.
pub unsafe fn g4_attn(a: G4AttnArgs, tiles: G4AttnTiles) -> Result<impl GraphNode> {
    ensure!(a.heads % a.kv_heads == 0, "{} heads over {} kv heads", a.heads, a.kv_heads);
    let g = a.heads / a.kv_heads;
    ensure!(g.is_power_of_two() && tiles.bm.is_power_of_two() && (tiles.bm * g) >= 16,
            "g4_attn: bm {} x g {g} must be a power of two >= 16", tiles.bm);
    ensure!(a.head_dim.is_power_of_two() && a.head_dim % tiles.d_split == 0, "head_dim {}", a.head_dim);
    ensure!(SDPA_FLASH_BLOCK % tiles.bn == 0 && SDPA_EFFICIENT_BLOCK % tiles.bn == 0, "g4_attn: bn {} must divide the \
             SDPA key blocks", tiles.bn);
    let generics = vec![
        tiles.bm.to_string(),
        tiles.bn.to_string(),
        a.head_dim.to_string(),
        g.to_string(),
        (tiles.bm * g).to_string(),
        a.heads.to_string(),
        a.kv_heads.to_string(),
        tiles.latency.to_string(),
        tiles.p_split.to_string(),
        (a.head_dim / tiles.d_split).to_string(),
    ];
    let mut opts = cutile::tile_kernel::CompileOptions::default();
    if tiles.warps > 0 {
        opts = opts.num_worker_warps_per_cta(tiles.warps as i32);
    }
    Ok(unsafe { attn_kernels::g4_attn(a.out, a.q, a.k, a.v, a.work, a.num_items as i32, a.scale, a.causal as i32, a.window) }
        .generics(generics)
        .compile_options(opts)
        .grid((a.num_items.max(1) as u32, a.kv_heads as u32, tiles.d_split as u32)))
}

/// Launch [`head_kernels::g4_head_norm_rope`] over `rows` tokens.
///
/// # Safety
/// `x` must address `rows` rows of `heads · head_dim` bf16 values `x_stride` elements apart, `out` a contiguous
/// `[rows, heads · head_dim]` buffer not aliasing `x`; `w` (when `weighted`), `pos` (`rows` entries) and `inv_freq`
/// (`head_dim / 2`) must be live.
#[allow(clippy::too_many_arguments)]
pub unsafe fn g4_head_norm_rope<'a>(
    out: DevicePointer<bf16>,
    x: DevicePointer<bf16>,
    x_stride: usize,
    rows: usize,
    heads: usize,
    head_dim: usize,
    w: &'a Tensor<bf16>,
    weighted: bool,
    rope: bool,
    pos: &'a Tensor<i32>,
    inv_freq: &'a Tensor<f32>,
    eps: f32,
) -> Result<impl GraphNode + 'a> {
    ensure!(head_dim.is_power_of_two() && heads.is_power_of_two(), "heads {heads} x head_dim {head_dim}");
    ensure!(weighted || !rope, "g4_head_norm_rope: RoPE without a norm weight is not implemented (v_norm has no RoPE)");
    let generics = vec![heads.to_string(), head_dim.to_string(), (head_dim / 2).to_string(),
                        u8::from(weighted).to_string(), u8::from(rope).to_string()];
    Ok(unsafe { head_kernels::g4_head_norm_rope(out, x, x_stride as i32, rows as i32, w, pos, inv_freq, eps) }
        .generics(generics)
        .grid((rows.max(1) as u32, 1, 1)))
}

fn rows_cols<T: cuda_core::DType>(t: &Tensor<T>) -> Result<(usize, usize)> {
    let s = t.shape();
    ensure!(s.len() == 2, "expected a rank-2 tensor, got {s:?}");
    Ok((s[0] as usize, s[1] as usize))
}

/// `out = rms_norm(x) (· w)` over the first `rows` rows.
pub fn rms_norm<'a>(out: &'a Tensor<bf16>, x: &'a Tensor<bf16>, w: &'a Tensor<bf16>, weighted: bool, rows: usize,
                    eps: f32) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(x)?;
    ensure!(rows_cols(out)?.1 == n, "rms_norm out {:?} vs x {:?}", out.shape(), x.shape());
    Ok(unsafe { kernels::g4_rms_norm(out, x, w, n as f32, eps) }
        .generics(vec![np2(n).to_string(), u8::from(weighted).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

/// `r = bf16(r + bf16(rms_norm(x) · w))` in place over the first `rows` rows.
pub fn add_norm<'a>(r: &'a Tensor<bf16>, x: &'a Tensor<bf16>, w: &'a Tensor<bf16>, rows: usize, eps: f32)
    -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(x)?;
    Ok(unsafe { kernels::g4_add_norm(r, x, w, n as f32, eps) }
        .generics(vec![np2(n).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

/// The layer end ([`kernels::g4_ffn_out`]) in place on `r` over the first `rows` rows.
#[allow(clippy::too_many_arguments)]
pub fn ffn_out<'a>(r: &'a Tensor<bf16>, a: &'a Tensor<bf16>, b: &'a Tensor<bf16>, w1: &'a Tensor<bf16>,
                   w2: &'a Tensor<bf16>, w: &'a Tensor<bf16>, ls: f32, rows: usize, eps: f32)
    -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(r)?;
    Ok(unsafe { kernels::g4_ffn_out(r, a, b, w1, w2, w, n as f32, eps, ls) }
        .generics(vec![np2(n).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

/// The post-attention norms ([`kernels::g4_post_attn`]) over the first `rows` rows.
#[allow(clippy::too_many_arguments)]
pub fn post_attn<'a>(r: &'a Tensor<bf16>, o: &'a Tensor<bf16>, w_post: &'a Tensor<bf16>, q: &'a Tensor<f4e2m1fnx2>,
                     s: &'a Tensor<f8e4m3fn>, w_ff: &'a Tensor<bf16>, igs: f32, rn: &'a Tensor<bf16>,
                     rscale: &'a Tensor<bf16>, root: f32, xe: &'a Tensor<bf16>, w_ff2: &'a Tensor<bf16>, rows: usize,
                     eps: f32) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(r)?;
    ensure!(n % 16 == 0, "post_attn: {n} columns");
    let np = np2(n);
    Ok(unsafe { kernels::g4_post_attn(r, o, w_post, q, s, w_ff, rn, rscale, xe, w_ff2, n as f32, eps, igs, root) }
        .generics(vec![np.to_string(), (np / 2).to_string(), (np / 16).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

/// The layer end with the next layer's input norm ([`kernels::g4_ffn_out_norm`]) over the first `rows` rows.
#[allow(clippy::too_many_arguments)]
pub fn ffn_out_norm<'a>(r: &'a Tensor<bf16>, a: &'a Tensor<bf16>, b: &'a Tensor<bf16>, w1: &'a Tensor<bf16>,
                        w2: &'a Tensor<bf16>, w: &'a Tensor<bf16>, ls: f32, hn: &'a Tensor<bf16>,
                        w_next: &'a Tensor<bf16>, rows: usize, eps: f32) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(r)?;
    Ok(unsafe { kernels::g4_ffn_out_norm(r, a, b, w1, w2, w, hn, w_next, n as f32, eps, ls) }
        .generics(vec![np2(n).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

pub fn router_norm<'a>(out: &'a Tensor<bf16>, x: &'a Tensor<bf16>, scale: &'a Tensor<bf16>, root: f32, rows: usize,
                       eps: f32) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(x)?;
    Ok(unsafe { kernels::g4_router_norm(out, x, scale, n as f32, eps, root) }
        .generics(vec![np2(n).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

pub fn router_topk<'a>(idx: &'a Tensor<i32>, w: &'a Tensor<f32>, logits: &'a Tensor<bf16>, pes: &'a Tensor<bf16>,
                       k: usize, rows: usize) -> Result<impl GraphNode + 'a> {
    let (_, e) = rows_cols(logits)?;
    ensure!(e.is_power_of_two(), "router_topk: {e} experts (a power of two is required)");
    ensure!(rows_cols(idx)?.1 == k && rows_cols(w)?.1 == k && k.is_power_of_two(), "router_topk: k = {k}");
    Ok(unsafe { kernels::g4_router_topk(idx, w, logits, pes) }
        .generics(vec![e.to_string(), k.to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_nvfp4<'a>(q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, x: &'a Tensor<bf16>, w: &'a Tensor<bf16>,
                          igs: f32, rows: usize, eps: f32) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(x)?;
    ensure!(n % 16 == 0, "N = {n}");
    let p = np2(n);
    Ok(unsafe { kernels::g4_rms_norm_nvfp4(q, s, x, w, n as f32, eps, igs) }
        .generics(vec![p.to_string(), (p / 2).to_string(), (p / 16).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

/// Columns per tile block of [`kernels::g4_gelu_mul_nvfp4`].
pub const GELU_BLOCK: usize = 64;

/// `gu [R, 2I]` → NVFP4 `q [R, I/2]`, `s [R, I/16]` of `bf16(bf16(gelu_tanh(g)) · u)`, with `igs_row[r]` per row
/// (`igs_row = Some`) or one `igs`.
#[allow(clippy::too_many_arguments)]
pub fn gelu_mul_nvfp4<'a>(q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, gu: &'a Tensor<bf16>,
                          igs_row: &'a Tensor<f32>, per_row: bool, igs: f32, rows: usize)
    -> Result<impl GraphNode + 'a> {
    let (_, n2) = rows_cols(gu)?;
    let i = n2 / 2;
    let b = GELU_BLOCK;
    ensure!(n2 % 2 == 0 && i % b == 0, "gelu_mul: I = {i} is not a multiple of {b}");
    Ok(unsafe { kernels::g4_gelu_mul_nvfp4(q, s, gu, igs_row, i as i32, igs) }
        .generics(vec![b.to_string(), (b / 2).to_string(), (b / 16).to_string(), u8::from(per_row).to_string()])
        .grid((rows.max(1) as u32, (i / b) as u32, 1)))
}

pub fn gather_quant<'a>(q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, x: &'a Tensor<bf16>, perm: &'a Tensor<i32>,
                        igs_row: &'a Tensor<f32>, rows: usize) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(x)?;
    let p = np2(n);
    Ok(unsafe { kernels::g4_gather_quant(q, s, x, perm, igs_row) }
        .generics(vec![p.to_string(), (p / 2).to_string(), (p / 16).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

pub fn moe_combine<'a>(out: &'a Tensor<bf16>, y: &'a Tensor<bf16>, inv: &'a Tensor<i32>, w: &'a Tensor<f32>, k: usize,
                       rows: usize) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(y)?;
    Ok(unsafe { kernels::g4_moe_combine(out, y, inv, w) }
        .generics(vec![np2(n).to_string(), k.to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

pub fn gather_rows<'a>(out: &'a Tensor<bf16>, src: &'a Tensor<bf16>, idx: &'a Tensor<i32>, rows: usize)
    -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(src)?;
    Ok(unsafe { kernels::g4_gather_rows(out, src, idx) }.generics(vec![np2(n).to_string()]).grid((rows.max(1) as u32, 1, 1)))
}

pub fn embed_scale<'a>(out: &'a Tensor<bf16>, table: &'a Tensor<bf16>, ids: &'a Tensor<i32>, s: f32, rows: usize)
    -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(table)?;
    Ok(unsafe { kernels::g4_embed_scale(out, table, ids, s) }.generics(vec![np2(n).to_string()]).grid((rows.max(1) as u32, 1, 1)))
}

pub fn scale_rows<'a>(out: &'a Tensor<bf16>, x: &'a Tensor<bf16>, s: f32, rows: usize) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(x)?;
    Ok(unsafe { kernels::g4_scale_rows(out, x, s) }.generics(vec![np2(n).to_string()]).grid((rows.max(1) as u32, 1, 1)))
}

/// `out [rows, K] = dequant(q [rows, K/2], s [rows, K/16], gs)` ([`kernels::g4_dequant_nvfp4`]).
pub fn dequant_nvfp4<'a>(out: &'a Tensor<bf16>, q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, gs: f32, rows: usize)
    -> Result<impl GraphNode + 'a> {
    let (_, k) = rows_cols(out)?;
    ensure!(k % 32 == 0 && rows_cols(q)?.1 * 2 == k && rows_cols(s)?.1 * 16 == k, "dequant_nvfp4 {:?} {:?} {:?}",
            out.shape(), q.shape(), s.shape());
    let np = np2(k);
    Ok(unsafe { kernels::g4_dequant_nvfp4(out, q, s, gs) }
        .generics(vec![np.to_string(), (np / 2).to_string(), (np / 16).to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

pub fn softcap<'a>(out: &'a Tensor<f32>, x: &'a Tensor<f32>, cap: f32, rows: usize) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(x)?;
    Ok(unsafe { kernels::g4_softcap(out, x, cap) }.generics(vec![np2(n).to_string()]).grid((rows.max(1) as u32, 1, 1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::DecisionBatch;

    /// Every query row's visible key positions, from the plan, equal the mask's definition.
    fn check(b: &DecisionBatch, mask: G4Mask, bm: usize) {
        let plan = G4AttnPlan::new(&b.segments, bm, mask);
        let pos = crate::kernels::attention::positions(&b.segments);
        let seg_of = |row: usize| b.segments.iter().position(|s| (s.start as usize) <= row && row < s.end() as usize).unwrap();
        let mut seen = vec![0; b.num_tokens()];
        for w in plan.work.chunks(G4_WORK_FIELDS) {
            let [q0, n, qp0, a_row0, a_lo, a_hi, b_row0, b_lo, b_hi, sb] = *w else { unreachable!() };
            assert!(sb == SDPA_FLASH_BLOCK as i32 || sb == SDPA_EFFICIENT_BLOCK as i32);
            assert!(a_hi <= b_lo || b_hi <= b_lo, "ranges overlap: {w:?}");
            // kv0: the item's key-index origin (0, or P - W + 1 for a sliding suffix item whose prefix fills the window)
            let kv0 = pos[q0 as usize] as i32 - qp0;
            let seg = &b.segments[seg_of(q0 as usize)];
            let want_kv0 = match mask {
                G4Mask::Sliding(w) if !seg.is_prefix() =>
                    (b.segments[seg.parent as usize].len as i32 - (w as i32 - 1)).max(0),
                _ => 0,
            };
            assert_eq!(kv0, want_kv0, "item {w:?}: key index origin");
            assert!(a_lo >= 0 && b_lo >= 0, "{w:?}");
            let want_sb = match mask {
                G4Mask::Sliding(w) if seg.is_prefix() && (seg.len as usize) < w => SDPA_FLASH_BLOCK,
                _ => SDPA_EFFICIENT_BLOCK,
            };
            assert_eq!(sb, want_sb as i32, "{w:?}");
            for i in 0..n {
                let row = (q0 + i) as usize;
                assert_eq!(pos[row] as i32, qp0 + kv0 + i, "row {row} position");
                seen[row] += 1;
                let qp = qp0 + i;
                let mut got = Vec::new();
                for (row0, lo, hi) in [(a_row0, a_lo, a_hi), (b_row0, b_lo, b_hi)] {
                    for kp in lo..hi {
                        if (!mask.causal() || kp <= qp) && kp > qp - mask.window() {
                            got.push((row0 + kp) as usize);
                        }
                    }
                }
                got.sort_unstable();
                let s = &b.segments[seg_of(row)];
                let p = pos[row] as i64;
                let mut want = Vec::new();
                for (krow, &kp) in pos.iter().enumerate() {
                    let ks = seg_of(krow);
                    let kseg = &b.segments[ks];
                    let same_req = ks == seg_of(row) || (!s.is_prefix() && ks == s.parent as usize);
                    let kp = kp as i64;
                    let vis = same_req && match mask {
                        G4Mask::Sliding(w) => kp <= p && kp > p - w as i64,
                        G4Mask::Causal => kp <= p,
                        G4Mask::BlockBidirectional => true,
                    };
                    let _ = kseg;
                    if vis {
                        want.push(krow);
                    }
                }
                assert_eq!(got, want, "row {row} mask {mask:?}");
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
        assert!(plan.num_items() <= G4AttnPlan::max_items(b.num_tokens(), b.segments.len(), bm));
    }

    /// Every query row's visible key rows as the plan and the kernels' predicate (`g4_attn`, `g4_attn1`:
    /// `kp <= qlim && kp > qpos - window` over the item's prefix and suffix key ranges) define them.
    fn plan_visible(b: &DecisionBatch, mask: G4Mask, bm: usize) -> Vec<Vec<usize>> {
        let plan = G4AttnPlan::new(&b.segments, bm, mask);
        let mut vis = vec![Vec::new(); b.num_tokens()];
        for w in plan.work.chunks(G4_WORK_FIELDS) {
            let [q0, n, qp0, a_row0, a_lo, a_hi, b_row0, b_lo, b_hi, _] = *w else { unreachable!() };
            for i in 0..n {
                let qp = qp0 + i;
                for (row0, lo, hi) in [(a_row0, a_lo, a_hi), (b_row0, b_lo, b_hi)] {
                    for kp in lo..hi {
                        if (!mask.causal() || kp <= qp) && kp > qp - mask.window() {
                            vis[(q0 + i) as usize].push((row0 + kp) as usize);
                        }
                    }
                }
            }
        }
        vis.iter_mut().for_each(|v| v.sort_unstable());
        vis
    }

    /// The sliding-window edge, pinned at groundhog-1's window (config `sliding_window` = 1024) independently of
    /// any gate: L1-long's diagnostic with a window of 1,025 (off by one) passes the fp4-mode `[groundhog_long]`
    /// gates (docs/L1-long.md), so the edge is checked structurally here. The definition is transformers 5.17's
    /// `sliding_window_causal_mask_function` = `sliding_window_overlay` (`kv_idx > q_idx - sliding_window`) AND
    /// `causal_mask_function` (`kv_idx <= q_idx`), on positions; a suffix sees its own request's prefix and its own
    /// suffix (qev's sliding cache keeps the last W - 1 prefix keys). For every query row of a packed batch with
    /// long prefixes and suffixes (prefix 3,000 with a 1,300-token suffix, prefixes of W - 1, W and W + 1), the key
    /// at q - 1023 is visible and the keys at q - 1024 and q - 1025 are not, wherever they fall: prefix -> prefix,
    /// suffix -> prefix (including the cache's first key P - 1023) and suffix -> suffix.
    /// A malformed tiles override is an error, not silently the default.
    #[test]
    fn attn1_tiles_override_is_checked() {
        let base = G4Attn1Tiles::for_head_dim(256, 2);
        assert_eq!(base.with_override("").unwrap(), base);
        assert_eq!(base.with_override("8,1,8").unwrap(), G4Attn1Tiles { bm: 8, d_split: 1, warps: 8, ..base });
        assert_eq!(base.with_override("8, 2, 4, 3").unwrap(), G4Attn1Tiles { bm: 8, d_split: 2, warps: 4, latency: 3 });
        assert!(base.with_override("8,1").is_err() && base.with_override("8,x,4").is_err());
        assert!(base.with_override("1,2,3,4,5").is_err());
    }

    #[test]
    fn sliding_window_edge_is_pinned_at_1024() {
        let cfg: crate::engine::gemma4::config::Gemma4Config =
            serde_json::from_value(crate::engine::gemma4::config::tests::groundhog_json()).unwrap();
        let w = cfg.text_config.sliding_window;
        assert_eq!(w, 1024, "groundhog-1's sliding window");
        let mask = G4Mask::Sliding(w);
        assert_eq!((mask.window(), mask.causal()), (1024, true), "the kernels' window and causal arguments");
        // transformers' mask function on positions
        let tf = |q: i64, kv: i64| kv > q - w as i64 && kv <= q;
        assert!(tf(5000, 5000 - 1023) && !tf(5000, 5000 - 1024) && !tf(5000, 5000 - 1025) && !tf(5000, 5001));

        let mut b = DecisionBatch::default();
        b.push_request(&[1; 3000], &[(&[2; 5], 2), (&[3; 1300], 2), (&[4; 1], 2)]).unwrap();
        b.push_request(&[5; 1023], &[(&[6; 40], 2)]).unwrap();
        b.push_request(&[7; 1024], &[(&[8; 3], 2), (&[9; 1030], 2)]).unwrap();
        b.push_request(&[10; 1025], &[(&[11; 1], 2)]).unwrap();
        // the engine's tiles for the sliding layers (head_dim 256, 16 query / 8 kv heads), both attention kernels
        let bms = [G4AttnTiles::for_head_dim(256, 2).bm, G4Attn1Tiles::for_head_dim(256, 2).bm];
        let pos = crate::kernels::attention::positions(&b.segments);
        let seg_of = |row: usize| b.segments.iter().position(|s| (s.start as usize) <= row && row < s.end() as usize).unwrap();
        for bm in bms {
            check(&b, mask, bm);
            let vis = plan_visible(&b, mask, bm);
            // (prefix->prefix, suffix->prefix, suffix->suffix) edges seen, and the cache's first key P - 1023
            let mut kinds = [0usize; 3];
            let mut cache_first = 0;
            for row in 0..b.num_tokens() {
                let s = &b.segments[seg_of(row)];
                let q = pos[row] as i64;
                // the row of the request's key at position kp (None: no such key on this row's path)
                let key_row = |kp: i64| -> Option<usize> {
                    if kp < 0 {
                        return None;
                    }
                    if s.is_prefix() {
                        return Some(s.start as usize + kp as usize);
                    }
                    let p = &b.segments[s.parent as usize];
                    if kp < p.len as i64 { Some(p.start as usize + kp as usize) } else { Some(s.start as usize + (kp - s.pos0 as i64) as usize) }
                };
                for d in [0i64, 1, 1022, 1023, 1024, 1025, 1026] {
                    let Some(kr) = key_row(q - d) else { continue };
                    let seen = vis[row].binary_search(&kr).is_ok();
                    assert_eq!(seen, tf(q, q - d), "bm {bm}: row {row} (position {q}) key at q - {d}: plan says {seen}");
                    assert_eq!(seen, d <= 1023, "bm {bm}: row {row}: the window edge");
                    if d >= 1023 && d <= 1024 {
                        let k_prefix = !s.is_prefix() && (q - d) < b.segments[s.parent as usize].len as i64;
                        kinds[if s.is_prefix() { 0 } else if k_prefix { 1 } else { 2 }] += 1;
                        if !s.is_prefix() && d == 1023 && q - d == b.segments[s.parent as usize].len as i64 - 1023 {
                            cache_first += 1;
                        }
                    }
                }
                // and nothing beyond: the row sees exactly min(q + 1, 1024) keys of its own path
                assert_eq!(vis[row].len() as i64, (q + 1).min(1024), "bm {bm}: row {row} (position {q}): key count");
            }
            assert!(kinds.iter().all(|&k| k > 100), "bm {bm}: edges exercised {kinds:?}");
            assert!(cache_first >= 4, "bm {bm}: suffix rows whose window starts at the cache's first key: {cache_first}");
        }
    }

    #[test]
    fn plans_implement_the_masks() {
        let mut b = DecisionBatch::default();
        b.push_request(&[1; 40], &[(&[2; 5], 2), (&[3; 30], 2), (&[4; 1], 2)]).unwrap();
        b.push_request(&[5; 3], &[(&[6; 17], 2)]).unwrap();
        b.push_request(&[7; 9], &[(&[8; 2], 2)]).unwrap();
        for bm in [4, 16] {
            for mask in [G4Mask::Sliding(7), G4Mask::Sliding(1), G4Mask::Sliding(64), G4Mask::Sliding(40),
                         G4Mask::Sliding(41), G4Mask::Sliding(9), G4Mask::BlockBidirectional, G4Mask::Causal] {
                check(&b, mask, bm);
            }
        }
    }
}
