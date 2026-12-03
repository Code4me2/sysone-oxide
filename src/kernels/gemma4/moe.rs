//! Grouped MoE kernels (G1, docs/G1.md): device-side routing → expert grouping, gather + NVFP4 quantize, grouped
//! GEMMs over all experts of a layer, GELU-tanh·mul + quantize, and the top-k-ordered fp32 combine. No host
//! synchronization: every count and offset lives on the device, so a forward with these kernels can be captured as
//! a CUDA graph.
//!
//! # Layout
//!
//! The `R = T·K` routes (token `t`, slot `j` → route `t·K + j`) of the real tokens (`header[0]` of the step
//! metadata; padding tokens are not routed) are grouped by expert into a row space padded per expert to a multiple
//! of `BM` rows ("grouped rows"): expert `e` owns rows `off[e] .. off[e] + cnt[e]` (then padding up to the next
//! multiple of `BM`), experts in increasing order. Each `BM`-row tile belongs to one expert (`tile_expert[tile]`,
//! `-1` past `ntiles`). Within an expert the order of the rows is whatever the counting atomics produce (it can
//! differ between runs); nothing depends on it, because every kernel below computes a row from that row's data alone
//! with a fixed tiling (the GEMMs have no split-K and one K order), so a row's bits do not depend on its position, on
//! the other rows of its tile, or on the batch. Padding rows hold stale data and their outputs are never read. That
//! data is not necessarily finite: with the bf16 weight cache `y` is both the gathered input and the down output, so
//! its padding rows feed back through gate/up, GELU and down across layers and steps and can overflow to inf/NaN.
//! This is harmless: every MMA output row depends only on its own input row, quantization groups are per row, and
//! the combine reads only the routes' rows (`inv`).
//!
//! | kernel | what |
//! |---|---|
//! | [`moe_kernels::g4_fill_i32`] | zero the per-expert counters |
//! | [`moe_kernels::g4_moe_rank`] | per route: `rank = atomic_add(count[e], 1)` |
//! | [`moe_kernels::g4_moe_offsets`] | one tile block: padded offsets, counts, tile → expert map, number of tiles |
//! | [`moe_kernels::g4_moe_scatter`] | per route: grouped row `off[e] + rank`; `inv[route] = row`, `perm[row] = token` |
//! | [`moe_kernels::g4_moe_gather_quant`] | per grouped row: quantize `x[perm[row]]` with its expert's gate/up input scale |
//! | [`moe_kernels::g4_moe_gemm_fp4`] | grouped block-scaled FP4 GEMM, per-expert epilogue scale (G0's `fp4` numerics) |
//! | [`moe_kernels::g4_moe_gemm_qdq`] | grouped GEMM on bf16-dequantized operands (the QDQ reference's numerics) |
//! | [`moe_kernels::g4_moe_gelu_quant`] | `bf16(bf16(gelu_tanh(g)) · u)` → NVFP4 with the row's expert's down input scale |
//! | [`moe_kernels::g4_moe_combine`] | `out[t] = bf16(Σ_j f32(y[inv[t·K+j]]) · w[t·K+j])`, fp32, `j` in top-k order |

use anyhow::{Result, ensure};
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::half::bf16;
use cutile::prelude::*;

use super::np2;

/// Routes per tile block of the routing kernels.
pub const ROUTE_CHUNK: usize = 1024;
/// Tiles per iteration of the tile → expert map.
pub const TILE_CHUNK: usize = 128;
/// Tile blocks of the per-row MoE kernels (gathers, GELU·mul + quantize): persistent loops over the live rows.
pub const ROW_GRID: usize = 2048;

#[cutile::module]
pub mod moe_kernels {
    use cutile::core::*;

    fn scalar_i32(part: &Partition<i32, { [1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = part.load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    fn scalar_f32(part: &Partition<f32, { [1] }>, i: i32) -> f32 {
        let v: Tile<f32, { [1] }> = part.load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// Quantize a `[R, C]` tile of bf16-valued activations to NVFP4 (a copy of `super::kernels::quant_tile`;
    /// cuTile modules cannot share device functions). compressed-tensors' QDQ, `crate::kernels::nvfp4` docs.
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

    /// compressed-tensors' `_dequantize` of an `[R, C]` NVFP4 tile: `bf16(e2m1 · (f32(s8) / gs))` (f32 division,
    /// f32 product, one bf16 rounding; `g4_dequant_nvfp4`'s arithmetic).
    pub fn dequant_tile<const R: i32, const C: i32, const G: i32>(
        q: Tile<f4e2m1fn, { [R, C] }>,
        s: Tile<f8e4m3fn, { [R, G] }>,
        gs: f32,
    ) -> Tile<bf16, { [R, C] }> {
        let ef: Tile<f32, { [R, C] }> = convert_tile(q);
        let sf: Tile<f32, { [R, G] }> = convert_tile(s);
        let gst: Tile<f32, { [R, G] }> = broadcast_scalar(gs, const_shape![R, G]);
        let eff: Tile<f32, { [R, G] }> = divf(sf, gst, rounding::NearestEven, ftz::Disabled);
        let effb: Tile<f32, { [R, G, 16] }> = eff.reshape(const_shape![R, G, 1]).broadcast(const_shape![R, G, 16]);
        let y: Tile<f32, { [R, G, 16] }> =
            mulf(ef.reshape(const_shape![R, G, 16]), effb, rounding::NearestEven, ftz::Disabled);
        ftof(y.reshape(const_shape![R, C]), rounding::NearestEven)
    }

    /// `out[i] = v` for `i < len(out)`. Grid `(ceil(len / CH))`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_fill_i32<const CH: i32>(out: &Tensor<i32, { [-1] }>, v: i32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: Tile<i32, { [CH] }> = broadcast_scalar(v, const_shape![CH]);
        let mut p = unsafe { out.partition_full_mut(const_shape![CH]) };
        p.store(t, [pid.0]);
    }

    /// The header of one token chunk of the MoE (G2, long buckets): `out[0] = clamp(header[0] - c0, 0, c)`, the
    /// real tokens among the chunk's `c` tokens starting at `c0`. One tile block.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_chunk_header(out: &Tensor<i32, { [-1] }>, header: &Tensor<i32, { [-1] }>, c0: i32, c: i32) {
        let hp: Partition<i32, { [1] }> = header.partition(const_shape![1]);
        let n: i32 = scalar_i32(&hp, 0i32) - c0;
        let n: i32 = min(max(n, 0i32), c);
        let t: Tile<i32, { [1] }> = broadcast_scalar(n, const_shape![1]);
        let mut p = unsafe { out.partition_full_mut(const_shape![1]) };
        p.store(t, [0i32]);
    }

    /// Per route `i < header[0] · k`: `rank[i] = atomic_add(counts[idx[i]], 1)` (the route's place among its
    /// expert's routes; any order). Grid `(ceil(len(idx) / CH))`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_rank<const CH: i32>(
        rank: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        counts: &Tensor<i32, { [-1] }>,
        header: &Tensor<i32, { [-1] }>,
        k: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let hp: Partition<i32, { [1] }> = header.partition(const_shape![1]);
        let lim: i32 = scalar_i32(&hp, 0i32) * k;
        let base: i32 = pid.0 * CH;
        let lane: Tile<i32, { [CH] }> = iota(const_shape![CH]);
        let i: Tile<i32, { [CH] }> = lane + broadcast_scalar(base, const_shape![CH]);
        let valid: Tile<bool, { [CH] }> = cmpi(i, broadcast_scalar(lim, const_shape![CH]), predicate::LessThan);
        let e: Tile<i32, { [CH] }> = idx.partition(const_shape![CH]).load([pid.0]);
        let zero: Tile<i32, { [CH] }> = constant(0i32, const_shape![CH]);
        let e: Tile<i32, { [CH] }> = select(valid, e, zero);
        let c0: PointerTile<*mut i32, { [] }> = pointer_to_tile(cast_mut(counts.as_ptr()));
        let c1: PointerTile<*mut i32, { [1] }> = c0.reshape(const_shape![1]);
        let cb: PointerTile<*mut i32, { [CH] }> = c1.broadcast(const_shape![CH]);
        let cp: PointerTile<*mut i32, { [CH] }> = cb.offset_tile(e);
        let ones: Tile<i32, { [CH] }> = constant(1i32, const_shape![CH]);
        let (old, _t): (Tile<i32, { [CH] }>, Token) = unsafe {
            atomic_rmw_tko(cp, ones, atomic::Add, ordering::Relaxed, scope::Device, Some(valid), None::<Token>)
        };
        let mut rp = unsafe { rank.partition_full_mut(const_shape![CH]) };
        rp.store(old, [pid.0]);
    }

    /// One tile block: from `counts [E]`, the grouped row offsets `off [E]` (each expert's rows padded to a
    /// multiple of `bm`, experts in order), `cnt [E]` (a copy of the counts), `ntiles [1]` and `tile_expert`
    /// (`chunks · TC` entries: the expert of each `bm`-row tile, -1 past `ntiles`). Generics: `E, TC`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_offsets<const NE: i32, const TC: i32>(
        off: &Tensor<i32, { [-1] }>,
        cnt: &Tensor<i32, { [-1] }>,
        ntiles: &Tensor<i32, { [-1] }>,
        tile_expert: &Tensor<i32, { [-1] }>,
        counts: &Tensor<i32, { [-1] }>,
        bm: i32,
        chunks: i32,
    ) {
        let c: Tile<i32, { [NE] }> = counts.partition(const_shape![NE]).load([0i32]);
        let bmt: Tile<i32, { [NE] }> = broadcast_scalar(bm, const_shape![NE]);
        let one: Tile<i32, { [NE] }> = constant(1i32, const_shape![NE]);
        let c1: Tile<i32, { [NE] }> = c + bmt;
        let c2: Tile<i32, { [NE] }> = c1 - one;
        let tiles_e: Tile<i32, { [NE] }> = c2 / bmt;
        let tend: Tile<i32, { [NE] }> = scan_sum(tiles_e, 0i32, reverse::Forward, 0i32);
        let tstart: Tile<i32, { [NE] }> = tend - tiles_e;
        let mut po = unsafe { off.partition_full_mut(const_shape![NE]) };
        let offs: Tile<i32, { [NE] }> = tstart * bmt;
        po.store(offs, [0i32]);
        let mut pc = unsafe { cnt.partition_full_mut(const_shape![NE]) };
        pc.store(c, [0i32]);
        let te2: Tile<i32, { [1, NE] }> = tiles_e.reshape(const_shape![1, NE]);
        let tot: Tile<i32, { [1] }> = reduce_sum(te2, 1i32);
        let tot0: Tile<i32, { [] }> = tot.reshape(const_shape![]);
        let total: i32 = tile_to_scalar(tot0);
        let mut pn = unsafe { ntiles.partition_full_mut(const_shape![1]) };
        pn.store(tot, [0i32]);
        let tend2: Tile<i32, { [1, NE] }> = tend.reshape(const_shape![1, NE]);
        let te: Tile<i32, { [TC, NE] }> = tend2.broadcast(const_shape![TC, NE]);
        let ones: Tile<i32, { [TC, NE] }> = constant(1i32, const_shape![TC, NE]);
        let zeros: Tile<i32, { [TC, NE] }> = constant(0i32, const_shape![TC, NE]);
        let lane: Tile<i32, { [TC] }> = iota(const_shape![TC]);
        let none: Tile<i32, { [TC] }> = constant(-1i32, const_shape![TC]);
        let mut pt = unsafe { tile_expert.partition_full_mut(const_shape![TC]) };
        for ch in 0i32..chunks {
            let base: i32 = ch * TC;
            let bt: Tile<i32, { [TC] }> = base.broadcast(const_shape![TC]);
            let t: Tile<i32, { [TC] }> = lane + bt;
            let t2: Tile<i32, { [TC, 1] }> = t.reshape(const_shape![TC, 1]);
            let tt: Tile<i32, { [TC, NE] }> = t2.broadcast(const_shape![TC, NE]);
            // Expert of tile t: the number of experts whose tiles end at or before t.
            let le: Tile<bool, { [TC, NE] }> = cmpi(te, tt, predicate::LessThanOrEqual);
            let n: Tile<i32, { [TC, NE] }> = select(le, ones, zeros);
            let ex: Tile<i32, { [TC] }> = reduce_sum(n, 1i32);
            let tot_t: Tile<i32, { [TC] }> = total.broadcast(const_shape![TC]);
            let live: Tile<bool, { [TC] }> = cmpi(t, tot_t, predicate::LessThan);
            let v: Tile<i32, { [TC] }> = select(live, ex, none);
            pt.store(v, [ch]);
        }
    }

    /// Per route `i < header[0] · k`: grouped row `r = off[idx[i]] + rank[i]`; `inv[i] = r`, `perm[r] = i / k`.
    /// Grid `(ceil(len(idx) / CH))`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_scatter<const CH: i32>(
        inv: &Tensor<i32, { [-1] }>,
        perm: &Tensor<i32, { [-1] }>,
        idx: &Tensor<i32, { [-1] }>,
        rank: &Tensor<i32, { [-1] }>,
        off: &Tensor<i32, { [-1] }>,
        header: &Tensor<i32, { [-1] }>,
        k: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let hp: Partition<i32, { [1] }> = header.partition(const_shape![1]);
        let lim: i32 = scalar_i32(&hp, 0i32) * k;
        let base: i32 = pid.0 * CH;
        let lane: Tile<i32, { [CH] }> = iota(const_shape![CH]);
        let i: Tile<i32, { [CH] }> = lane + broadcast_scalar(base, const_shape![CH]);
        let valid: Tile<bool, { [CH] }> = cmpi(i, broadcast_scalar(lim, const_shape![CH]), predicate::LessThan);
        let zero: Tile<i32, { [CH] }> = constant(0i32, const_shape![CH]);
        let e: Tile<i32, { [CH] }> = idx.partition(const_shape![CH]).load([pid.0]);
        let e: Tile<i32, { [CH] }> = select(valid, e, zero);
        let rk: Tile<i32, { [CH] }> = rank.partition(const_shape![CH]).load([pid.0]);
        let o0: PointerTile<*mut i32, { [] }> = pointer_to_tile(cast_mut(off.as_ptr()));
        let o1: PointerTile<*mut i32, { [1] }> = o0.reshape(const_shape![1]);
        let ob: PointerTile<*mut i32, { [CH] }> = o1.broadcast(const_shape![CH]);
        let op: PointerTile<*mut i32, { [CH] }> = ob.offset_tile(e);
        let (o, _t): (Tile<i32, { [CH] }>, Token) = unsafe {
            load_ptr_tko(op, ordering::Weak, None::<scope::TileBlock>, Some(valid), Some(0i32), None::<Token>, Latency::<1>)
        };
        let r: Tile<i32, { [CH] }> = o + rk;
        let r: Tile<i32, { [CH] }> = select(valid, r, zero);
        let mut pi = unsafe { inv.partition_full_mut(const_shape![CH]) };
        pi.store(r, [pid.0]);
        let kt: Tile<i32, { [CH] }> = broadcast_scalar(k, const_shape![CH]);
        let tok: Tile<i32, { [CH] }> = i / kt;
        let p0: PointerTile<*mut i32, { [] }> = pointer_to_tile(cast_mut(perm.as_ptr()));
        let p1: PointerTile<*mut i32, { [1] }> = p0.reshape(const_shape![1]);
        let pb: PointerTile<*mut i32, { [CH] }> = p1.broadcast(const_shape![CH]);
        let pp: PointerTile<*mut i32, { [CH] }> = pb.offset_tile(r);
        let _s: Token = unsafe {
            store_ptr_tko(pp, tok, ordering::Weak, None::<scope::TileBlock>, Some(valid), None::<Token>, Latency::<1>)
        };
    }

    /// `q, s = quantize(x)` of `R × C` bf16 values per tile block under one input scale. Grid `(ceil(T / R), K / C)`.
    /// Generics: `R, C, C/2, C/16`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_quant_rows<const R: i32, const C: i32, const CP: i32, const G: i32, const DQ: i32>(
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        dq: &Tensor<bf16, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        igs: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tx: Tile<bf16, { [R, C] }> = x.partition(const_shape![R, C]).load([pid.0, pid.1]);
        let xf: Tile<f32, { [R, C] }> = convert_tile(tx);
        let (qt, st) = quant_tile::<R, C, G>(xf, igs);
        if DQ == 1i32 {
            let d: Tile<bf16, { [R, C] }> = dequant_tile::<R, C, G>(qt, st, igs);
            let mut pd = unsafe { dq.partition_full_mut(const_shape![R, C]) };
            pd.store(d, [pid.0, pid.1]);
        } else {
            let mut pq = unsafe { q.partition_full_mut(const_shape![R, CP]) };
            pq.store(qt.pack(const_shape![R, CP]), [pid.0, pid.1]);
            let mut ps = unsafe { s.partition_full_mut(const_shape![R, G]) };
            ps.store(st, [pid.0, pid.1]);
        }
    }

    /// Grouped row `r` (one per tile block): `out[r] = x[perm[r]]` if it is a real route (bf16 copy). Grid
    /// `(rows)`. Generics: `NP, BM`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_gather_bf16<const NP: i32, const BM: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        perm: &Tensor<i32, { [-1] }>,
        tile_expert: &Tensor<i32, { [-1] }>,
        off: &Tensor<i32, { [-1] }>,
        cnt: &Tensor<i32, { [-1] }>,
            ntiles: &Tensor<i32, { [-1] }>,
        num_blocks: i32,
    ) {
        let tep: Partition<i32, { [1] }> = tile_expert.partition(const_shape![1]);
        let ntp: Partition<i32, { [1] }> = ntiles.partition(const_shape![1]);
        let total: i32 = scalar_i32(&ntp, 0i32) * BM;
        let mut r: i32 = get_tile_block_id().0;
        while r < total {
        let e: i32 = scalar_i32(&tep, r / BM);
        if e >= 0i32 {
            let offp: Partition<i32, { [1] }> = off.partition(const_shape![1]);
            let cntp: Partition<i32, { [1] }> = cnt.partition(const_shape![1]);
            let local: i32 = r - scalar_i32(&offp, e);
            if local < scalar_i32(&cntp, e) {
                let pp: Partition<i32, { [1] }> = perm.partition(const_shape![1]);
                let src: i32 = scalar_i32(&pp, r);
                let tx: Tile<bf16, { [1, NP] }> = x.partition(const_shape![1, NP]).load([src, 0i32]);
                let mut po = unsafe { out.partition_full_mut(const_shape![1, NP]) };
                po.store(tx, [r, 0i32]);
            }
        }
        r = r + num_blocks;
        }
    }

    /// Grouped row `r` (one per tile block): if it is a real route of expert `e`, `q[r], s[r] =
    /// quantize(x[perm[r]], igs[e])`. Grid `(rows)`. Generics: `NP, NP/2, NP/16, BM`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_gather_quant<const NP: i32, const NPP: i32, const G: i32, const BM: i32>(
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        perm: &Tensor<i32, { [-1] }>,
        tile_expert: &Tensor<i32, { [-1] }>,
        off: &Tensor<i32, { [-1] }>,
        cnt: &Tensor<i32, { [-1] }>,
        igs: &Tensor<f32, { [-1] }>,
            ntiles: &Tensor<i32, { [-1] }>,
        num_blocks: i32,
    ) {
        let tep: Partition<i32, { [1] }> = tile_expert.partition(const_shape![1]);
        let ntp: Partition<i32, { [1] }> = ntiles.partition(const_shape![1]);
        let total: i32 = scalar_i32(&ntp, 0i32) * BM;
        let mut r: i32 = get_tile_block_id().0;
        while r < total {
        let e: i32 = scalar_i32(&tep, r / BM);
        if e >= 0i32 {
            let offp: Partition<i32, { [1] }> = off.partition(const_shape![1]);
            let cntp: Partition<i32, { [1] }> = cnt.partition(const_shape![1]);
            let local: i32 = r - scalar_i32(&offp, e);
            if local < scalar_i32(&cntp, e) {
                let pp: Partition<i32, { [1] }> = perm.partition(const_shape![1]);
                let src: i32 = scalar_i32(&pp, r);
                let ip: Partition<f32, { [1] }> = igs.partition(const_shape![1]);
                let a: f32 = scalar_f32(&ip, e);
                let tx: Tile<bf16, { [1, NP] }> = x.partition(const_shape![1, NP]).load([src, 0i32]);
                let xf: Tile<f32, { [1, NP] }> = convert_tile(tx);
                let (qt, st) = quant_tile::<1, NP, G>(xf, a);
                let mut pq = unsafe { q.partition_full_mut(const_shape![1, NPP]) };
                pq.store(qt.pack(const_shape![1, NPP]), [r, 0i32]);
                let mut ps = unsafe { s.partition_full_mut(const_shape![1, G]) };
                ps.store(st, [r, 0i32]);
            }
        }
        r = r + num_blocks;
        }
    }

    /// Grouped block-scaled FP4 GEMM: for each live `BM`-row tile `m` (expert `e = tile_expert[m]`) and output
    /// column tile `n`: `z[m, n] = bf16(acc · alpha)`, `acc = Σ_k x[m, k] · w[e·N + n, k]` (FP4 MMA, fp32), `alpha =
    /// alpha_lo[e]` for column tiles `< split_tile`, else `alpha_hi[e]` (G0's `Raw` kernel per expert). A persistent
    /// loop over `ntiles[0] · num_bid_n` tiles, N fastest. Generics: `BM, BN, BK, BK/2, BK/16`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_gemm_fp4<const BM: i32, const BN: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        z: &Tensor<bf16, { [-1, -1] }>,
        x: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        x_scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w_scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        tile_expert: &Tensor<i32, { [-1] }>,
        ntiles: &Tensor<i32, { [-1] }>,
        alpha_lo: &Tensor<f32, { [-1] }>,
        alpha_hi: &Tensor<f32, { [-1] }>,
        split_tile: i32,
        num_bid_n: i32,
        num_blocks: i32,
    ) {
        let part_x = x.partition(const_shape![BM, BKP]);
        let part_w = w.partition(const_shape![BN, BKP]);
        let part_xs = x_scales.partition(const_shape![BM, BKS]);
        let part_ws = w_scales.partition(const_shape![BN, BKS]);
        let mut part_z = unsafe { z.partition_full_mut(const_shape![BM, BN]) };
        let tep: Partition<i32, { [1] }> = tile_expert.partition(const_shape![1]);
        let ntp: Partition<i32, { [1] }> = ntiles.partition(const_shape![1]);
        let alp: Partition<f32, { [1] }> = alpha_lo.partition(const_shape![1]);
        let ahp: Partition<f32, { [1] }> = alpha_hi.partition(const_shape![1]);
        let total: i32 = scalar_i32(&ntp, 0i32) * num_bid_n;
        let nk: i32 = num_tiles(&part_x, 1);
        let mut tile_id: i32 = get_tile_block_id().0;
        while tile_id < total {
            let bid_m: i32 = tile_id / num_bid_n;
            let bid_n: i32 = tile_id % num_bid_n;
            let e: i32 = scalar_i32(&tep, bid_m);
            let wn: i32 = e * num_bid_n + bid_n;
            let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
            for k in 0i32..nk {
                let tx = part_x.load([bid_m, k]).unpack(const_shape![BM, BK]);
                let tw = part_w.load([wn, k]).unpack(const_shape![BN, BK]).transpose();
                let txs = part_xs.load([bid_m, k]);
                let tws = part_ws.load([wn, k]).transpose();
                acc = mmaf_scaled(tx, tw, acc, txs, tws);
            }
            let a: f32 = if bid_n < split_tile { scalar_f32(&alp, e) } else { scalar_f32(&ahp, e) };
            let out: Tile<bf16, { [BM, BN] }> = convert_tile(acc * broadcast_scalar(a, const_shape![BM, BN]));
            part_z.store(out, [bid_m, bid_n]);
            tile_id = tile_id + num_blocks;
        }
    }

    /// Grouped bf16 GEMM: `z[m, n] = bf16(Σ_k x[m, k] · w[e·N + n, k])` (bf16 MMA, fp32 accumulation) with `x` in
    /// the grouped row layout (`GATHER = 0`) or token-major and gathered through `perm` (`GATHER = 1`; rows past
    /// their expert's count read zeros). The QDQ reference's product when `x` and `w` hold its bf16-rounded
    /// dequantized operands. Schedule as [`g4_moe_gemm_fp4`]. Generics: `BM, BN, BK, GATHER`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_gemm_bf16<const BM: i32, const BN: i32, const BK: i32, const GATHER: i32>(
        z: &Tensor<bf16, { [-1, -1] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        w: &Tensor<bf16, { [-1, -1] }>,
        perm: &Tensor<i32, { [-1] }>,
        off: &Tensor<i32, { [-1] }>,
        cnt: &Tensor<i32, { [-1] }>,
        tile_expert: &Tensor<i32, { [-1] }>,
        ntiles: &Tensor<i32, { [-1] }>,
        kdim: i32,
        num_bid_n: i32,
        num_blocks: i32,
    ) {
        let part_x = x.partition(const_shape![BM, BK]);
        let part_w = w.partition(const_shape![BN, BK]);
        let mut part_z = unsafe { z.partition_full_mut(const_shape![BM, BN]) };
        let tep: Partition<i32, { [1] }> = tile_expert.partition(const_shape![1]);
        let ntp: Partition<i32, { [1] }> = ntiles.partition(const_shape![1]);
        let offp: Partition<i32, { [1] }> = off.partition(const_shape![1]);
        let cntp: Partition<i32, { [1] }> = cnt.partition(const_shape![1]);
        let permp: Partition<i32, { [BM] }> = perm.partition(const_shape![BM]);
        let total: i32 = scalar_i32(&ntp, 0i32) * num_bid_n;
        let nk: i32 = kdim / BK;
        let lane: Tile<i32, { [BM] }> = iota(const_shape![BM]);
        let lane2: Tile<i32, { [BM, 1] }> = lane.reshape(const_shape![BM, 1]);
        let col: Tile<i32, { [BK] }> = iota(const_shape![BK]);
        let col2: Tile<i32, { [1, BK] }> = col.reshape(const_shape![1, BK]);
        let colb: Tile<i32, { [BM, BK] }> = col2.broadcast(const_shape![BM, BK]);
        let x0: PointerTile<*const bf16, { [] }> = pointer_to_tile(x.as_ptr());
        let x1: PointerTile<*const bf16, { [1, 1] }> = x0.reshape(const_shape![1, 1]);
        let xb: PointerTile<*const bf16, { [BM, BK] }> = x1.broadcast(const_shape![BM, BK]);
        let mut tile_id: i32 = get_tile_block_id().0;
        while tile_id < total {
            let bid_m: i32 = tile_id / num_bid_n;
            let bid_n: i32 = tile_id % num_bid_n;
            let e: i32 = scalar_i32(&tep, bid_m);
            let wn: i32 = e * num_bid_n + bid_n;
            let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
            if GATHER == 1i32 {
                let local0: i32 = bid_m * BM - scalar_i32(&offp, e);
                let lim: i32 = scalar_i32(&cntp, e) - local0;
                let limt: Tile<i32, { [BM, 1] }> = lim.broadcast(const_shape![BM, 1]);
                let valid: Tile<bool, { [BM, 1] }> = cmpi(lane2, limt, predicate::LessThan);
                let toks: Tile<i32, { [BM] }> = permp.load([bid_m]);
                let toks2: Tile<i32, { [BM, 1] }> = toks.reshape(const_shape![BM, 1]);
                let zero1: Tile<i32, { [BM, 1] }> = constant(0i32, const_shape![BM, 1]);
                let safe: Tile<i32, { [BM, 1] }> = select(valid, toks2, zero1);
                let rowo: Tile<i32, { [BM, 1] }> = safe * kdim.broadcast(const_shape![BM, 1]);
                let rows: Tile<i32, { [BM, BK] }> = rowo.broadcast(const_shape![BM, BK]);
                let mask: Tile<bool, { [BM, BK] }> = valid.broadcast(const_shape![BM, BK]);
                for k in 0i32..nk {
                    let c0: i32 = k * BK;
                    let offs: Tile<i32, { [BM, BK] }> = rows + colb + c0.broadcast(const_shape![BM, BK]);
                    let xp: PointerTile<*const bf16, { [BM, BK] }> = xb.offset_tile(offs);
                    let (tx, _t1): (Tile<bf16, { [BM, BK] }>, Token) = unsafe {
                        load_ptr_tko(xp, ordering::Weak, None::<scope::TileBlock>, Some(mask), None::<bf16>,
                                     None::<Token>, Latency::<1>)
                    };
                    let tw: Tile<bf16, { [BN, BK] }> = part_w.load([wn, k]);
                    acc = mmaf(tx, tw.transpose(), acc);
                }
            } else {
                for k in 0i32..nk {
                    let tx: Tile<bf16, { [BM, BK] }> = part_x.load([bid_m, k]);
                    let tw: Tile<bf16, { [BN, BK] }> = part_w.load([wn, k]);
                    acc = mmaf(tx, tw.transpose(), acc);
                }
            }
            let out: Tile<bf16, { [BM, BN] }> = convert_tile(acc);
            part_z.store(out, [bid_m, bid_n]);
            tile_id = tile_id + num_blocks;
        }
    }

    /// Grouped row `r` (one per tile block): copy token `perm[r]`'s quantized row and scales (`tq [T, KP]`,
    /// `ts [T, KS]`) to row `r` of `q`, `s` if it is a real route. Generics: `NPP` (≥ KP, a power of two), `NS`, `BM`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_gather_q<const NPP: i32, const NS: i32, const BM: i32>(
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        tq: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        ts: &Tensor<f8e4m3fn, { [-1, -1] }>,
        perm: &Tensor<i32, { [-1] }>,
        tile_expert: &Tensor<i32, { [-1] }>,
        off: &Tensor<i32, { [-1] }>,
        cnt: &Tensor<i32, { [-1] }>,
            ntiles: &Tensor<i32, { [-1] }>,
        num_blocks: i32,
    ) {
        let tep: Partition<i32, { [1] }> = tile_expert.partition(const_shape![1]);
        let ntp: Partition<i32, { [1] }> = ntiles.partition(const_shape![1]);
        let total: i32 = scalar_i32(&ntp, 0i32) * BM;
        let mut r: i32 = get_tile_block_id().0;
        while r < total {
        let e: i32 = scalar_i32(&tep, r / BM);
        if e >= 0i32 {
            let offp: Partition<i32, { [1] }> = off.partition(const_shape![1]);
            let cntp: Partition<i32, { [1] }> = cnt.partition(const_shape![1]);
            let local: i32 = r - scalar_i32(&offp, e);
            if local < scalar_i32(&cntp, e) {
                let pp: Partition<i32, { [1] }> = perm.partition(const_shape![1]);
                let src: i32 = scalar_i32(&pp, r);
                let tqt: Tile<f4e2m1fnx2, { [1, NPP] }> = tq.partition(const_shape![1, NPP]).load([src, 0i32]);
                let tst: Tile<f8e4m3fn, { [1, NS] }> = ts.partition(const_shape![1, NS]).load([src, 0i32]);
                let mut pq = unsafe { q.partition_full_mut(const_shape![1, NPP]) };
                pq.store(tqt, [r, 0i32]);
                let mut ps = unsafe { s.partition_full_mut(const_shape![1, NS]) };
                ps.store(tst, [r, 0i32]);
            }
        }
        r = r + num_blocks;
        }
    }

    /// Grouped GEMM with the QDQ reference's operands: the activation tile dequantized with its expert's input
    /// scale (`x_gs[e]`) and the weight tile with its expert's weight scale (`w_gs_lo[e]` / `w_gs_hi[e]` by column
    /// tile), each rounded to bf16 as compressed-tensors' `_dequantize` does, then a bf16 MMA with fp32 accumulation;
    /// `z = bf16(acc)`. Schedule as [`g4_moe_gemm_fp4`]. Generics: `BM, BN, BK, BK/2, BK/16`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_gemm_qdq<const BM: i32, const BN: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        z: &Tensor<bf16, { [-1, -1] }>,
        x: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        x_scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w_scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        tile_expert: &Tensor<i32, { [-1] }>,
        ntiles: &Tensor<i32, { [-1] }>,
        x_gs: &Tensor<f32, { [-1] }>,
        w_gs_lo: &Tensor<f32, { [-1] }>,
        w_gs_hi: &Tensor<f32, { [-1] }>,
        split_tile: i32,
        num_bid_n: i32,
        num_blocks: i32,
    ) {
        let part_x = x.partition(const_shape![BM, BKP]);
        let part_w = w.partition(const_shape![BN, BKP]);
        let part_xs = x_scales.partition(const_shape![BM, BKS]);
        let part_ws = w_scales.partition(const_shape![BN, BKS]);
        let mut part_z = unsafe { z.partition_full_mut(const_shape![BM, BN]) };
        let tep: Partition<i32, { [1] }> = tile_expert.partition(const_shape![1]);
        let ntp: Partition<i32, { [1] }> = ntiles.partition(const_shape![1]);
        let xgp: Partition<f32, { [1] }> = x_gs.partition(const_shape![1]);
        let wlp: Partition<f32, { [1] }> = w_gs_lo.partition(const_shape![1]);
        let whp: Partition<f32, { [1] }> = w_gs_hi.partition(const_shape![1]);
        let total: i32 = scalar_i32(&ntp, 0i32) * num_bid_n;
        let nk: i32 = num_tiles(&part_x, 1);
        let mut tile_id: i32 = get_tile_block_id().0;
        while tile_id < total {
            let bid_m: i32 = tile_id / num_bid_n;
            let bid_n: i32 = tile_id % num_bid_n;
            let e: i32 = scalar_i32(&tep, bid_m);
            let wn: i32 = e * num_bid_n + bid_n;
            let xg: f32 = scalar_f32(&xgp, e);
            let wg: f32 = if bid_n < split_tile { scalar_f32(&wlp, e) } else { scalar_f32(&whp, e) };
            let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
            for k in 0i32..nk {
                let tx: Tile<f4e2m1fn, { [BM, BK] }> = part_x.load([bid_m, k]).unpack(const_shape![BM, BK]);
                let txs: Tile<f8e4m3fn, { [BM, BKS] }> = part_xs.load([bid_m, k]);
                let xb: Tile<bf16, { [BM, BK] }> = dequant_tile::<BM, BK, BKS>(tx, txs, xg);
                let tw: Tile<f4e2m1fn, { [BN, BK] }> = part_w.load([wn, k]).unpack(const_shape![BN, BK]);
                let tws: Tile<f8e4m3fn, { [BN, BKS] }> = part_ws.load([wn, k]);
                let wb: Tile<bf16, { [BN, BK] }> = dequant_tile::<BN, BK, BKS>(tw, tws, wg);
                acc = mmaf(xb, wb.transpose(), acc);
            }
            let out: Tile<bf16, { [BM, BN] }> = convert_tile(acc);
            part_z.store(out, [bid_m, bid_n]);
            tile_id = tile_id + num_blocks;
        }
    }

    /// `RB` grouped rows × `B` columns per tile block (`RB` divides the GEMM's `BM`, so the rows share an expert):
    /// `o = bf16(bf16(gelu_tanh(g)) · u)` (`g = gu[r, c]`, `u = gu[r, I + c]`; torch's tanh GELU in fp32), quantized
    /// to NVFP4 under the expert's down input scale `igs[e]`. Tiles of padding experts (`tile_expert < 0`) are
    /// skipped. Grid `(rows / RB, I / B)`. Generics: `RB, B, B/2, B/16, BM`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_gelu_quant<
        const RB: i32,
        const B: i32,
        const BP: i32,
        const G: i32,
        const BM: i32,
        const DQ: i32,
    >(
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        dq: &Tensor<bf16, { [-1, -1] }>,
        gu: &Tensor<bf16, { [-1, -1] }>,
        tile_expert: &Tensor<i32, { [-1] }>,
        igs: &Tensor<f32, { [-1] }>,
        inter: i32,
            ntiles: &Tensor<i32, { [-1] }>,
        num_blocks: i32,
    ) {
        let tep: Partition<i32, { [1] }> = tile_expert.partition(const_shape![1]);
        let ntp: Partition<i32, { [1] }> = ntiles.partition(const_shape![1]);
        let nj: i32 = inter / B;
        let total: i32 = scalar_i32(&ntp, 0i32) * (BM / RB) * nj;
        let mut unit: i32 = get_tile_block_id().0;
        while unit < total {
        let rb: i32 = unit / nj;
        let cb: i32 = unit % nj;
        let e: i32 = scalar_i32(&tep, (rb * RB) / BM);
        if e >= 0i32 {
            let ip: Partition<f32, { [1] }> = igs.partition(const_shape![1]);
            let a: f32 = scalar_f32(&ip, e);
            let part: Partition<bf16, { [RB, B] }> = gu.partition(const_shape![RB, B]);
            let tg: Tile<bf16, { [RB, B] }> = part.load([rb, cb]);
            let tu: Tile<bf16, { [RB, B] }> = part.load([rb, cb + inter / B]);
            let g: Tile<f32, { [RB, B] }> = convert_tile(tg);
            let u: Tile<f32, { [RB, B] }> = convert_tile(tu);
            let x3: Tile<f32, { [RB, B] }> = g * g * g;
            let kappa: Tile<f32, { [RB, B] }> = constant(0.044715f32, const_shape![RB, B]);
            let beta: Tile<f32, { [RB, B] }> = constant(0.7978845608028654f32, const_shape![RB, B]);
            let half: Tile<f32, { [RB, B] }> = constant(0.5f32, const_shape![RB, B]);
            let one: Tile<f32, { [RB, B] }> = constant(1.0f32, const_shape![RB, B]);
            let kx3: Tile<f32, { [RB, B] }> = kappa * x3;
            let gk: Tile<f32, { [RB, B] }> = g + kx3;
            let inner: Tile<f32, { [RB, B] }> = beta * gk;
            let th: Tile<f32, { [RB, B] }> = tanh(inner);
            let opt: Tile<f32, { [RB, B] }> = one + th;
            let hg: Tile<f32, { [RB, B] }> = half * g;
            let ge: Tile<f32, { [RB, B] }> = hg * opt;
            let geb: Tile<bf16, { [RB, B] }> = convert_tile(ge);
            let gef: Tile<f32, { [RB, B] }> = convert_tile(geb);
            let gu_f: Tile<f32, { [RB, B] }> = gef * u;
            let o: Tile<bf16, { [RB, B] }> = convert_tile(gu_f);
            let of: Tile<f32, { [RB, B] }> = convert_tile(o);
            let (qt, st) = quant_tile::<RB, B, G>(of, a);
            if DQ == 1i32 {
                // (`dequant_tile` inlined: the cuTile compiler mis-infers its generics from `quant_tile`'s result
                // here.)
                let ef: Tile<f32, { [RB, B] }> = convert_tile(qt);
                let sf: Tile<f32, { [RB, G] }> = convert_tile(st);
                let gst: Tile<f32, { [RB, G] }> = broadcast_scalar(a, const_shape![RB, G]);
                let eff: Tile<f32, { [RB, G] }> = divf(sf, gst, rounding::NearestEven, ftz::Disabled);
                let eff3: Tile<f32, { [RB, G, 1] }> = eff.reshape(const_shape![RB, G, 1]);
                let effb: Tile<f32, { [RB, G, 16] }> = eff3.broadcast(const_shape![RB, G, 16]);
                let ef3: Tile<f32, { [RB, G, 16] }> = ef.reshape(const_shape![RB, G, 16]);
                let y: Tile<f32, { [RB, G, 16] }> = mulf(ef3, effb, rounding::NearestEven, ftz::Disabled);
                let y2: Tile<f32, { [RB, B] }> = y.reshape(const_shape![RB, B]);
                let d: Tile<bf16, { [RB, B] }> = ftof(y2, rounding::NearestEven);
                let mut pd = unsafe { dq.partition_full_mut(const_shape![RB, B]) };
                pd.store(d, [rb, cb]);
            }
            if DQ == 0i32 {
                let mut pq = unsafe { q.partition_full_mut(const_shape![RB, BP]) };
                pq.store(qt.pack(const_shape![RB, BP]), [rb, cb]);
                let mut ps = unsafe { s.partition_full_mut(const_shape![RB, G]) };
                ps.store(st, [rb, cb]);
            }
        }
        unit = unit + num_blocks;
        }
    }

    /// The dense MLP's `bf16(bf16(gelu_tanh(g)) · u)` → NVFP4 under one input scale, `RB` rows × `B` columns per
    /// tile block (G0's `g4_gelu_mul_nvfp4` took one row per tile block; same arithmetic). Grid `(ceil(T / RB),
    /// I / B)`. Generics: `RB, B, B/2, B/16`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_gelu_quant_rows<const RB: i32, const B: i32, const BP: i32, const G: i32>(
        q: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        gu: &Tensor<bf16, { [-1, -1] }>,
        inter: i32,
        igs: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let part: Partition<bf16, { [RB, B] }> = gu.partition(const_shape![RB, B]);
        let tg: Tile<bf16, { [RB, B] }> = part.load([pid.0, pid.1]);
        let tu: Tile<bf16, { [RB, B] }> = part.load([pid.0, pid.1 + inter / B]);
        let g: Tile<f32, { [RB, B] }> = convert_tile(tg);
        let u: Tile<f32, { [RB, B] }> = convert_tile(tu);
        let x3: Tile<f32, { [RB, B] }> = g * g * g;
        let kappa: Tile<f32, { [RB, B] }> = constant(0.044715f32, const_shape![RB, B]);
        let beta: Tile<f32, { [RB, B] }> = constant(0.7978845608028654f32, const_shape![RB, B]);
        let half: Tile<f32, { [RB, B] }> = constant(0.5f32, const_shape![RB, B]);
        let one: Tile<f32, { [RB, B] }> = constant(1.0f32, const_shape![RB, B]);
        let kx3: Tile<f32, { [RB, B] }> = kappa * x3;
        let gk: Tile<f32, { [RB, B] }> = g + kx3;
        let inner: Tile<f32, { [RB, B] }> = beta * gk;
        let th: Tile<f32, { [RB, B] }> = tanh(inner);
        let opt: Tile<f32, { [RB, B] }> = one + th;
        let hg: Tile<f32, { [RB, B] }> = half * g;
        let ge: Tile<f32, { [RB, B] }> = hg * opt;
        let geb: Tile<bf16, { [RB, B] }> = convert_tile(ge);
        let gef: Tile<f32, { [RB, B] }> = convert_tile(geb);
        let gu_f: Tile<f32, { [RB, B] }> = gef * u;
        let o: Tile<bf16, { [RB, B] }> = convert_tile(gu_f);
        let of: Tile<f32, { [RB, B] }> = convert_tile(o);
        let (qt, st) = quant_tile::<RB, B, G>(of, igs);
        let mut pq = unsafe { q.partition_full_mut(const_shape![RB, BP]) };
        pq.store(qt.pack(const_shape![RB, BP]), [pid.0, pid.1]);
        let mut ps = unsafe { s.partition_full_mut(const_shape![RB, G]) };
        ps.store(st, [pid.0, pid.1]);
    }

    /// `out[t] = bf16(Σ_{j<K} f32(y[inv[t·K + j]]) · w[t·K + j])` for the real tokens `t < header[0]`, the sum in
    /// fp32 in `j` (top-k) order (transformers' `grouped_mm_experts_forward`). Other rows are left as they are.
    /// Grid `(T)`. Generics: `NP, K`.
    #[cutile::entry(unchecked_accesses = true)]
    pub unsafe fn g4_moe_combine<const NP: i32, const K: i32>(
        out: &Tensor<bf16, { [-1, -1] }>,
        y: &Tensor<bf16, { [-1, -1] }>,
        inv: &Tensor<i32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        header: &Tensor<i32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let hp: Partition<i32, { [1] }> = header.partition(const_shape![1]);
        if pid.0 < scalar_i32(&hp, 0i32) {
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
    }
}

/// Tiles of the grouped GEMMs (one configuration per projection shape, fixed for every batch: a row's bits do not
/// depend on the batch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeGemmTiles {
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
}

impl MoeGemmTiles {
    fn generics(&self) -> Vec<String> {
        [self.bm, self.bn, self.bk, self.bk / 2, self.bk / 16].iter().map(|v| v.to_string()).collect()
    }
}

fn rows_cols<T: cuda_core::DType>(t: &Tensor<T>) -> Result<(usize, usize)> {
    let s = t.shape();
    ensure!(s.len() == 2, "expected a rank-2 tensor, got {s:?}");
    Ok((s[0] as usize, s[1] as usize))
}

pub fn fill_i32<'a>(out: &'a Tensor<i32>, v: i32) -> Result<impl GraphNode + 'a> {
    let n = out.shape()[0] as usize;
    Ok(unsafe { moe_kernels::g4_fill_i32(out, v) }
        .generics(vec![ROUTE_CHUNK.to_string()])
        .grid((n.div_ceil(ROUTE_CHUNK).max(1) as u32, 1, 1)))
}

/// `out[0]` = the real tokens of the chunk `[c0, c0 + c)` ([`moe_kernels::g4_moe_chunk_header`]).
pub fn moe_chunk_header<'a>(out: &'a Tensor<i32>, header: &'a Tensor<i32>, c0: usize, c: usize)
    -> Result<impl GraphNode + 'a> {
    ensure!(out.shape()[0] >= 1 && c0 < i32::MAX as usize && c < i32::MAX as usize, "chunk header [{c0}, +{c})");
    Ok(unsafe { moe_kernels::g4_moe_chunk_header(out, header, c0 as i32, c as i32) }.grid((1, 1, 1)))
}

/// `counts` must hold `E` zeroed counters (every `idx` value of a real route is `< E`; not checked on the device).
pub fn moe_rank<'a>(rank: &'a Tensor<i32>, idx: &'a Tensor<i32>, counts: &'a Tensor<i32>, header: &'a Tensor<i32>,
                           k: usize) -> Result<impl GraphNode + 'a> {
    let n = idx.shape()[0] as usize;
    ensure!(rank.shape()[0] as usize >= n, "rank {:?} for {n} routes", rank.shape());
    Ok(unsafe { moe_kernels::g4_moe_rank(rank, idx, counts, header, k as i32) }
        .generics(vec![ROUTE_CHUNK.to_string()])
        .grid((n.div_ceil(ROUTE_CHUNK).max(1) as u32, 1, 1)))
}

#[allow(clippy::too_many_arguments)]
pub fn moe_offsets<'a>(off: &'a Tensor<i32>, cnt: &'a Tensor<i32>, ntiles: &'a Tensor<i32>, tile_expert: &'a Tensor<i32>,
                       counts: &'a Tensor<i32>, experts: usize, bm: usize) -> Result<impl GraphNode + 'a> {
    ensure!(experts.is_power_of_two(), "{experts} experts (a power of two is required)");
    let nt = tile_expert.shape()[0] as usize;
    ensure!(nt % TILE_CHUNK == 0, "tile map of {nt} entries is not a multiple of {TILE_CHUNK}");
    Ok(unsafe { moe_kernels::g4_moe_offsets(off, cnt, ntiles, tile_expert, counts, bm as i32, (nt / TILE_CHUNK) as i32) }
        .generics(vec![experts.to_string(), TILE_CHUNK.to_string()])
        .grid((1, 1, 1)))
}

/// `perm` must cover the grouped row space (every `off[e] + rank` of a real route) and `off` hold the `E` offsets
/// of [`moe_offsets`] (not checked on the device).
#[allow(clippy::too_many_arguments)]
pub fn moe_scatter<'a>(inv: &'a Tensor<i32>, perm: &'a Tensor<i32>, idx: &'a Tensor<i32>, rank: &'a Tensor<i32>,
                       off: &'a Tensor<i32>, header: &'a Tensor<i32>, k: usize) -> Result<impl GraphNode + 'a> {
    let n = idx.shape()[0] as usize;
    Ok(unsafe { moe_kernels::g4_moe_scatter(inv, perm, idx, rank, off, header, k as i32) }
        .generics(vec![ROUTE_CHUNK.to_string()])
        .grid((n.div_ceil(ROUTE_CHUNK).max(1) as u32, 1, 1)))
}

#[allow(clippy::too_many_arguments)]
pub fn moe_gather_quant<'a>(q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, x: &'a Tensor<bf16>,
                            perm: &'a Tensor<i32>, tile_expert: &'a Tensor<i32>, off: &'a Tensor<i32>,
                            cnt: &'a Tensor<i32>, igs: &'a Tensor<f32>, ntiles: &'a Tensor<i32>, bm: usize)
    -> Result<impl GraphNode + 'a> {
    let (rows, _) = rows_cols(q)?;
    let (_, n) = rows_cols(x)?;
    ensure!(n % 16 == 0 && rows % bm == 0, "gather_quant: {n} columns, {rows} rows (BM {bm})");
    let p = np2(n);
    let blocks = rows.min(ROW_GRID);
    Ok(unsafe { moe_kernels::g4_moe_gather_quant(q, s, x, perm, tile_expert, off, cnt, igs, ntiles, blocks as i32) }
        .generics(vec![p.to_string(), (p / 2).to_string(), (p / 16).to_string(), bm.to_string()])
        .grid((blocks as u32, 1, 1)))
}

/// Shape checks of the grouped GEMM `z [rows, N] = x [rows, K] · w[e]ᵀ` over the live tiles of the grouped row space,
/// `w` holding every expert's `[N, K]` projection stacked (`[E·N, K/2]`, `[E·N, K/16]`). `split` = the column where
/// the `_hi` scales start (`N` for one part). Returns `(split tile, N tiles, tile blocks)`.
#[allow(clippy::too_many_arguments)]
fn moe_gemm_check(z: &Tensor<bf16>, x: &Tensor<f4e2m1fnx2>, xs: &Tensor<f8e4m3fn>, w: &Tensor<f4e2m1fnx2>,
                  ws: &Tensor<f8e4m3fn>, experts: usize, split: usize, tiles: MoeGemmTiles, blocks: usize)
    -> Result<(i32, i32, usize)> {
    let (rows, kp) = rows_cols(x)?;
    let k = 2 * kp;
    let (en, wkp) = rows_cols(w)?;
    ensure!(wkp == kp && en % experts == 0, "moe_gemm: w {:?} for K = {k}, {experts} experts", w.shape());
    let n = en / experts;
    ensure!(rows_cols(z)? == (rows, n), "moe_gemm: z {:?}, expected [{rows}, {n}]", z.shape());
    ensure!(rows_cols(xs)? == (rows, k / 16) && rows_cols(ws)? == (en, k / 16), "moe_gemm: scales {:?} {:?}",
            xs.shape(), ws.shape());
    ensure!(rows % tiles.bm == 0 && n % tiles.bn == 0 && k % tiles.bk == 0 && tiles.bk % 32 == 0,
            "moe_gemm: [{rows}x{k}]x[{n}] with tiles {tiles:?}");
    ensure!(split <= n && (split == n || split % tiles.bn == 0), "moe_gemm: split {split} with BN {}", tiles.bn);
    let nn = n / tiles.bn;
    let blocks = blocks.min((rows / tiles.bm) * nn).max(1);
    Ok(((split / tiles.bn) as i32, nn as i32, blocks))
}

/// The grouped FP4 GEMM ([`moe_kernels::g4_moe_gemm_fp4`], epilogue `alpha_lo[e]` / `alpha_hi[e]`), `blocks`
/// persistent tile blocks.
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_fp4<'a>(z: &'a Tensor<bf16>, x: &'a Tensor<f4e2m1fnx2>, xs: &'a Tensor<f8e4m3fn>,
                        w: &'a Tensor<f4e2m1fnx2>, ws: &'a Tensor<f8e4m3fn>, tile_expert: &'a Tensor<i32>,
                        ntiles: &'a Tensor<i32>, alpha_lo: &'a Tensor<f32>, alpha_hi: &'a Tensor<f32>, experts: usize,
                        split: usize, tiles: MoeGemmTiles, blocks: usize) -> Result<impl GraphNode + 'a> {
    let (st, nn, blocks) = moe_gemm_check(z, x, xs, w, ws, experts, split, tiles, blocks)?;
    Ok(unsafe { moe_kernels::g4_moe_gemm_fp4(z, x, w, xs, ws, tile_expert, ntiles, alpha_lo, alpha_hi, st, nn,
                                             blocks as i32) }
        .generics(tiles.generics())
        .grid((blocks as u32, 1, 1)))
}

/// The grouped GEMM on dequantized operands ([`moe_kernels::g4_moe_gemm_qdq`]: activation scale `x_gs[e]`, weight
/// scale `w_gs_lo[e]` / `w_gs_hi[e]`).
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_qdq<'a>(z: &'a Tensor<bf16>, x: &'a Tensor<f4e2m1fnx2>, xs: &'a Tensor<f8e4m3fn>,
                        w: &'a Tensor<f4e2m1fnx2>, ws: &'a Tensor<f8e4m3fn>, tile_expert: &'a Tensor<i32>,
                        ntiles: &'a Tensor<i32>, x_gs: &'a Tensor<f32>, w_gs_lo: &'a Tensor<f32>,
                        w_gs_hi: &'a Tensor<f32>, experts: usize, split: usize, tiles: MoeGemmTiles, blocks: usize)
    -> Result<impl GraphNode + 'a> {
    let (st, nn, blocks) = moe_gemm_check(z, x, xs, w, ws, experts, split, tiles, blocks)?;
    Ok(unsafe { moe_kernels::g4_moe_gemm_qdq(z, x, w, xs, ws, tile_expert, ntiles, x_gs, w_gs_lo, w_gs_hi, st, nn,
                                             blocks as i32) }
        .generics(tiles.generics())
        .grid((blocks as u32, 1, 1)))
}

/// Rows per tile block and columns per tile block of [`moe_kernels::g4_moe_gelu_quant`].
pub const GELU_ROWS: usize = 16;
pub const GELU_COLS: usize = 64;

/// GELU-tanh·mul + quantize of the grouped rows; with `dq`, the QDQ (dequantized bf16) values are stored there
/// instead of the packed values and scales.
#[allow(clippy::too_many_arguments)]
pub fn moe_gelu_quant<'a>(q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, dq: Option<&'a Tensor<bf16>>,
                          gu: &'a Tensor<bf16>, tile_expert: &'a Tensor<i32>, igs: &'a Tensor<f32>,
                          ntiles: &'a Tensor<i32>, bm: usize) -> Result<impl GraphNode + 'a> {
    let (rows, n2) = rows_cols(gu)?;
    let i = n2 / 2;
    let (rb, b) = (GELU_ROWS, GELU_COLS);
    ensure!(n2 % 2 == 0 && i % b == 0 && bm % rb == 0 && rows % rb == 0, "gelu_quant: [{rows}, {n2}] (BM {bm})");
    let dq_flag = dq.is_some();
    let blocks = ((rows / rb) * (i / b)).min(ROW_GRID);
    Ok(unsafe {
        moe_kernels::g4_moe_gelu_quant(q, s, dq.unwrap_or(gu), gu, tile_expert, igs, i as i32, ntiles, blocks as i32)
    }
    .generics(vec![rb.to_string(), b.to_string(), (b / 2).to_string(), (b / 16).to_string(), bm.to_string(),
                   u8::from(dq_flag).to_string()])
    .grid((blocks as u32, 1, 1)))
}

pub fn moe_combine<'a>(out: &'a Tensor<bf16>, y: &'a Tensor<bf16>, inv: &'a Tensor<i32>, w: &'a Tensor<f32>,
                       header: &'a Tensor<i32>, k: usize, rows: usize) -> Result<impl GraphNode + 'a> {
    let (_, n) = rows_cols(y)?;
    Ok(unsafe { moe_kernels::g4_moe_combine(out, y, inv, w, header) }
        .generics(vec![np2(n).to_string(), k.to_string()])
        .grid((rows.max(1) as u32, 1, 1)))
}

/// Fixed configuration of a grouped MoE layer: geometry, the grouped row tile `bm` (every GEMM's `BM`), the GEMM
/// tiles of each numerics mode and the tile-block cap of the GEMMs. Fixed per engine, never per batch: a row's bits
/// do not depend on the batch.
#[derive(Clone, Copy, Debug)]
pub struct MoeShape {
    pub experts: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub inter: usize,
    pub bm: usize,
    /// FP4 / in-kernel-dequantization GEMM tiles.
    pub gate_up: MoeGemmTiles,
    pub down: MoeGemmTiles,
    /// The gate/up column where the up epilogue scale starts: `I`, or `2I` when gate and up share every expert's
    /// scale (then any BN works).
    pub gate_up_split: usize,
    /// bf16 GEMM tiles (the QDQ numerics on cached dequantized weights).
    pub gate_up_bf16: MoeGemmTiles,
    pub down_bf16: MoeGemmTiles,
    /// Tile-block cap of the GEMMs' persistent loop (`usize::MAX`: one tile block per output tile).
    pub blocks: usize,
}

impl MoeShape {
    /// Tiles for Gemma 4's shapes (measured on GB10 at 16k tokens, `bench_grouped_gemms`): FP4 gate/up BN 64 (the
    /// gate/up split must fall on a tile edge; [`Self::shared_gate_up_scale`] allows 128), BK 128 when `H` allows;
    /// FP4 down BN 128, BK 64 when `I` is not a multiple of 128; bf16 gate/up 128×128×64, down 128×128×32. One
    /// tile block per output tile (persistent loops measured slower).
    pub fn new(experts: usize, top_k: usize, hidden: usize, inter: usize) -> Result<Self> {
        let bk = |k: usize| [128usize, 64].into_iter().find(|b| k % b == 0);
        let bn = |n: usize, split: usize| [128usize, 64].into_iter().find(|b| n % b == 0 && split % b == 0);
        let e = |what: &str| anyhow::anyhow!("moe: {what} (H = {hidden}, I = {inter}) not a multiple of 64");
        let gate_up = MoeGemmTiles { bm: 128, bn: bn(2 * inter, inter).ok_or_else(|| e("I"))?,
                                     bk: bk(hidden).ok_or_else(|| e("H"))? };
        let down = MoeGemmTiles { bm: 128, bn: bn(hidden, hidden).ok_or_else(|| e("H"))?,
                                  bk: bk(inter).ok_or_else(|| e("I"))? };
        let gate_up_bf16 = MoeGemmTiles { bm: 128, bn: bn(2 * inter, 2 * inter).ok_or_else(|| e("I"))?, bk: 64 };
        let down_bf16 = MoeGemmTiles { bm: 128, bn: bn(hidden, hidden).ok_or_else(|| e("H"))?, bk: 32 };
        ensure!(experts.is_power_of_two() && experts <= 1024, "moe: {experts} experts");
        ensure!(inter % 64 == 0, "moe: I = {inter} is not a multiple of 64");
        Ok(MoeShape { experts, top_k, hidden, inter, bm: 128, gate_up, down, gate_up_split: inter, gate_up_bf16,
                      down_bf16, blocks: usize::MAX })
    }

    /// Gate and up share the epilogue scale of every expert: one epilogue scale per expert, BN 128 if it divides 2I.
    pub fn shared_gate_up_scale(mut self) -> Self {
        self.gate_up_split = 2 * self.inter;
        if (2 * self.inter) % 128 == 0 {
            self.gate_up.bn = 128;
        }
        self
    }

    /// Grouped rows for up to `tokens` tokens: every route plus up to `bm - 1` padding rows per expert, as whole
    /// tiles, rounded up to a multiple of [`TILE_CHUNK`] tiles.
    pub fn rows(&self, tokens: usize) -> usize {
        let tiles = (tokens * self.top_k).div_ceil(self.bm) + self.experts;
        tiles.div_ceil(TILE_CHUNK) * TILE_CHUNK * self.bm
    }
}

/// Device scratch of the grouped MoE (one layer at a time), sized for `tokens` tokens.
pub struct MoeScratchTiles<'a> {
    /// `[T, H/2]`, `[T, H/16]` token-major quantized inputs (used when the layer's gate/up input scale is shared).
    pub tq: &'a Tensor<f4e2m1fnx2>,
    pub ts: &'a Tensor<f8e4m3fn>,
    /// `[E]` atomic counters (zeroed by [`run_moe`]).
    pub counts: &'a Tensor<i32>,
    /// `[T·K]` each route's rank among its expert's routes, and its grouped row.
    pub rank: &'a Tensor<i32>,
    pub inv: &'a Tensor<i32>,
    /// `[E]` grouped row offsets and route counts, `[1]` live tiles, `[rows / bm]` tile → expert.
    pub off: &'a Tensor<i32>,
    pub cnt: &'a Tensor<i32>,
    pub ntiles: &'a Tensor<i32>,
    pub tile_expert: &'a Tensor<i32>,
    /// `[rows]` source token of each grouped row.
    pub perm: &'a Tensor<i32>,
    /// `[rows, H/2]`, `[rows, H/16]` quantized expert inputs.
    pub xq: &'a Tensor<f4e2m1fnx2>,
    pub xs: &'a Tensor<f8e4m3fn>,
    /// `[rows, 2I]` gate/up output.
    pub gu: &'a Tensor<bf16>,
    /// `[rows, I/2]`, `[rows, I/16]` quantized GELU·mul.
    pub aq: &'a Tensor<f4e2m1fnx2>,
    pub as_: &'a Tensor<f8e4m3fn>,
    /// `[rows, H]` expert outputs (bf16 numerics: first the gathered QDQ input rows, then the outputs).
    pub y: &'a Tensor<bf16>,
    /// bf16 numerics: `[T, H]` the QDQ values of the input rows, `[rows, I]` those of the GELU·mul rows.
    pub tdq: Option<&'a Tensor<bf16>>,
    pub adq: Option<&'a Tensor<bf16>>,
}

/// One layer's experts: every expert's `[gate; up]` (`[E·2I, H/2]`, `[E·2I, H/16]`) and `down` (`[E·H, I/2]`,
/// `[E·H, I/16]`), and per-expert `[E]` scales.
pub struct MoeExperts<'a> {
    pub gu_packed: &'a Tensor<f4e2m1fnx2>,
    pub gu_scales: &'a Tensor<f8e4m3fn>,
    pub dn_packed: &'a Tensor<f4e2m1fnx2>,
    pub dn_scales: &'a Tensor<f8e4m3fn>,
    /// Activation global scales of gate/up and down.
    pub igs_gu: &'a Tensor<f32>,
    pub igs_dn: &'a Tensor<f32>,
    /// `Some(igs)` when every expert's gate/up input scale is `igs`: the input is quantized once per token and the
    /// quantized rows are copied to the grouped layout (else each route is quantized with its expert's scale).
    pub shared_igs_gu: Option<f32>,
    pub gemm: MoeNumerics<'a>,
}

/// Per-expert GEMM scales of one numerics mode.
pub enum MoeNumerics<'a> {
    /// Block-scaled FP4 MMA: epilogue `1 / (igs · wgs)` of gate (`gu_lo`), up (`gu_hi`) and down.
    Fp4 { gu_lo: &'a Tensor<f32>, gu_hi: &'a Tensor<f32>, dn: &'a Tensor<f32> },
    /// bf16 MMA of the dequantized operands, dequantized inside the GEMM: the weight global scales of gate, up and
    /// down.
    Qdq { gu_lo: &'a Tensor<f32>, gu_hi: &'a Tensor<f32>, dn: &'a Tensor<f32> },
    /// bf16 MMA of the dequantized operands, weights dequantized once at load (`[E·2I, H]`, `[E·H, I]` bf16) and
    /// activations stored as their QDQ values. Needs the layer's shared gate/up input scale.
    Bf16 { gu: &'a Tensor<bf16>, dn: &'a Tensor<bf16> },
}

/// The routed experts of one layer: `out[t] = bf16(Σ_j w[t,j] · expert_{idx[t,j]}(x[t]))` for the real tokens
/// `t < header[0]` (module docs). `x [T, H]`, `idx [T·K]`, `w [T·K]`, `out [T, H]`. `mark` labels the stages for a
/// profile. No host synchronization; every launch goes on `exec`.
#[allow(clippy::too_many_arguments)]
pub fn run_moe(exec: &cuda_async::device_operation::ExecutionContext, sh: &MoeShape, x: &Tensor<bf16>,
               idx: &Tensor<i32>, w: &Tensor<f32>, header: &Tensor<i32>, out: &Tensor<bf16>, ex: &MoeExperts,
               sc: &MoeScratchTiles, mark: &dyn Fn(&str) -> Result<()>) -> Result<()> {
    let err = |what: &'static str| move |e: cuda_async::error::DeviceError| anyhow::anyhow!("{what} launch: {e:?}");
    let t = rows_cols(x)?.0;
    let (rows, _) = rows_cols(sc.y)?;
    ensure!(rows >= sh.rows(t) && sc.rank.shape()[0] as usize >= t * sh.top_k && idx.shape()[0] as usize == t * sh.top_k,
            "moe scratch: {rows} grouped rows for {t} tokens (need {})", sh.rows(t));
    ensure!(sc.tile_expert.shape()[0] as usize == rows / sh.bm, "tile map {:?} for {rows} rows", sc.tile_expert.shape());
    let (k, e, h) = (sh.top_k, sh.experts, sh.hidden);
    // GEMM grids: at most one tile block per output tile of the grouped rows `t` tokens can fill (`sh.rows(t)`),
    // not of the scratch, which is sized for the largest bucket. Fixed per `t` (so per captured graph); a block's
    // tiles and their bits do not depend on the grid (persistent loop, `tile_id += num_blocks`).
    let live_tiles = sh.rows(t) / sh.bm;
    let grid = |tiles: MoeGemmTiles, n: usize| sh.blocks.min(live_tiles * (n / tiles.bn)).max(1);
    mark("moe.route")?;
    unsafe {
        fill_i32(sc.counts, 0)?.execute(exec).map_err(err("g4_fill_i32"))?;
        moe_rank(sc.rank, idx, sc.counts, header, k)?.execute(exec).map_err(err("g4_moe_rank"))?;
        moe_offsets(sc.off, sc.cnt, sc.ntiles, sc.tile_expert, sc.counts, e, sh.bm)?
            .execute(exec)
            .map_err(err("g4_moe_offsets"))?;
        moe_scatter(sc.inv, sc.perm, idx, sc.rank, sc.off, header, k)?.execute(exec).map_err(err("g4_moe_scatter"))?;
    }
    match &ex.gemm {
        MoeNumerics::Bf16 { gu, dn } => {
            let igs = ex.shared_igs_gu.ok_or_else(|| anyhow::anyhow!("moe bf16 numerics need a shared gate/up input scale"))?;
            let (tdq, adq) = (sc.tdq.ok_or_else(|| anyhow::anyhow!("moe: no tdq scratch"))?,
                              sc.adq.ok_or_else(|| anyhow::anyhow!("moe: no adq scratch"))?);
            mark("moe.quant")?;
            unsafe {
                quant_rows(sc.tq, sc.ts, Some(tdq), x, igs)?.execute(exec).map_err(err("g4_quant_rows"))?;
            }
            mark("moe.gather")?;
            unsafe {
                moe_gather_bf16(sc.y, tdq, sc.perm, sc.tile_expert, sc.off, sc.cnt, sc.ntiles, sh.bm)?
                    .execute(exec)
                    .map_err(err("g4_moe_gather_bf16"))?;
            }
            mark("moe.gemm_gate_up")?;
            unsafe {
                moe_gemm_bf16(sc.gu, sc.y, gu, sc.perm, sc.off, sc.cnt, sc.tile_expert, sc.ntiles, e, false,
                              sh.gate_up_bf16, grid(sh.gate_up_bf16, 2 * sh.inter))?
                    .execute(exec)
                    .map_err(err("g4_moe_gemm_bf16 gate/up"))?;
            }
            mark("moe.gelu_quant")?;
            unsafe {
                moe_gelu_quant(sc.aq, sc.as_, Some(adq), sc.gu, sc.tile_expert, ex.igs_dn, sc.ntiles, sh.bm)?
                    .execute(exec)
                    .map_err(err("g4_moe_gelu_quant"))?;
            }
            mark("moe.gemm_down")?;
            unsafe {
                moe_gemm_bf16(sc.y, adq, dn, sc.perm, sc.off, sc.cnt, sc.tile_expert, sc.ntiles, e, false,
                              sh.down_bf16, grid(sh.down_bf16, h))?
                    .execute(exec)
                    .map_err(err("g4_moe_gemm_bf16 down"))?;
            }
        }
        MoeNumerics::Fp4 { gu_lo, gu_hi, dn } => {
            match ex.shared_igs_gu {
                Some(igs) => {
                    mark("moe.quant")?;
                    unsafe { quant_rows(sc.tq, sc.ts, None, x, igs)?.execute(exec).map_err(err("g4_quant_rows"))? };
                    mark("moe.gather")?;
                    unsafe {
                        moe_gather_q(sc.xq, sc.xs, sc.tq, sc.ts, sc.perm, sc.tile_expert, sc.off, sc.cnt, sc.ntiles, sh.bm)?
                            .execute(exec)
                            .map_err(err("g4_moe_gather_q"))?;
                    }
                }
                None => {
                    mark("moe.gather_quant")?;
                    unsafe {
                        moe_gather_quant(sc.xq, sc.xs, x, sc.perm, sc.tile_expert, sc.off, sc.cnt, ex.igs_gu, sc.ntiles, sh.bm)?
                            .execute(exec)
                            .map_err(err("g4_moe_gather_quant"))?;
                    }
                }
            }
            mark("moe.gemm_gate_up")?;
            unsafe {
                moe_gemm_fp4(sc.gu, sc.xq, sc.xs, ex.gu_packed, ex.gu_scales, sc.tile_expert, sc.ntiles, gu_lo, gu_hi,
                             e, sh.gate_up_split, sh.gate_up, grid(sh.gate_up, 2 * sh.inter))?
                    .execute(exec)
                    .map_err(err("g4_moe_gemm_fp4 gate/up"))?;
            }
            mark("moe.gelu_quant")?;
            unsafe {
                moe_gelu_quant(sc.aq, sc.as_, None, sc.gu, sc.tile_expert, ex.igs_dn, sc.ntiles, sh.bm)?
                    .execute(exec)
                    .map_err(err("g4_moe_gelu_quant"))?;
            }
            mark("moe.gemm_down")?;
            unsafe {
                moe_gemm_fp4(sc.y, sc.aq, sc.as_, ex.dn_packed, ex.dn_scales, sc.tile_expert, sc.ntiles, dn, dn, e, h,
                             sh.down, grid(sh.down, h))?
                    .execute(exec)
                    .map_err(err("g4_moe_gemm_fp4 down"))?;
            }
        }
        MoeNumerics::Qdq { gu_lo, gu_hi, dn } => {
            mark("moe.gather_quant")?;
            unsafe {
                moe_gather_quant(sc.xq, sc.xs, x, sc.perm, sc.tile_expert, sc.off, sc.cnt, ex.igs_gu, sc.ntiles, sh.bm)?
                    .execute(exec)
                    .map_err(err("g4_moe_gather_quant"))?;
            }
            mark("moe.gemm_gate_up")?;
            unsafe {
                moe_gemm_qdq(sc.gu, sc.xq, sc.xs, ex.gu_packed, ex.gu_scales, sc.tile_expert, sc.ntiles, ex.igs_gu,
                             gu_lo, gu_hi, e, sh.gate_up_split, sh.gate_up, grid(sh.gate_up, 2 * sh.inter))?
                    .execute(exec)
                    .map_err(err("g4_moe_gemm_qdq gate/up"))?;
            }
            mark("moe.gelu_quant")?;
            unsafe {
                moe_gelu_quant(sc.aq, sc.as_, None, sc.gu, sc.tile_expert, ex.igs_dn, sc.ntiles, sh.bm)?
                    .execute(exec)
                    .map_err(err("g4_moe_gelu_quant"))?;
            }
            mark("moe.gemm_down")?;
            unsafe {
                moe_gemm_qdq(sc.y, sc.aq, sc.as_, ex.dn_packed, ex.dn_scales, sc.tile_expert, sc.ntiles, ex.igs_dn, dn,
                             dn, e, h, sh.down, grid(sh.down, h))?
                    .execute(exec)
                    .map_err(err("g4_moe_gemm_qdq down"))?;
            }
        }
    }
    mark("moe.combine")?;
    unsafe {
        moe_combine(out, sc.y, sc.inv, w, header, k, t)?.execute(exec).map_err(err("g4_moe_combine"))?;
    }
    Ok(())
}

/// The dense MLP's GELU-tanh·mul + NVFP4 quantization ([`moe_kernels::g4_gelu_quant_rows`]) of `gu [rows, 2I]`.
pub fn gelu_quant_rows<'a>(q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, gu: &'a Tensor<bf16>, igs: f32,
                           rows: usize) -> Result<impl GraphNode + 'a> {
    let (_, n2) = rows_cols(gu)?;
    let i = n2 / 2;
    let (rb, b) = (GELU_ROWS, GELU_COLS);
    ensure!(n2 % 2 == 0 && i % b == 0, "gelu_quant_rows: I = {i} is not a multiple of {b}");
    Ok(unsafe { moe_kernels::g4_gelu_quant_rows(q, s, gu, i as i32, igs) }
        .generics(vec![rb.to_string(), b.to_string(), (b / 2).to_string(), (b / 16).to_string()])
        .grid((rows.div_ceil(rb).max(1) as u32, (i / b) as u32, 1)))
}

/// Rows × columns per tile block of [`moe_kernels::g4_quant_rows`].
pub const QUANT_ROWS: usize = 16;
pub const QUANT_COLS: usize = 256;

/// `q [T, K/2], s [T, K/16] = quantize(x [T, K])` under one input scale (compressed-tensors' QDQ, every row).
/// With `dq`, the QDQ values (bf16 `[T, K]`) are stored there instead of the packed values and scales.
pub fn quant_rows<'a>(q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, dq: Option<&'a Tensor<bf16>>,
                      x: &'a Tensor<bf16>, igs: f32) -> Result<impl GraphNode + 'a> {
    let (t, k) = rows_cols(x)?;
    let (r, c) = (QUANT_ROWS, QUANT_COLS);
    ensure!(k % c == 0 && rows_cols(q)? == (t, k / 2) && rows_cols(s)? == (t, k / 16), "quant_rows [{t}, {k}]");
    if let Some(d) = dq {
        ensure!(rows_cols(d)? == (t, k), "quant_rows: dq {:?}", d.shape());
    }
    let dq_flag = dq.is_some();
    Ok(unsafe { moe_kernels::g4_quant_rows(q, s, dq.unwrap_or(x), x, igs) }
        .generics(vec![r.to_string(), c.to_string(), (c / 2).to_string(), (c / 16).to_string(),
                       u8::from(dq_flag).to_string()])
        .grid((t.div_ceil(r).max(1) as u32, (k / c) as u32, 1)))
}

/// [`moe_kernels::g4_moe_gemm_bf16`]: `z [rows, N]` from bf16 `x` (grouped rows, or token-major `[T, K]` gathered
/// through `perm` when `gather`) and every expert's bf16 `[N, K]` weight stacked in `w [E·N, K]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_bf16<'a>(z: &'a Tensor<bf16>, x: &'a Tensor<bf16>, w: &'a Tensor<bf16>, perm: &'a Tensor<i32>,
                         off: &'a Tensor<i32>, cnt: &'a Tensor<i32>, tile_expert: &'a Tensor<i32>,
                         ntiles: &'a Tensor<i32>, experts: usize, gather: bool, tiles: MoeGemmTiles, blocks: usize)
    -> Result<impl GraphNode + 'a> {
    let (rows, n) = rows_cols(z)?;
    let (xr, k) = rows_cols(x)?;
    ensure!(rows_cols(w)? == (experts * n, k), "moe_gemm_bf16: w {:?} for [{n}, {k}] x {experts}", w.shape());
    ensure!(gather || xr == rows, "moe_gemm_bf16: x has {xr} rows, z {rows}");
    ensure!(rows % tiles.bm == 0 && n % tiles.bn == 0 && k % tiles.bk == 0 && perm.shape()[0] as usize >= rows,
            "moe_gemm_bf16: [{rows}x{k}]x[{n}] tiles {tiles:?}");
    let nn = n / tiles.bn;
    let blocks = blocks.min((rows / tiles.bm) * nn).max(1);
    Ok(unsafe {
        moe_kernels::g4_moe_gemm_bf16(z, x, w, perm, off, cnt, tile_expert, ntiles, k as i32, nn as i32, blocks as i32)
    }
    .generics(vec![tiles.bm.to_string(), tiles.bn.to_string(), tiles.bk.to_string(), u8::from(gather).to_string()])
    .grid((blocks as u32, 1, 1)))
}

/// [`moe_kernels::g4_moe_gather_bf16`]: copy each real route's token row of `x [T, K]` to its grouped row of
/// `out [rows, K]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gather_bf16<'a>(out: &'a Tensor<bf16>, x: &'a Tensor<bf16>, perm: &'a Tensor<i32>,
                           tile_expert: &'a Tensor<i32>, off: &'a Tensor<i32>, cnt: &'a Tensor<i32>,
                           ntiles: &'a Tensor<i32>, bm: usize) -> Result<impl GraphNode + 'a> {
    let (rows, k) = rows_cols(out)?;
    ensure!(rows_cols(x)?.1 == k && rows % bm == 0, "moe_gather_bf16: out {:?} x {:?}", out.shape(), x.shape());
    let blocks = rows.min(ROW_GRID);
    Ok(unsafe { moe_kernels::g4_moe_gather_bf16(out, x, perm, tile_expert, off, cnt, ntiles, blocks as i32) }
        .generics(vec![np2(k).to_string(), bm.to_string()])
        .grid((blocks as u32, 1, 1)))
}

/// [`moe_kernels::g4_moe_gather_q`]: copy each real route's quantized token row (`tq [T, K/2]`, `ts [T, K/16]`) to
/// its grouped row of `q`, `s`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gather_q<'a>(q: &'a Tensor<f4e2m1fnx2>, s: &'a Tensor<f8e4m3fn>, tq: &'a Tensor<f4e2m1fnx2>,
                        ts: &'a Tensor<f8e4m3fn>, perm: &'a Tensor<i32>, tile_expert: &'a Tensor<i32>,
                        off: &'a Tensor<i32>, cnt: &'a Tensor<i32>, ntiles: &'a Tensor<i32>, bm: usize)
    -> Result<impl GraphNode + 'a> {
    let (rows, kp) = rows_cols(q)?;
    ensure!(rows_cols(tq)?.1 == kp && rows_cols(ts)?.1 == rows_cols(s)?.1 && rows % bm == 0, "moe_gather_q shapes");
    let ks = rows_cols(s)?.1;
    let blocks = rows.min(ROW_GRID);
    Ok(unsafe { moe_kernels::g4_moe_gather_q(q, s, tq, ts, perm, tile_expert, off, cnt, ntiles, blocks as i32) }
        .generics(vec![np2(kp).to_string(), np2(ks).to_string(), bm.to_string()])
        .grid((blocks as u32, 1, 1)))
}
