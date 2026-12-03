//! An f32 CPU reference of the Gemma 4 text decoder over a packed tree batch (tests only; slow).
//!
//! It follows transformers 5.17 `modeling_gemma4.py` op by op with the reference's bf16 rounding points, and the
//! compressed-tensors QDQ simulation of the NVFP4 projections (weights dequantized and rounded to bf16, activations
//! fake-quantized per 16-group and rounded to bf16, then a bf16 GEMM with f32 accumulation). It is written
//! independently of the GPU kernels (from the Python source, not from the kernels), so agreement checks both.
//! Sums run in f32 (GEMMs) or f64 (norm statistics, attention, the readout); masks follow the packed-tree
//! definition directly (key visible iff same request and the layer's position rule), not the GPU work lists.
//!
//! Weights are read layer by layer from the checkpoint's safetensors files ([`G4Source`]), so a forward over the
//! real 26B checkpoint needs one layer's dequantized weights at a time (≈ 3.5 GB of f32 experts).

use crate::contract::DecisionBatch;
use crate::engine::gemma4::config::{G4LayerType, Gemma4Config};
use crate::engine::graph::tensor::GraphDType;
use crate::engine::loader::Checkpoint;
use anyhow::{Context as _, Result, ensure};
use half::bf16;
use rayon::prelude::*;
use std::path::Path;

pub const LM: &str = "model.language_model";

/// Round to bf16 (RNE) and back.
#[inline]
pub fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

// ---------------------------------------------------------------------------------------------------------
// NVFP4 (compressed-tensors 0.20 numerics; see `crate::kernels::nvfp4` module docs).

pub const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// e4m3fn byte → value.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f64;
    if e == 15 && (b & 7) == 7 {
        return f32::NAN;
    }
    (if e == 0 { sign * m / 8.0 * 2f64.powi(-6) } else { sign * (1.0 + m / 8.0) * 2f64.powi(e - 7) }) as f32
}

/// f32 → e4m3fn byte, round to nearest even (input in [-448, 448]).
pub fn f32_to_e4m3(v: f32) -> u8 {
    let a = v.abs() as f64;
    let mut best = 0u8;
    let mut best_d = f64::INFINITY;
    for code in 0u8..0x7f {
        let d = (e4m3_to_f32(code) as f64 - a).abs();
        if d < best_d || (d == best_d && code & 1 == 0) {
            best_d = d;
            best = code;
        }
    }
    if v.is_sign_negative() && best != 0 { best | 0x80 } else { best }
}

fn e2m1_nibble(y: f32) -> u8 {
    let a = y.abs();
    let mag = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    if y < 0.0 { mag | 8 } else { mag }
}

fn nibble_value(n: u8) -> f32 {
    E2M1[(n & 7) as usize] * if n & 8 != 0 { -1.0 } else { 1.0 }
}

/// compressed-tensors activation QDQ of one row (bf16 values in): `(packed, scales, qdq bf16 values)`.
pub fn quantize_row(x: &[f32], igs: f32) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let mut nibbles = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / 16);
    let mut qdq = Vec::with_capacity(x.len());
    for g in x.chunks(16) {
        let amax = g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let s_bf = bf(amax / 6.0);
        let t = (igs * s_bf).min(448.0);
        let mut s8 = f32_to_e4m3(t);
        let mut s = e4m3_to_f32(s8);
        if s == 0.0 {
            s = 0.125;
            s8 = 0x20;
        }
        scales.push(s8);
        let eff = s / igs;
        for &v in g {
            let y = (v / eff + 0.0).clamp(-6.0, 6.0);
            let nib = e2m1_nibble(y);
            nibbles.push(nib);
            qdq.push(bf(nibble_value(nib) * eff));
        }
    }
    let packed = nibbles.chunks(2).map(|p| p[0] | (p[1] << 4)).collect();
    (packed, scales, qdq)
}

/// Dequantized NVFP4 weight `[n, k]`: `bf16(e2m1 · (f32(scale) / wgs))` (compressed-tensors `_dequantize`).
pub fn dequant_weight(packed: &[u8], scales: &[u8], wgs: f32, n: usize, k: usize) -> Vec<f32> {
    let mut w = vec![0f32; n * k];
    w.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
        for c in 0..k {
            let b = packed[r * k / 2 + c / 2];
            let nib = if c % 2 == 0 { b & 0xf } else { b >> 4 };
            let s = e4m3_to_f32(scales[r * k / 16 + c / 16]);
            row[c] = bf(nibble_value(nib) * (s / wgs));
        }
    });
    w
}

// ---------------------------------------------------------------------------------------------------------
// Weights.

/// A dequantized projection `[n, k]` (bf16 values) and, for NVFP4, its activation global scale.
pub struct HostLinear {
    pub w: Vec<f32>,
    pub n: usize,
    pub k: usize,
    pub igs: Option<f32>,
    /// NVFP4 only: `e2m1 · f32(scale)` per element (exact, no global scale) and `weight_global_scale`, for the
    /// block-scaled GEMM's own numerics ([`exact_nvfp4_matmul`]).
    pub exact: Option<(Vec<f32>, f32)>,
}

/// Host tensors of a checkpoint (safetensors via memory maps).
pub struct G4Source {
    ckpt: Checkpoint,
    maps: Vec<memmap2::Mmap>,
}

impl G4Source {
    pub fn open(dir: &Path) -> Result<Self> {
        let ckpt = Checkpoint::open(dir)?;
        let maps = ckpt
            .files
            .iter()
            .map(|p| {
                let f = std::fs::File::open(p).with_context(|| format!("opening {}", p.display()))?;
                // SAFETY: read-only map of a checkpoint file nobody modifies while the reference runs.
                Ok(unsafe { memmap2::Mmap::map(&f)? })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { ckpt, maps })
    }

    pub fn has(&self, name: &str) -> bool {
        self.ckpt.contains(name)
    }

    fn raw(&self, name: &str) -> Result<(&[u8], GraphDType, Vec<usize>)> {
        let t = self.ckpt.get(name)?;
        Ok((&self.maps[t.file][t.start as usize..t.end as usize], t.dtype, t.shape.clone()))
    }

    /// A bf16 or f32 tensor as f32 values.
    pub fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        let (b, dt, _) = self.raw(name)?;
        Ok(match dt {
            GraphDType::BF16 => b.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            GraphDType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            other => anyhow::bail!("{name}: dtype {other:?} is not bf16/f32"),
        })
    }

    pub fn scalar(&self, name: &str) -> Result<f32> {
        let v = self.f32s(name)?;
        ensure!(v.len() == 1, "{name} has {} values", v.len());
        Ok(v[0])
    }

    /// Rows `ids` of a bf16 `[V, H]` tensor.
    pub fn rows(&self, name: &str, ids: &[u32]) -> Result<Vec<f32>> {
        let (b, dt, shape) = self.raw(name)?;
        ensure!(dt == GraphDType::BF16 && shape.len() == 2, "{name}: {dt:?} {shape:?}");
        let h = shape[1];
        let mut out = Vec::with_capacity(ids.len() * h);
        for &i in ids {
            let r = &b[i as usize * h * 2..(i as usize + 1) * h * 2];
            out.extend(r.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()));
        }
        Ok(out)
    }

    /// A projection by checkpoint prefix: bf16 `{p}.weight` or NVFP4 `{p}.weight_packed` (dequantized).
    pub fn linear(&self, p: &str) -> Result<HostLinear> {
        if self.has(&format!("{p}.weight_packed")) {
            let (packed, _, shape) = self.raw(&format!("{p}.weight_packed"))?;
            let (scales, _, _) = self.raw(&format!("{p}.weight_scale"))?;
            let (n, k) = (shape[0], shape[1] * 2);
            let wgs = self.scalar(&format!("{p}.weight_global_scale"))?;
            let igs = self.scalar(&format!("{p}.input_global_scale"))?;
            let mut ex = vec![0f32; n * k];
            ex.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
                for c in 0..k {
                    let b = packed[r * k / 2 + c / 2];
                    let nib = if c % 2 == 0 { b & 0xf } else { b >> 4 };
                    row[c] = nibble_value(nib) * e4m3_to_f32(scales[r * k / 16 + c / 16]);
                }
            });
            Ok(HostLinear { w: dequant_weight(packed, scales, wgs, n, k), n, k, igs: Some(igs), exact: Some((ex, wgs)) })
        } else {
            let name = format!("{p}.weight");
            let (_, _, shape) = self.raw(&name)?;
            Ok(HostLinear { w: self.f32s(&name)?, n: shape[0], k: shape[1], igs: None, exact: None })
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Ops (reference rounding points).

/// `y = x · Wᵀ` over `t` rows, f32 accumulation; `round`: round each output to bf16.
pub fn matmul(x: &[f32], t: usize, w: &HostLinear, round: bool) -> Vec<f32> {
    let (n, k) = (w.n, w.k);
    assert_eq!(x.len(), t * k, "matmul x {} for [{t}, {k}]", x.len());
    let mut y = vec![0f32; t * n];
    y.par_chunks_mut(n).enumerate().for_each(|(r, yr)| {
        let xr = &x[r * k..(r + 1) * k];
        for (c, o) in yr.iter_mut().enumerate() {
            let wr = &w.w[c * k..(c + 1) * k];
            let mut acc = [0f32; 8];
            let mut i = 0;
            while i + 8 <= k {
                for l in 0..8 {
                    acc[l] += xr[i + l] * wr[i + l];
                }
                i += 8;
            }
            let mut s: f32 = acc.iter().sum();
            while i < k {
                s += xr[i] * wr[i];
                i += 1;
            }
            *o = if round { bf(s) } else { s };
        }
    });
    y
}

/// The NVFP4 projection with the block-scaled GEMM's numerics (the GPU kernels'): every product
/// `(q_x · s_x) · (q_w · s_w)` exact, summed in f64, times `alpha = f32(1 / (igs · wgs))`, rounded once to bf16. The
/// QDQ reference ([`qdq_matmul`]) instead rounds each dequantized operand to bf16 first.
pub fn exact_nvfp4_matmul(x: &[f32], t: usize, w: &HostLinear) -> Vec<f32> {
    let igs = w.igs.expect("exact_nvfp4_matmul on a bf16 projection");
    let (we, wgs) = w.exact.as_ref().expect("no exact NVFP4 weights");
    let (n, k) = (w.n, w.k);
    let alpha = (1.0f64 / (igs as f64 * *wgs as f64)) as f32;
    let mut xq = vec![0f32; x.len()];
    xq.par_chunks_mut(k).zip(x.par_chunks(k)).for_each(|(o, r)| {
        let (p, sc, _) = quantize_row(r, igs);
        for c in 0..k {
            let b = p[c / 2];
            let nib = if c % 2 == 0 { b & 0xf } else { b >> 4 };
            o[c] = nibble_value(nib) * e4m3_to_f32(sc[c / 16]);
        }
    });
    let mut y = vec![0f32; t * n];
    y.par_chunks_mut(n).enumerate().for_each(|(r, yr)| {
        let xr = &xq[r * k..(r + 1) * k];
        for (c, o) in yr.iter_mut().enumerate() {
            let acc: f64 = xr.iter().zip(&we[c * k..(c + 1) * k]).map(|(a, b)| *a as f64 * *b as f64).sum();
            *o = bf((acc as f32) * alpha);
        }
    });
    y
}

/// The NVFP4 projection of bf16 rows `x`: QDQ of every row under the projection's input scale, then the bf16 GEMM.
pub fn qdq_matmul(x: &[f32], t: usize, w: &HostLinear) -> Vec<f32> {
    let igs = w.igs.expect("qdq_matmul on a bf16 projection");
    let k = w.k;
    let mut xq = vec![0f32; x.len()];
    xq.par_chunks_mut(k).zip(x.par_chunks(k)).for_each(|(o, r)| o.copy_from_slice(&quantize_row(r, igs).2));
    matmul(&xq, t, w, true)
}

/// `Gemma4RMSNorm` of one row: `bf16((x · pow(mean(x²) + eps, -0.5)) · w)`, or without `w`.
pub fn rms_norm_row(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let mean = (ss / x.len() as f64) as f32;
    let r = 1.0 / ((mean + eps) as f64).sqrt();
    let r = r as f32;
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let y = v * r;
            bf(match w {
                Some(w) => y * w[i],
                None => y,
            })
        })
        .collect()
}

pub fn rms_norm(x: &[f32], h: usize, w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    x.par_chunks(h).flat_map_iter(|r| rms_norm_row(r, w, eps)).collect()
}

/// torch's `gelu(approximate="tanh")` in fp32.
pub fn gelu_tanh(x: f32) -> f32 {
    let k_beta = 0.7978845608028654f32;
    let inner = k_beta * (x + 0.044715f32 * (x * x * x));
    0.5f32 * x * (1.0f32 + inner.tanh())
}

/// `bf16(bf16(gelu(g)) · u)` of `gu [t, 2i]` (gate columns first).
pub fn gelu_mul(gu: &[f32], i: usize) -> Vec<f32> {
    gu.par_chunks(2 * i).flat_map_iter(|r| (0..i).map(move |c| bf(bf(gelu_tanh(r[c])) * r[i + c]))).collect()
}

/// RoPE cos/sin (bf16-rounded) of a position for `inv_freq` (`[d/2]`).
pub fn rope_cs(pos: u32, inv_freq: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let ang: Vec<f32> = inv_freq.iter().map(|&f| pos as f32 * f).collect();
    (ang.iter().map(|a| bf(a.cos())).collect(), ang.iter().map(|a| bf(a.sin())).collect())
}

/// Per-head norm (weighted or not) and, with `inv_freq`, rotate-half RoPE of one token's `heads × d` values.
pub fn head_norm_rope(x: &[f32], heads: usize, d: usize, w: Option<&[f32]>, rope: Option<(&[f32], u32)>, eps: f32)
    -> Vec<f32> {
    let mut out = Vec::with_capacity(heads * d);
    for hd in 0..heads {
        let n = rms_norm_row(&x[hd * d..(hd + 1) * d], w, eps);
        match rope {
            None => out.extend(n),
            Some((inv, pos)) => {
                let (c, s) = rope_cs(pos, inv);
                let h2 = d / 2;
                let mut o = vec![0f32; d];
                for j in 0..h2 {
                    o[j] = bf(bf(n[j] * c[j]) + bf(-n[j + h2] * s[j]));
                    o[j + h2] = bf(bf(n[j + h2] * c[j]) + bf(n[j] * s[j]));
                }
                out.extend(o);
            }
        }
    }
    out
}

/// fp32 softmax over the router logits, top-k (ties: lower index), renormalised, times `per_expert_scale`.
pub fn route(logits: &[f32], k: usize, pes: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|&l| (l - m).exp()).collect();
    let s: f32 = e.iter().sum();
    let p: Vec<f32> = e.iter().map(|&v| v / s).collect();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
    let idx: Vec<usize> = order[..k].to_vec();
    let sum: f32 = idx.iter().map(|&i| p[i]).sum();
    let w = idx.iter().map(|&i| p[i] / sum * pes[i]).collect();
    (idx, w)
}

/// How one layer masks (`crate::kernels::gemma4::G4Mask` without the import cycle).
#[derive(Clone, Copy, Debug)]
pub enum Mask {
    Sliding(usize),
    BlockBidirectional,
    Causal,
}

/// Packed-tree layout: per token its segment, position, and request (prefix segment index).
pub struct Layout {
    pub seg: Vec<usize>,
    pub pos: Vec<u32>,
    pub is_prefix: Vec<bool>,
    pub req: Vec<usize>,
    /// Length of the row's request prefix.
    pub plen: Vec<u32>,
}

impl Layout {
    pub fn new(b: &DecisionBatch) -> Self {
        let mut seg = Vec::new();
        let mut pos = Vec::new();
        let mut is_prefix = Vec::new();
        let mut req = Vec::new();
        let mut plen = Vec::new();
        for (i, s) in b.segments.iter().enumerate() {
            let r = if s.is_prefix() { i } else { s.parent as usize };
            for j in 0..s.len {
                seg.push(i);
                pos.push(s.pos0 + j);
                is_prefix.push(s.is_prefix());
                req.push(r);
                plen.push(b.segments[r].len);
            }
        }
        Layout { seg, pos, is_prefix, req, plen }
    }

    /// Is key row `k` visible to query row `q`?
    pub fn visible(&self, q: usize, k: usize, mask: Mask) -> bool {
        if self.req[q] != self.req[k] {
            return false;
        }
        // A prefix row never sees a suffix; a suffix row sees its own suffix and its prefix only.
        if !self.is_prefix[k] && self.seg[k] != self.seg[q] {
            return false;
        }
        let (p, kp) = (self.pos[q] as i64, self.pos[k] as i64);
        match mask {
            Mask::Sliding(w) => kp <= p && kp > p - w as i64,
            Mask::Causal => kp <= p,
            Mask::BlockBidirectional => true,
        }
    }
}

/// Attention of `q [T, hq·d]` over `k`, `v [T, hk·d]` (scale `scale`), bf16 output `[T, hq·d]`, with the numerics of
/// the reference's SDPA kernels (`crate::kernels::gemma4::G4AttnPlan`): keys in blocks of `sb` key indices (64 for a
/// sliding layer's prefix row whose prefix is shorter than the window, FlashAttention; else 128, the
/// memory-efficient kernel; key index 0 is position `P - W + 1` for a sliding suffix row whose prefix has `P >= W`),
/// per block the running maximum `m` (of `s · log2 e`), `p = exp2(s · log2 e - m)` in f32, the row sum of the f32
/// `p`, P·V with `p` rounded to bf16, the accumulator rescaled per block; the output divided by the sum.
#[allow(clippy::too_many_arguments)]
pub fn attention(q: &[f32], k: &[f32], v: &[f32], t: usize, hq: usize, hk: usize, d: usize, scale: f32, lay: &Layout,
                 mask: Mask) -> Vec<f32> {
    let rows: Vec<usize> = (0..t).collect();
    attention_rows(q, &rows, k, v, t, hq, hk, d, scale, lay, mask)
}

/// [`attention`] for the query rows `rows` only (G2, long inputs): `q` holds those rows (`[rows.len(), hq·d]`), `k`
/// and `v` every row; output `[rows.len(), hq·d]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_rows(q: &[f32], rows: &[usize], k: &[f32], v: &[f32], t: usize, hq: usize, hk: usize, d: usize,
                      scale: f32, lay: &Layout, mask: Mask) -> Vec<f32> {
    const L2E: f32 = std::f32::consts::LOG2_E;
    let g = hq / hk;
    assert_eq!(q.len(), rows.len() * hq * d, "attention_rows: q for {} rows", rows.len());
    let mut out = vec![0f32; rows.len() * hq * d];
    out.par_chunks_mut(hq * d).enumerate().for_each(|(qi, o)| {
        let r = rows[qi];
        let mut keys: Vec<usize> = (0..t).filter(|&kr| lay.visible(r, kr, mask)).collect();
        keys.sort_by_key(|&kr| lay.pos[kr]);
        // FlashAttention (no mask) only while the sliding prefix forward's kv_length < W (`_ignore_causal_mask_sdpa`)
        let sb = match mask {
            Mask::Sliding(w) if lay.is_prefix[r] && (lay.plen[r] as usize) < w => 64u32,
            _ => 128u32,
        };
        // Key index 0 of the reference's call, as a position: a sliding suffix forward sees only the last W - 1
        // prefix keys (`DynamicSlidingWindowLayer`), so its blocks start at position P - (W - 1).
        let kv0 = match mask {
            Mask::Sliding(w) if !lay.is_prefix[r] => (lay.plen[r] as i64 - (w as i64 - 1)).max(0) as u32,
            _ => 0,
        };
        let sl = scale * L2E;
        for h in 0..hq {
            let kh = h / g;
            let qv = &q[qi * hq * d + h * d..qi * hq * d + (h + 1) * d];
            let sc: Vec<f32> = keys
                .iter()
                .map(|&kr| {
                    let kv = &k[kr * hk * d + kh * d..kr * hk * d + (kh + 1) * d];
                    qv.iter().zip(kv).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32
                })
                .collect();
            let (mut m, mut l) = (-1.0e30f32, 0f32);
            let mut acc = vec![0f32; d];
            let mut i = 0;
            while i < keys.len() {
                let blk = (lay.pos[keys[i]] - kv0) / sb;
                let mut e = i;
                while e < keys.len() && (lay.pos[keys[e]] - kv0) / sb == blk {
                    e += 1;
                }
                let m_blk = sc[i..e].iter().cloned().fold(-1.0e30f32, f32::max);
                let m_new = m.max(m_blk * sl);
                let alpha = (m - m_new).exp2();
                let p: Vec<f32> = sc[i..e].iter().map(|&x| (x * sl - m_new).exp2()).collect();
                let l_blk: f32 = p.iter().sum();
                l = l * alpha + l_blk;
                for j in 0..d {
                    let pv: f64 = p.iter().zip(&keys[i..e]).map(|(pp, &kr)| bf(*pp) as f64 * v[kr * hk * d + kh * d + j] as f64).sum();
                    acc[j] = (acc[j] as f64 * alpha as f64 + pv as f32 as f64) as f32;
                }
                m = m_new;
                i = e;
            }
            for j in 0..d {
                o[h * d + j] = bf(acc[j] / l);
            }
        }
    });
    out
}

// ---------------------------------------------------------------------------------------------------------
// The forward.

/// What one CPU forward returns: the softcapped slot logits per answer row and, optionally, per layer `i` the
/// residual stream after the attention (`mid{i}`), the dense MLP and MoE outputs (`mlp{i}`, `moe{i}`) and the
/// residual stream after the layer (`layer{i}`), `[T, hidden]` each (the GPU engine's tap names).
pub struct CpuOut {
    pub logits: Vec<Vec<f32>>,
    pub taps: Vec<(String, Vec<f32>)>,
}

/// One layer's stages, each a function of the previous stage's output, so a test can feed every stage the GPU's own
/// input ("teacher forcing") and compare stage by stage. Weights are read from `src` per call.
pub struct Stages<'a> {
    pub cfg: &'a Gemma4Config,
    pub src: &'a G4Source,
    pub lay: Layout,
    pub t: usize,
    /// NVFP4 GEMMs with the GPU kernels' numerics ([`exact_nvfp4_matmul`]) instead of the QDQ reference's.
    pub exact: bool,
}

impl<'a> Stages<'a> {
    pub fn new(cfg: &'a Gemma4Config, src: &'a G4Source, batch: &DecisionBatch) -> Self {
        Stages { cfg, src, lay: Layout::new(batch), t: batch.num_tokens(), exact: false }
    }

    fn eps(&self) -> f32 {
        self.cfg.text_config.rms_norm_eps as f32
    }

    fn h(&self) -> usize {
        self.cfg.text_config.hidden_size
    }

    fn vecw(&self, i: usize, n: &str) -> Result<Vec<f32>> {
        self.src.f32s(&format!("{LM}.layers.{i}.{n}"))
    }

    fn lin(&self, i: usize, n: &str) -> Result<HostLinear> {
        self.src.linear(&format!("{LM}.layers.{i}.{n}"))
    }

    fn q(&self, x: &[f32], t: usize, w: &HostLinear) -> Vec<f32> {
        if self.exact { exact_nvfp4_matmul(x, t, w) } else { qdq_matmul(x, t, w) }
    }

    /// `bf16(embed[ids] · bf16(sqrt(H)))`.
    pub fn embed(&self, batch: &DecisionBatch) -> Result<Vec<f32>> {
        let scale = self.cfg.embed_scale();
        let ids = self.cfg.text_only_ids(&batch.token_ids).unwrap_or_else(|| batch.token_ids.clone());
        Ok(self.src.rows(&format!("{LM}.embed_tokens.weight"), &ids)?.into_iter().map(|v| bf(v * scale)).collect())
    }

    /// `x + post_attention_layernorm(attention(input_layernorm(x)))`.
    pub fn attn(&self, i: usize, x: &[f32]) -> Result<Vec<f32>> {
        let (cfg, t, h, eps) = (self.cfg, self.t, self.h(), self.eps());
        let tc = &cfg.text_config;
        let g = cfg.layer_geom(i);
        let ty = tc.layer_types[i];
        let lay = &self.lay;
        let hn = rms_norm(x, h, Some(&self.vecw(i, "input_layernorm.weight")?), eps);
        let q = matmul(&hn, t, &self.lin(i, "self_attn.q_proj")?, true);
        let kr = matmul(&hn, t, &self.lin(i, "self_attn.k_proj")?, true);
        let vr = if g.k_eq_v { kr.clone() } else { matmul(&hn, t, &self.lin(i, "self_attn.v_proj")?, true) };
        let inv = cfg.inv_freq(ty);
        let qn = self.vecw(i, "self_attn.q_norm.weight")?;
        let kn = self.vecw(i, "self_attn.k_norm.weight")?;
        let (qc, kc) = (g.q_cols(), g.kv_cols());
        let mut qq = vec![0f32; t * qc];
        let mut kk = vec![0f32; t * kc];
        let mut vv = vec![0f32; t * kc];
        qq.par_chunks_mut(qc).enumerate().for_each(|(r, o)| {
            o.copy_from_slice(&head_norm_rope(&q[r * qc..(r + 1) * qc], g.heads, g.head_dim, Some(&qn),
                                              Some((&inv, lay.pos[r])), eps))
        });
        kk.par_chunks_mut(kc).enumerate().for_each(|(r, o)| {
            o.copy_from_slice(&head_norm_rope(&kr[r * kc..(r + 1) * kc], g.kv_heads, g.head_dim, Some(&kn),
                                              Some((&inv, lay.pos[r])), eps))
        });
        vv.par_chunks_mut(kc).enumerate().for_each(|(r, o)| {
            o.copy_from_slice(&head_norm_rope(&vr[r * kc..(r + 1) * kc], g.kv_heads, g.head_dim, None, None, eps))
        });
        let mask = match ty {
            G4LayerType::SlidingAttention => Mask::Sliding(tc.sliding_window),
            G4LayerType::FullAttention if cfg.block_bidirectional() => Mask::BlockBidirectional,
            G4LayerType::FullAttention => Mask::Causal,
        };
        let a = attention(&qq, &kk, &vv, t, g.heads, g.kv_heads, g.head_dim, 1.0, lay, mask);
        let o = matmul(&a, t, &self.lin(i, "self_attn.o_proj")?, true);
        let on = rms_norm(&o, h, Some(&self.vecw(i, "post_attention_layernorm.weight")?), eps);
        Ok(x.iter().zip(&on).map(|(a, b)| bf(a + b)).collect())
    }

    /// [`Self::attn`] for the rows `rows` only (G2, long inputs): `x` is every row's input `[T, H]`, the output the
    /// attention block's result for `rows` (`[rows.len(), H]`). Keys and values are computed for every row.
    pub fn attn_rows(&self, i: usize, x: &[f32], rows: &[usize]) -> Result<Vec<f32>> {
        let (cfg, t, h, eps) = (self.cfg, self.t, self.h(), self.eps());
        let tc = &cfg.text_config;
        let g = cfg.layer_geom(i);
        let ty = tc.layer_types[i];
        let lay = &self.lay;
        let n = rows.len();
        let hn = rms_norm(x, h, Some(&self.vecw(i, "input_layernorm.weight")?), eps);
        let hn_rows: Vec<f32> = rows.iter().flat_map(|&r| hn[r * h..(r + 1) * h].to_vec()).collect();
        let q = matmul(&hn_rows, n, &self.lin(i, "self_attn.q_proj")?, true);
        let kr = matmul(&hn, t, &self.lin(i, "self_attn.k_proj")?, true);
        let vr = if g.k_eq_v { kr.clone() } else { matmul(&hn, t, &self.lin(i, "self_attn.v_proj")?, true) };
        let inv = cfg.inv_freq(ty);
        let qn = self.vecw(i, "self_attn.q_norm.weight")?;
        let kn = self.vecw(i, "self_attn.k_norm.weight")?;
        let (qc, kc) = (g.q_cols(), g.kv_cols());
        let mut qq = vec![0f32; n * qc];
        let mut kk = vec![0f32; t * kc];
        let mut vv = vec![0f32; t * kc];
        qq.par_chunks_mut(qc).enumerate().for_each(|(j, o)| {
            o.copy_from_slice(&head_norm_rope(&q[j * qc..(j + 1) * qc], g.heads, g.head_dim, Some(&qn),
                                              Some((&inv, lay.pos[rows[j]])), eps))
        });
        kk.par_chunks_mut(kc).enumerate().for_each(|(r, o)| {
            o.copy_from_slice(&head_norm_rope(&kr[r * kc..(r + 1) * kc], g.kv_heads, g.head_dim, Some(&kn),
                                              Some((&inv, lay.pos[r])), eps))
        });
        vv.par_chunks_mut(kc).enumerate().for_each(|(r, o)| {
            o.copy_from_slice(&head_norm_rope(&vr[r * kc..(r + 1) * kc], g.kv_heads, g.head_dim, None, None, eps))
        });
        let mask = match ty {
            G4LayerType::SlidingAttention => Mask::Sliding(tc.sliding_window),
            G4LayerType::FullAttention if cfg.block_bidirectional() => Mask::BlockBidirectional,
            G4LayerType::FullAttention => Mask::Causal,
        };
        let a = attention_rows(&qq, rows, &kk, &vv, t, g.heads, g.kv_heads, g.head_dim, 1.0, lay, mask);
        let o = matmul(&a, n, &self.lin(i, "self_attn.o_proj")?, true);
        let on = rms_norm(&o, h, Some(&self.vecw(i, "post_attention_layernorm.weight")?), eps);
        Ok(hn_rows.iter().enumerate().map(|(j, _)| bf(x[rows[j / h] * h + j % h] + on[j])).collect())
    }

    /// The dense MLP's gate/up output `[T, 2I]` (gate columns first): NVFP4 QDQ of `pre_feedforward_layernorm(h)`.
    pub fn mlp_gate_up(&self, i: usize, hres: &[f32]) -> Result<Vec<f32>> {
        let (t, h, it) = (self.t, self.h(), self.cfg.text_config.intermediate_size);
        let xn = rms_norm(hres, h, Some(&self.vecw(i, "pre_feedforward_layernorm.weight")?), self.eps());
        let gate = self.q(&xn, t, &self.lin(i, "mlp.gate_proj")?);
        let up = self.q(&xn, t, &self.lin(i, "mlp.up_proj")?);
        let mut gu = vec![0f32; t * 2 * it];
        for r in 0..t {
            gu[r * 2 * it..r * 2 * it + it].copy_from_slice(&gate[r * it..(r + 1) * it]);
            gu[r * 2 * it + it..(r + 1) * 2 * it].copy_from_slice(&up[r * it..(r + 1) * it]);
        }
        Ok(gu)
    }

    /// The dense MLP's output from its gate/up output.
    pub fn mlp_down(&self, i: usize, gu: &[f32]) -> Result<Vec<f32>> {
        let act = gelu_mul(gu, self.cfg.text_config.intermediate_size);
        Ok(self.q(&act, self.t, &self.lin(i, "mlp.down_proj")?))
    }

    /// The routing of every token: expert ids and weights in top-k order.
    pub fn route(&self, i: usize, hres: &[f32]) -> Result<Vec<(Vec<usize>, Vec<f32>)>> {
        let (cfg, t, h, eps) = (self.cfg, self.t, self.h(), self.eps());
        let tc = &cfg.text_config;
        let rscale = self.vecw(i, "router.scale")?;
        let root = cfg.router_root_scale();
        let rin: Vec<f32> = hres
            .par_chunks(h)
            .flat_map_iter(|row| {
                let n = rms_norm_row(row, None, eps);
                n.into_iter().zip(rscale.clone()).map(move |(a, s)| bf(bf(a * s) * root)).collect::<Vec<_>>()
            })
            .collect();
        let rl = matmul(&rin, t, &self.lin(i, "router.proj")?, true);
        let pes = self.vecw(i, "router.per_expert_scale")?;
        let ne = tc.num_experts;
        Ok((0..t).map(|r| route(&rl[r * ne..(r + 1) * ne], tc.top_k_experts, &pes)).collect())
    }

    /// The MoE output from the residual `h` (routing included).
    pub fn moe(&self, i: usize, hres: &[f32]) -> Result<Vec<f32>> {
        let routes = self.route(i, hres)?;
        let (t, h, eps) = (self.t, self.h(), self.eps());
        let tc = &self.cfg.text_config;
        let xe = rms_norm(hres, h, Some(&self.vecw(i, "pre_feedforward_layernorm_2.weight")?), eps);
        let mi = tc.moe_intermediate_size;
        let mut contrib: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        for e in 0..tc.num_experts {
            let toks: Vec<usize> = (0..t).filter(|&r| routes[r].0.contains(&e)).collect();
            if toks.is_empty() {
                continue;
            }
            let xs: Vec<f32> = toks.iter().flat_map(|&r| xe[r * h..(r + 1) * h].to_vec()).collect();
            let n = toks.len();
            let ge = self.q(&xs, n, &self.lin(i, &format!("experts.{e}.gate_proj"))?);
            let ue = self.q(&xs, n, &self.lin(i, &format!("experts.{e}.up_proj"))?);
            let mut gue = vec![0f32; n * 2 * mi];
            for r in 0..n {
                gue[r * 2 * mi..r * 2 * mi + mi].copy_from_slice(&ge[r * mi..(r + 1) * mi]);
                gue[r * 2 * mi + mi..(r + 1) * 2 * mi].copy_from_slice(&ue[r * mi..(r + 1) * mi]);
            }
            let ye = self.q(&gelu_mul(&gue, mi), n, &self.lin(i, &format!("experts.{e}.down_proj"))?);
            // Each (token, slot) contribution `f32(y) · w`, summed per token in slot (top-k) order below.
            for (j, &r) in toks.iter().enumerate() {
                let slot = routes[r].0.iter().position(|&x| x == e).unwrap();
                let w = routes[r].1[slot];
                contrib.push((r, slot, ye[j * h..(j + 1) * h].iter().map(|&v| v * w).collect()));
            }
        }
        contrib.sort_by_key(|(r, slot, _)| (*r, *slot));
        let mut acc = vec![0f32; t * h];
        for (r, _, v) in contrib {
            for (a, b) in acc[r * h..(r + 1) * h].iter_mut().zip(v) {
                *a += b;
            }
        }
        Ok(acc.iter().map(|&v| bf(v)).collect())
    }

    /// The layer end: post norms, residual add, `layer_scalar`.
    pub fn layer_end(&self, i: usize, hres: &[f32], mlp: &[f32], moe: &[f32]) -> Result<Vec<f32>> {
        let (t, h, eps) = (self.t, self.h(), self.eps());
        let w1 = self.vecw(i, "post_feedforward_layernorm_1.weight")?;
        let w2 = self.vecw(i, "post_feedforward_layernorm_2.weight")?;
        let wf = self.vecw(i, "post_feedforward_layernorm.weight")?;
        let ls = self.src.f32s(&format!("{LM}.layers.{i}.layer_scalar"))?[0];
        let mut nx = vec![0f32; t * h];
        nx.par_chunks_mut(h).enumerate().for_each(|(r, o)| {
            let h1 = rms_norm_row(&mlp[r * h..(r + 1) * h], Some(&w1), eps);
            let h2 = rms_norm_row(&moe[r * h..(r + 1) * h], Some(&w2), eps);
            let m: Vec<f32> = h1.iter().zip(&h2).map(|(a, b)| bf(a + b)).collect();
            let y = rms_norm_row(&m, Some(&wf), eps);
            for c in 0..h {
                o[c] = bf(bf(hres[r * h + c] + y[c]) * ls);
            }
        });
        Ok(nx)
    }

    /// Softcapped slot logits of the answer rows from the residual after the last layer.
    pub fn readout(&self, x: &[f32], batch: &DecisionBatch, slot_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let (h, eps) = (self.h(), self.eps());
        let fnorm = self.src.f32s(&format!("{LM}.norm.weight"))?;
        let head = self.src.rows(&format!("{LM}.embed_tokens.weight"), slot_ids)?;
        let cap = self.cfg.softcap();
        Ok(batch
            .answer_rows
            .iter()
            .map(|&r| {
                let hs = rms_norm_row(&x[r as usize * h..(r as usize + 1) * h], Some(&fnorm), eps);
                (0..slot_ids.len())
                    .map(|s| {
                        let l: f64 = hs.iter().zip(&head[s * h..(s + 1) * h]).map(|(a, b)| *a as f64 * *b as f64).sum();
                        ((l as f32) / cap).tanh() * cap
                    })
                    .collect()
            })
            .collect())
    }
}

/// Run the decoder over `batch`; `slot_ids` are the readout rows of the (tied) embedding. `perturb`: flip one bf16
/// ulp of every 97th embedding output (a noise probe of the forward's sensitivity). `exact`: NVFP4 GEMMs with the
/// GPU kernels' numerics ([`Stages::exact`]) instead of the QDQ reference's.
pub fn forward_with(cfg: &Gemma4Config, src: &G4Source, batch: &DecisionBatch, slot_ids: &[u32], keep_layers: bool,
                    perturb: bool, exact: bool) -> Result<CpuOut> {
    let mut st = Stages::new(cfg, src, batch);
    st.exact = exact;
    let mut x = st.embed(batch)?;
    if perturb {
        for i in (0..x.len()).step_by(97) {
            x[i] = bf16::from_bits(bf16::from_f32(x[i]).to_bits().wrapping_add(1)).to_f32();
        }
    }
    let mut taps = Vec::new();
    for i in 0..cfg.text_config.num_hidden_layers {
        let hres = st.attn(i, &x)?;
        let gu = st.mlp_gate_up(i, &hres)?;
        let mlp = st.mlp_down(i, &gu)?;
        let moe = st.moe(i, &hres)?;
        x = st.layer_end(i, &hres, &mlp, &moe)?;
        if keep_layers {
            taps.push((format!("mid{i}"), hres));
            taps.push((format!("gu{i}"), gu));
            taps.push((format!("mlp{i}"), mlp));
            taps.push((format!("moe{i}"), moe));
            taps.push((format!("layer{i}"), x.clone()));
        }
    }
    Ok(CpuOut { logits: st.readout(&x, batch, slot_ids)?, taps })
}

/// [`forward_with`] without perturbation.
pub fn forward(cfg: &Gemma4Config, src: &G4Source, batch: &DecisionBatch, slot_ids: &[u32], keep_layers: bool)
    -> Result<CpuOut> {
    forward_with(cfg, src, batch, slot_ids, keep_layers, false, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gemma4::testmodel::{self, TinySpec};

    /// The CPU reference on a tiny random checkpoint: finite logits, and a request alone gives the same logits as
    /// packed with others (its arithmetic is row-local and masks come from the tree).
    #[test]
    fn tiny_forward_is_finite_and_packing_invariant() {
        let dir = std::env::temp_dir().join(format!("sysone-g4-cpuref-{}", std::process::id()));
        let spec = TinySpec { experts: 8, top_k: 2, full: vec![false, true], ..TinySpec::default() };
        testmodel::write(&dir, &spec, 42).unwrap();
        let cfg = Gemma4Config::load(&dir).unwrap();
        let src = G4Source::open(&dir).unwrap();
        let slots: Vec<u32> = (100..110).collect();
        let ids = |n: usize, s: u32| (0..n as u32).map(|i| (i * 37 + s) % spec.vocab as u32).collect::<Vec<u32>>();
        let (p1, s1, s2, p2, s3) = (ids(40, 1), ids(5, 2), ids(30, 3), ids(9, 4), ids(12, 5));
        let mut packed = DecisionBatch::default();
        packed.push_request(&p1, &[(&s1, 10), (&s2, 10)]).unwrap();
        packed.push_request(&p2, &[(&s3, 10)]).unwrap();
        let mut alone = DecisionBatch::default();
        alone.push_request(&p2, &[(&s3, 10)]).unwrap();
        let a = forward(&cfg, &src, &packed, &slots, true).unwrap();
        let b = forward(&cfg, &src, &alone, &slots, false).unwrap();
        assert!(a.logits.iter().flatten().all(|x| x.is_finite()));
        assert_eq!(a.taps.len(), 10);
        assert_eq!(a.logits[2], b.logits[0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The reference's two SDPA calls written out as transformers makes them, independently of [`Layout`]: the prefix
    /// forward over keys `0..P`, and the suffix forward over the sliding cache's last `W - 1` prefix keys (all of them
    /// for a full layer) followed by the suffix, keys indexed from 0 in call order; blocks of 64 (no mask:
    /// FlashAttention, only for a sliding prefix forward with P < W) or 128 call indices. [`attention`] must equal it
    /// bit for bit, which pins the block origin (`P - W + 1` for a sliding suffix row with `P >= W`) and the
    /// FlashAttention threshold (`P < W`, `_ignore_causal_mask_sdpa`'s `kv_length >= local_attention_size`).
    #[test]
    fn attention_blocks_follow_the_reference_calls() {
        const L2E: f32 = std::f32::consts::LOG2_E;
        // one query head row over keys given in call order (position, key, value); bf16 P, fp32 sums
        let call = |q: &[f32], keys: &[(u32, &[f32], &[f32])], qpos: u32, w: Option<usize>, sb: usize| -> Vec<f32> {
            let d = q.len();
            let vis = |kp: u32| kp <= qpos && w.is_none_or(|w| (kp as i64) > qpos as i64 - w as i64);
            let (mut m, mut l, mut acc) = (-1.0e30f32, 0f32, vec![0f32; d]);
            for blk in keys.chunks(sb) {
                let sc: Vec<Option<f32>> = blk
                    .iter()
                    .map(|(kp, k, _)| vis(*kp).then(|| q.iter().zip(*k).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32))
                    .collect();
                if sc.iter().all(|x| x.is_none()) {
                    continue;
                }
                let m_blk = sc.iter().flatten().cloned().fold(-1.0e30f32, f32::max);
                let m_new = m.max(m_blk * L2E);
                let alpha = (m - m_new).exp2();
                let p: Vec<f32> = sc.iter().map(|x| x.map_or(0.0, |x| (x * L2E - m_new).exp2())).collect();
                l = l * alpha + p.iter().sum::<f32>();
                for j in 0..d {
                    let pv: f64 = p.iter().zip(blk).map(|(pp, (_, _, v))| bf(*pp) as f64 * v[j] as f64).sum();
                    acc[j] = (acc[j] as f64 * alpha as f64 + pv as f32 as f64) as f32;
                }
                m = m_new;
            }
            acc.iter().map(|a| bf(a / l)).collect()
        };
        let d = 8;
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            bf(((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0)
        };
        let w = 200usize;
        for (plen, slen) in [(w - 2, 90), (w - 1, 90), (w, 90), (w + 77, 90), (2 * w + 5, 150), (60, 100)] {
            let mut b = DecisionBatch::default();
            b.push_request(&vec![1; plen], &[(&vec![2; slen], 2)]).unwrap();
            let lay = Layout::new(&b);
            let t = b.num_tokens();
            let q: Vec<f32> = (0..t * d).map(|_| rnd()).collect();
            let k: Vec<f32> = (0..t * d).map(|_| rnd()).collect();
            let v: Vec<f32> = (0..t * d).map(|_| rnd()).collect();
            let row = |a: &[f32], r: usize| a[r * d..(r + 1) * d].to_vec();
            let kv: Vec<(u32, Vec<f32>, Vec<f32>)> = (0..t).map(|r| (lay.pos[r], row(&k, r), row(&v, r))).collect();
            for (mask, win) in [(Mask::Sliding(w), Some(w)), (Mask::Causal, None)] {
                let got = attention(&q, &k, &v, t, 1, 1, d, 1.0, &lay, mask);
                for r in 0..t {
                    let (keys, sb): (Vec<_>, usize) = if r < plen {
                        let flash = win.is_some_and(|w| plen < w);
                        (kv[..plen].iter().collect(), if flash { 64 } else { 128 })
                    } else {
                        let first = win.map_or(0, |w| plen.saturating_sub(w - 1));
                        (kv[first..].iter().collect(), 128)
                    };
                    let keys: Vec<(u32, &[f32], &[f32])> = keys.iter().map(|(p, k, v)| (*p, &k[..], &v[..])).collect();
                    let want = call(&row(&q, r), &keys, lay.pos[r], win, sb);
                    assert_eq!(&got[r * d..(r + 1) * d], &want[..], "P {plen} {mask:?} row {r}");
                }
            }
        }
    }
}
