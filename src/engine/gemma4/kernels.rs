//! The [`Kernels`] of the Gemma 4 forward (G0): the [`G4Op`]s on `crate::kernels::gemma4`, the NVFP4 GEMMs on the
//! cuTile `Raw` kernel with tiles chosen per projection shape, and the MoE.
//!
//! **MoE (correctness first).** Per layer: the routing (`idx [T, K]`) is copied to the host (a stream synchronize);
//! the host groups the `T·K` (token, slot) pairs by expert (expert-major, then token, then slot) and uploads the
//! row permutation, its inverse and each row's activation global scales; one kernel gathers and quantizes the rows
//! (each with its expert's gate/up `input_global_scale`); per expert with rows, one gate/up GEMM over its rows; one
//! GELU-tanh·mul + quantize over all rows (each with its expert's down scale); per expert one down GEMM; one kernel
//! sums each token's K outputs in top-k order in fp32. A row's arithmetic does not depend on which other rows share
//! its expert (fixed tiles, row-independent GEMM), so a branch's result does not depend on its batch. The host
//! synchronization makes the forward eager-only (no CUDA graph); G1 replaces this with device-side grouping.
//!
//! **NVFP4 GEMM numerics** ([`Nvfp4Numerics`], `SYSONE_G4_FP4_GEMM`). `fp4` (the default): the block-scaled FP4 MMA (cuTile `Raw`), every product exact and
//! one `1/(igs·wgs)` epilogue scale; each operand differs from the QDQ reference's bf16-rounded one by up to 2^-9,
//! which FP4 activation rounding amplifies (docs/G0.md), so it is gated against the bf16 reference (docs/B1.md).
//! `qdq`: the QDQ reference's
//! arithmetic (compressed-tensors `run_compressed=False`, docs/R1.md): the activation rows and the weight are each
//! dequantized to bf16 (`bf16(e2m1 · (s8 / global_scale))`, [`gk::dequant_nvfp4`]; the weight per call, into a
//! scratch) and multiplied by a bf16 cuBLAS GEMM with fp32 accumulation and one pinned algorithm per weight shape
//! (row-independent, so batch-invariant); it passes every `[groundhog]` gate but is slower and caches 42.5 GiB of
//! bf16 expert weights.
//!
//! Only the batch's real token rows are routed (the bucket's padding rows are skipped; their MoE output rows keep
//! stale values that no real row reads).

use crate::contract::DecisionBatch;
use crate::engine::gemm::{Blas, GemmMode};
use crate::engine::gemma4::config::{G4LayerType, Gemma4Config};
use crate::engine::gemma4::ops::G4Op;
use crate::engine::gemma4::weights::Gemma4Weights;
use crate::engine::graph::tensor::{DevTensor, GraphDType};
use crate::engine::graph::{Bucket, GraphOp, Kernels, LayerWeight, Launch, TensorRef, WeightRef};
use crate::engine::weights::Linear;
use crate::kernels::gemma4::{self as gk, G4_WORK_FIELDS, G4Attn1Tiles, G4AttnArgs, G4AttnPlan, G4AttnTiles, G4Mask};
use crate::kernels::nvfp4::{self, GemmKernel, GemmTiles, RawAlpha};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cuda_async::device_buffer::DevicePointer;
use cuda_async::device_operation::DeviceOp;
use cuda_core::{PinnedHostBuffer, Stream};
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::half::bf16;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn launch_err(what: &str) -> impl FnOnce(cuda_async::error::DeviceError) -> anyhow::Error + '_ {
    move |e| anyhow!("{what} launch: {e:?}")
}

fn dptr<T>(t: &DevTensor) -> DevicePointer<T> {
    // SAFETY: the address is a live device allocation held by the view's buffer.
    unsafe { DevicePointer::from_cu_deviceptr(t.ptr()) }
}

/// A view of a u32 metadata array as i32 (all values < 2^31).
fn as_i32(t: &DevTensor, n: usize) -> Result<DevTensor> {
    ensure!(t.numel() >= n, "{n} entries from an array of {}", t.numel());
    DevTensor::new(t.buf().clone(), t.offset(), GraphDType::I32, vec![n])
}

/// The NVFP4 GEMM tiles for an `[N, K]` projection whose output columns split at `split` (fused gate/up): the
/// largest of 128 / 64 that divides `N`, the split and `K` (cuTile tiles are powers of two).
pub fn gemm_tiles(n: usize, k: usize, split: usize) -> Result<GemmTiles> {
    let bn = [128, 64].into_iter().find(|b| n % b == 0 && split % b == 0)
        .with_context(|| format!("NVFP4 GEMM: N = {n} (split {split}) is not a multiple of 64"))?;
    let bk = [128, 64].into_iter().find(|b| k % b == 0).with_context(|| format!("NVFP4 GEMM: K = {k} not a multiple of 64"))?;
    Ok(GemmTiles { bm: 128, bn, bk, group_m: 8, blocks_per_sm: 0, kernel: GemmKernel::Raw })
}

struct Work {
    dev: DevTensor,
    host: PinnedHostBuffer<i32>,
    items: usize,
}

impl Work {
    fn new(stream: &Arc<Stream>, items: usize) -> Result<Self> {
        Ok(Work {
            dev: DevTensor::zeros(stream, GraphDType::I32, &[items * G4_WORK_FIELDS])?,
            host: PinnedHostBuffer::zeroed(stream.context(), items * G4_WORK_FIELDS)?,
            items,
        })
    }

    fn upload(&mut self, mut plan: G4AttnPlan, stream: &Arc<Stream>) -> Result<()> {
        ensure!(plan.num_items() <= self.items, "{} attention items over the bucket's {}", plan.num_items(), self.items);
        plan.pad_to(self.items);
        self.host.as_mut_slice().copy_from_slice(&plan.work);
        unsafe {
            cuda_core::memory::memcpy_htod_async(self.dev.ptr(), self.host.as_ptr(), plan.work.len() * 4,
                                                 stream.cu_stream())?
        };
        Ok(())
    }
}

/// How one work list is launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttnList {
    /// Every item, two-pass kernel ([`AttnKernel::Reference`]).
    TwoPass,
    /// The items whose reference key block is `sb`, single-pass kernel with that block
    /// ([`AttnKernel::ReferenceSinglePass`]).
    Block(usize),
    /// Every item, single-pass kernel with key block `bn` ([`AttnKernel::Fast`]).
    Fast(usize),
}

/// The work lists of one layer kind.
struct KindWork {
    lists: Vec<(AttnList, Work)>,
}

struct BucketState {
    sliding: KindWork,
    full: KindWork,
}

/// Which attention kernel runs (`SYSONE_G4_ATTN`; docs/G2.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKernel {
    /// The reference's SDPA numerics (G0): key blocks of 64 / 128 keys at the reference's key indices, the block
    /// maximum before P, bf16 P. Two-pass kernel [`gk::attn_kernels::g4_attn`] over 32-key sub-blocks. The default in
    /// both NVFP4 modes: retuned (G2) it is as fast as the fast kernel below on GB10, so neither mode trades the
    /// reference's numerics for speed.
    Reference,
    /// The same numerics with the single-pass kernel [`gk::attn_kernels::g4_attn1`] (one launch per block size;
    /// slower on GB10 with cuTile, kept for comparison).
    ReferenceSinglePass,
    /// G2's fast attention: one pass, online softmax per `bn` keys aligned to the key index (FlashAttention-2's
    /// algorithm, bf16 P), [`gk::attn_kernels::g4_attn1`] for every item. Not the default: measured no faster than
    /// the retuned reference kernel (docs/G2.md); kept for comparison and for later kernel work.
    Fast(usize),
}

/// Default key block of [`AttnKernel::Fast`].
pub const FAST_ATTN_BLOCK: usize = 16;

impl AttnKernel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::ReferenceSinglePass => "reference_single_pass",
            Self::Fast(_) => "fast",
        }
    }

    /// `$SYSONE_G4_ATTN` (`reference`, `reference1` or `fast`; `$SYSONE_G4_ATTN_BN` sets the fast key block); default
    /// `reference` in both NVFP4 modes.
    /// `$SYSONE_G4_ATTN_BN` is read (and checked) only for `fast`, the one kernel that uses it.
    pub fn from_env(_numerics: Nvfp4Numerics) -> Result<Self> {
        Self::parse(std::env::var("SYSONE_G4_ATTN").ok().as_deref(), std::env::var("SYSONE_G4_ATTN_BN").ok().as_deref())
    }

    /// [`AttnKernel::from_env`] for given `SYSONE_G4_ATTN` and `SYSONE_G4_ATTN_BN` values.
    pub fn parse(kernel: Option<&str>, bn: Option<&str>) -> Result<Self> {
        match kernel {
            None | Some("") | Some("reference") => Ok(Self::Reference),
            Some("reference1") => Ok(Self::ReferenceSinglePass),
            Some("fast") => {
                let bn = match bn {
                    None | Some("") => FAST_ATTN_BLOCK,
                    Some(v) => v.parse().with_context(|| format!("SYSONE_G4_ATTN_BN={v:?}"))?,
                };
                ensure!(bn.is_power_of_two() && (16..=128).contains(&bn), "SYSONE_G4_ATTN_BN={bn}: 16, 32, 64 or 128");
                Ok(Self::Fast(bn))
            }
            Some(other) => bail!("SYSONE_G4_ATTN={other:?}: expected reference, reference1 or fast"),
        }
    }
}

/// Device and pinned host buffers of the MoE, sized for `rows = max_tokens · K` routed rows.
struct MoeScratch {
    rows: usize,
    idx_host: PinnedHostBuffer<i32>,
    perm_host: PinnedHostBuffer<i32>,
    inv_host: PinnedHostBuffer<i32>,
    igs_gu_host: PinnedHostBuffer<f32>,
    igs_dn_host: PinnedHostBuffer<f32>,
    perm: DevTensor,
    inv: DevTensor,
    igs_gu: DevTensor,
    igs_dn: DevTensor,
    /// Gathered, quantized expert inputs `[rows, H/2]`, `[rows, H/16]`.
    xq: DevTensor,
    xs: DevTensor,
    /// Gate/up outputs `[rows, 2I]`.
    gu: DevTensor,
    /// Quantized GELU·mul `[rows, I/2]`, `[rows, I/16]`.
    aq: DevTensor,
    as_: DevTensor,
    /// Expert outputs `[rows, H]`.
    y: DevTensor,
}

impl MoeScratch {
    fn new(stream: &Arc<Stream>, rows: usize, h: usize, inter: usize) -> Result<Self> {
        let ctx = stream.context();
        let r = rows.max(1);
        Ok(MoeScratch {
            rows: r,
            idx_host: PinnedHostBuffer::zeroed(ctx, r)?,
            perm_host: PinnedHostBuffer::zeroed(ctx, r)?,
            inv_host: PinnedHostBuffer::zeroed(ctx, r)?,
            igs_gu_host: PinnedHostBuffer::zeroed(ctx, r)?,
            igs_dn_host: PinnedHostBuffer::zeroed(ctx, r)?,
            perm: DevTensor::zeros(stream, GraphDType::I32, &[r])?,
            inv: DevTensor::zeros(stream, GraphDType::I32, &[r])?,
            igs_gu: DevTensor::zeros(stream, GraphDType::F32, &[r])?,
            igs_dn: DevTensor::zeros(stream, GraphDType::F32, &[r])?,
            xq: DevTensor::zeros(stream, GraphDType::U8, &[r, h / 2])?,
            xs: DevTensor::zeros(stream, GraphDType::F8E4M3, &[r, h / 16])?,
            gu: DevTensor::zeros(stream, GraphDType::BF16, &[r, 2 * inter])?,
            aq: DevTensor::zeros(stream, GraphDType::U8, &[r, inter / 2])?,
            as_: DevTensor::zeros(stream, GraphDType::F8E4M3, &[r, inter / 16])?,
            y: DevTensor::zeros(stream, GraphDType::BF16, &[r, h])?,
        })
    }

    fn bytes(&self) -> usize {
        [&self.perm, &self.inv, &self.igs_gu, &self.igs_dn, &self.xq, &self.xs, &self.gu, &self.aq, &self.as_, &self.y]
            .iter()
            .map(|t| t.bytes())
            .sum()
    }

    /// Device bytes for `rows` routed rows (memory fitting).
    pub fn bytes_for(rows: usize, h: usize, inter: usize) -> usize {
        rows * (16 + h / 2 + h / 16 + 2 * 2 * inter + inter / 2 + inter / 16 + 2 * h)
    }
}

/// How the NVFP4 projections multiply (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4Numerics {
    /// The QDQ reference's: bf16-dequantized operands, bf16 GEMM.
    Qdq,
    /// The block-scaled FP4 MMA (the default).
    Fp4,
}

impl Nvfp4Numerics {
    pub fn name(self) -> &'static str {
        match self {
            Self::Qdq => "qdq",
            Self::Fp4 => "fp4",
        }
    }

    /// `$SYSONE_G4_FP4_GEMM` (`qdq` or `fp4`), default `fp4`.
    pub fn from_env() -> Result<Self> {
        match std::env::var("SYSONE_G4_FP4_GEMM").as_deref() {
            Ok("qdq") => Ok(Self::Qdq),
            Err(_) | Ok("") | Ok("fp4") => Ok(Self::Fp4),
            Ok(other) => bail!("SYSONE_G4_FP4_GEMM={other:?}: expected qdq or fp4"),
        }
    }
}

/// Which MoE implementation runs (`SYSONE_G4_MOE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoePath {
    /// G1: device-side routing and grouped GEMMs ([`gk::moe`]); no host synchronization (the default).
    Grouped,
    /// G0: routing copied to the host, one GEMM per expert (eager only; kept for comparison).
    Host,
}

impl MoePath {
    pub fn name(self) -> &'static str {
        match self {
            Self::Grouped => "grouped",
            Self::Host => "host",
        }
    }

    /// `$SYSONE_G4_MOE` (`grouped` or `host`), default `grouped`.
    pub fn from_env() -> Result<Self> {
        match std::env::var("SYSONE_G4_MOE").as_deref() {
            Err(_) | Ok("") | Ok("grouped") => Ok(Self::Grouped),
            Ok("host") => Ok(Self::Host),
            Ok(other) => bail!("SYSONE_G4_MOE={other:?}: expected grouped or host"),
        }
    }
}

/// With the QDQ numerics, whether the grouped MoE caches the experts' dequantized bf16 weights
/// (`SYSONE_G4_MOE_WEIGHTS=bf16`, the default: ≈ 45.7 GB more device memory for groundhog-1, bf16 GEMMs) or
/// dequantizes them inside the GEMM (`fp4`: no extra memory, slower).
pub fn moe_bf16_cache(numerics: Nvfp4Numerics) -> Result<bool> {
    let cache = match std::env::var("SYSONE_G4_MOE_WEIGHTS").as_deref() {
        Err(_) | Ok("") | Ok("bf16") => true,
        Ok("fp4") => false,
        Ok(other) => bail!("SYSONE_G4_MOE_WEIGHTS={other:?}: expected bf16 or fp4"),
    };
    Ok(cache && numerics == Nvfp4Numerics::Qdq)
}

/// Per-layer `[E]` scale arrays of the grouped MoE, in this order.
const MOE_SCALES: usize = 8;
const S_IGS_GU: usize = 0;
const S_IGS_DN: usize = 1;
const S_ALPHA_LO: usize = 2;
const S_ALPHA_HI: usize = 3;
const S_ALPHA_DN: usize = 4;
const S_WGS_LO: usize = 5;
const S_WGS_HI: usize = 6;
const S_WGS_DN: usize = 7;

/// Tokens per MoE chunk (`SYSONE_G4_MOE_CHUNK`, default 32,768): a step of more tokens runs the grouped MoE over
/// consecutive chunks of this many tokens (G2, long buckets), so the routed-row scratch is bounded by the chunk, not
/// the bucket (at 131,072 tokens: 1.05M routed rows, 5.9 GB of bf16 expert outputs) and every grouped-row index
/// stays far below 2^31. Bit-identical to one pass: every MoE row is computed from its own token alone (module docs
/// of [`gk::moe`]).
pub fn moe_chunk_tokens() -> Result<usize> {
    match std::env::var("SYSONE_G4_MOE_CHUNK").as_deref() {
        Err(_) | Ok("") => Ok(32768),
        Ok(v) => {
            let n: usize = v.parse().with_context(|| format!("SYSONE_G4_MOE_CHUNK={v:?}"))?;
            ensure!(n >= 256 && n % 256 == 0, "SYSONE_G4_MOE_CHUNK={n}: a multiple of 256");
            Ok(n)
        }
    }
}

/// Device state of the grouped MoE ([`gk::moe::run_moe`]): scratch for one chunk of the largest bucket
/// ([`moe_chunk_tokens`]) and every layer's per-expert scales.
struct GroupedMoe {
    shape: gk::moe::MoeShape,
    /// Tokens per chunk; scratch holds `min(largest bucket, chunk)` tokens.
    chunk: usize,
    /// One header per chunk (`[16]` i32: the chunk's real tokens), for buckets larger than `chunk`.
    chunk_hdr: Vec<DevTensor>,
    counts: DevTensor,
    rank: DevTensor,
    inv: DevTensor,
    off: DevTensor,
    cnt: DevTensor,
    ntiles: DevTensor,
    tile_expert: DevTensor,
    perm: DevTensor,
    tq: DevTensor,
    ts: DevTensor,
    /// Per layer: the gate/up input scale when every expert shares it.
    shared_igs: Vec<Option<f32>>,
    xq: DevTensor,
    xs: DevTensor,
    gu: DevTensor,
    aq: DevTensor,
    as_: DevTensor,
    y: DevTensor,
    /// `[layers · MOE_SCALES · E]` f32.
    scales: DevTensor,
    /// QDQ numerics with cached weights (`SYSONE_G4_MOE_WEIGHTS=bf16`, the default for `qdq`): per layer every
    /// expert's dequantized `[gate; up]` `[E·2I, H]` and `down` `[E·H, I]` (bf16, compressed-tensors' `_dequantize`),
    /// and the QDQ activation scratch `[T, H]`, `[rows, I]`.
    bf16_weights: Vec<(DevTensor, DevTensor)>,
    tdq: Option<DevTensor>,
    adq: Option<DevTensor>,
}

impl GroupedMoe {
    fn shape(cfg: &Gemma4Config) -> Result<gk::moe::MoeShape> {
        let t = &cfg.text_config;
        gk::moe::MoeShape::new(t.num_experts, t.top_k_experts, t.hidden_size, t.moe_intermediate_size)
    }

    /// Device bytes of the scratch for a largest bucket of `tokens` tokens (chunks of `chunk`) and, with `bf16`, of
    /// the cached weights of `layers` layers.
    fn bytes_for(sh: &gk::moe::MoeShape, tokens: usize, chunk: usize, bf16: bool, layers: usize) -> usize {
        let hdr = if tokens > chunk { tokens.div_ceil(chunk) * 64 } else { 0 };
        let tokens = tokens.min(chunk);
        let rows = sh.rows(tokens);
        let (h, i, e) = (sh.hidden, sh.inter, sh.experts);
        let cache = if bf16 { layers * e * 3 * h * i * 2 + tokens * h * 2 + rows * i * 2 } else { 0 };
        4 * (3 * e + 16 + rows / sh.bm + rows + 2 * tokens * sh.top_k) + tokens * (h / 2 + h / 16)
            + rows * (h / 2 + h / 16 + 2 * 2 * i + i / 2 + i / 16 + 2 * h) + cache + hdr
    }

    fn new(stream: &Arc<Stream>, cfg: &Gemma4Config, w: &Gemma4Weights, tokens: usize, bf16: bool) -> Result<Self> {
        let mut sh = Self::shape(cfg)?;
        let t = &cfg.text_config;
        let (e, h, i, k) = (t.num_experts, t.hidden_size, t.moe_intermediate_size, t.top_k_experts);
        let chunk = moe_chunk_tokens()?;
        let chunk_hdr = if tokens > chunk {
            (0..tokens.div_ceil(chunk)).map(|_| DevTensor::zeros(stream, GraphDType::I32, &[16])).collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let tokens = tokens.min(chunk);
        let rows = sh.rows(tokens.max(1));
        let i32z = |n: usize| DevTensor::zeros(stream, GraphDType::I32, &[n]);
        let mut sv = Vec::with_capacity(w.layers.len() * MOE_SCALES * e);
        let mut shared = Vec::with_capacity(w.layers.len());
        for (li, l) in w.layers.iter().enumerate() {
            let m = &l.moe;
            ensure!(m.experts.len() == e, "layer {li}: {} experts, config says {e}", m.experts.len());
            let mut a = vec![vec![0f32; e]; MOE_SCALES];
            for (x, ex) in m.experts.iter().enumerate() {
                let wgs = |lin: &Linear| -> Result<Vec<f32>> {
                    let Linear::Nvfp4 { parts, .. } = lin else { bail!("layer {li} expert {x}: not NVFP4") };
                    parts.iter().map(|p| p.w_gs.context("NVFP4 part without weight_global_scale")).collect()
                };
                let (gu, dn) = (wgs(&ex.gate_up)?, wgs(&ex.down)?);
                ensure!(gu.len() == 2 && ex.gate_up.out_features() == 2 * i && dn.len() == 1,
                        "layer {li} expert {x}: gate/up parts {} ({} rows), down parts {}", gu.len(),
                        ex.gate_up.out_features(), dn.len());
                let alpha = |igs: f32, wgs: f32| (1.0f64 / (igs as f64 * wgs as f64)) as f32;
                let (ig, id) = (m.gate_up_igs[x], m.down_igs[x]);
                a[S_IGS_GU][x] = ig;
                a[S_IGS_DN][x] = id;
                a[S_ALPHA_LO][x] = alpha(ig, gu[0]);
                a[S_ALPHA_HI][x] = alpha(ig, gu[1]);
                a[S_ALPHA_DN][x] = alpha(id, dn[0]);
                a[S_WGS_LO][x] = gu[0];
                a[S_WGS_HI][x] = gu[1];
                a[S_WGS_DN][x] = dn[0];
            }
            let ig0 = m.gate_up_igs[0];
            shared.push(m.gate_up_igs.iter().all(|v| v.to_bits() == ig0.to_bits()).then_some(ig0));
            sv.extend(a.into_iter().flatten());
        }
        // One epilogue scale per expert when gate and up share every expert's (groundhog-1: they do).
        let shared_gu = (0..w.layers.len()).all(|l| {
            let o = l * MOE_SCALES * e;
            (0..e).all(|x| sv[o + S_ALPHA_LO * e + x].to_bits() == sv[o + S_ALPHA_HI * e + x].to_bits())
        });
        if shared_gu {
            sh = sh.shared_gate_up_scale();
        }
        // The bf16 weight cache's numerics need each layer's shared gate/up input scale (`MoeNumerics::Bf16`); a
        // checkpoint without one keeps the in-kernel QDQ GEMMs (same numerics) instead of allocating a cache it
        // cannot use.
        let wanted = bf16;
        let bf16 = wanted && shared.iter().all(Option::is_some);
        if wanted && !bf16 {
            eprintln!("sysone engine: gemma4 MoE: a layer has per-expert gate/up input scales; no bf16 expert weight \
                       cache, the QDQ grouped GEMMs dequantize inside the kernel");
        }
        let scales = DevTensor::alloc(stream.context(), GraphDType::F32, &[sv.len()])?;
        scales.copy_from_host(stream, &sv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(GroupedMoe {
            chunk,
            chunk_hdr,
            counts: i32z(e)?,
            rank: i32z(tokens.max(1) * k)?,
            inv: i32z(tokens.max(1) * k)?,
            off: i32z(e)?,
            cnt: i32z(e)?,
            ntiles: i32z(16)?,
            tile_expert: i32z(rows / sh.bm)?,
            perm: i32z(rows)?,
            tq: DevTensor::zeros(stream, GraphDType::U8, &[tokens.max(1), h / 2])?,
            ts: DevTensor::zeros(stream, GraphDType::F8E4M3, &[tokens.max(1), h / 16])?,
            shared_igs: shared,
            xq: DevTensor::zeros(stream, GraphDType::U8, &[rows, h / 2])?,
            xs: DevTensor::zeros(stream, GraphDType::F8E4M3, &[rows, h / 16])?,
            gu: DevTensor::zeros(stream, GraphDType::BF16, &[rows, 2 * i])?,
            aq: DevTensor::zeros(stream, GraphDType::U8, &[rows, i / 2])?,
            as_: DevTensor::zeros(stream, GraphDType::F8E4M3, &[rows, i / 16])?,
            y: DevTensor::zeros(stream, GraphDType::BF16, &[rows, h])?,
            scales,
            shape: sh,
            bf16_weights: if bf16 { Self::dequant_weights(stream, w, e, h, i)? } else { Vec::new() },
            tdq: if bf16 { Some(DevTensor::zeros(stream, GraphDType::BF16, &[tokens.max(1), h])?) } else { None },
            adq: if bf16 { Some(DevTensor::zeros(stream, GraphDType::BF16, &[rows, i])?) } else { None },
        })
    }

    /// Every layer's expert weights dequantized to bf16 (`gk::dequant_nvfp4`: compressed-tensors' `_dequantize`,
    /// per part with its own `weight_global_scale`).
    fn dequant_weights(stream: &Arc<Stream>, w: &Gemma4Weights, e: usize, h: usize, i: usize)
        -> Result<Vec<(DevTensor, DevTensor)>> {
        let mut out = Vec::with_capacity(w.layers.len());
        for (li, l) in w.layers.iter().enumerate() {
            let gu = DevTensor::alloc(stream.context(), GraphDType::BF16, &[e * 2 * i, h])
                .with_context(|| format!("layer {li}: bf16 expert gate/up cache"))?;
            let dn = DevTensor::alloc(stream.context(), GraphDType::BF16, &[e * h, i])
                .with_context(|| format!("layer {li}: bf16 expert down cache"))?;
            for (x, ex) in l.moe.experts.iter().enumerate() {
                for (lin, dst) in [(&ex.gate_up, gu.rows_view(x * 2 * i, 2 * i)?), (&ex.down, dn.rows_view(x * h, h)?)] {
                    let Linear::Nvfp4 { packed, scales, parts, .. } = lin else { bail!("layer {li}: expert not NVFP4") };
                    let mut r0 = 0;
                    for p in parts {
                        let wgs = p.w_gs.context("NVFP4 part without weight_global_scale")?;
                        unsafe {
                            let o = dst.rows_view(r0, p.rows)?.tile::<bf16>()?;
                            let (pt, st) = (packed.rows_view(r0, p.rows)?.tile::<f4e2m1fnx2>()?,
                                            scales.rows_view(r0, p.rows)?.tile::<f8e4m3fn>()?);
                            gk::dequant_nvfp4(&o, &pt, &st, wgs, p.rows)?
                                .sync_on(stream)
                                .map_err(|e| anyhow!("dequantizing layer {li} expert {x}: {e:?}"))?;
                        }
                        r0 += p.rows;
                    }
                }
            }
            out.push((gu, dn));
        }
        Ok(out)
    }

    fn bytes(&self) -> usize {
        [&self.counts, &self.rank, &self.inv, &self.off, &self.cnt, &self.ntiles, &self.tile_expert, &self.perm,
         &self.tq, &self.ts, &self.xq, &self.xs, &self.gu, &self.aq, &self.as_, &self.y, &self.scales]
            .iter()
            .map(|t| t.bytes())
            .sum::<usize>()
            + self.bf16_weights.iter().map(|(a, b)| a.bytes() + b.bytes()).sum::<usize>()
            + self.tdq.as_ref().map_or(0, |t| t.bytes())
            + self.adq.as_ref().map_or(0, |t| t.bytes())
            + self.chunk_hdr.iter().map(|t| t.bytes()).sum::<usize>()
    }

    fn scale(&self, layer: usize, which: usize) -> Result<DevTensor> {
        let e = self.shape.experts;
        DevTensor::new(self.scales.buf().clone(), self.scales.offset() + 4 * (layer * MOE_SCALES + which) * e,
                       GraphDType::F32, vec![e])
    }
}

/// Scratch of the QDQ GEMMs: the dequantized activation rows and weight of one call.
struct QdqScratch {
    x: DevTensor,
    w: DevTensor,
}

struct Qdq {
    blas: Blas,
    scratch: Mutex<QdqScratch>,
}

pub struct G4Kernels {
    cfg: Gemma4Config,
    qdq: Option<Qdq>,
    eps: f32,
    inv_freq_sliding: DevTensor,
    inv_freq_full: DevTensor,
    /// Stand-in for an unread weight / scale argument.
    dummy_bf16: DevTensor,
    buckets: HashMap<Bucket, BucketState>,
    attn: AttnKernel,
    sliding_tiles: G4AttnTiles,
    full_tiles: G4AttnTiles,
    sliding_tiles1: G4Attn1Tiles,
    full_tiles1: G4Attn1Tiles,
    moe: Mutex<MoeScratch>,
    grouped: Option<GroupedMoe>,
    /// Real (unpadded) tokens of the staged batch: the rows the MoE routes.
    real_tokens: AtomicUsize,
    sms: usize,
}

// SAFETY: device buffers owned by this struct; the engine drives one step at a time from one thread.
unsafe impl Send for G4Kernels {}
unsafe impl Sync for G4Kernels {}

impl G4Kernels {
    pub fn new(stream: &Arc<Stream>, cfg: &Gemma4Config, weights: &Gemma4Weights, max_tokens: usize,
               numerics: Nvfp4Numerics, path: MoePath) -> Result<Self> {
        let t = &cfg.text_config;
        let sms = stream.context().multiprocessor_count()? as usize;
        let (grouped, host_tokens) = match path {
            MoePath::Grouped => {
                (Some(GroupedMoe::new(stream, cfg, weights, max_tokens, moe_bf16_cache(numerics)?)?), 0)
            }
            MoePath::Host => (None, max_tokens),
        };
        let qdq = match numerics {
            Nvfp4Numerics::Fp4 => None,
            Nvfp4Numerics::Qdq => {
                let (kmax, wmax) = Self::qdq_dims(cfg);
                Some(Qdq {
                    blas: Blas::with_mode(stream, GemmMode::Pinned)?,
                    scratch: Mutex::new(QdqScratch {
                        x: DevTensor::zeros(stream, GraphDType::BF16, &[max_tokens.max(1) * kmax])?,
                        w: DevTensor::zeros(stream, GraphDType::BF16, &[wmax])?,
                    }),
                })
            }
        };
        let up_f32 = |v: Vec<f32>| -> Result<DevTensor> {
            let d = DevTensor::alloc(stream.context(), GraphDType::F32, &[v.len()])?;
            d.copy_from_host(stream, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            Ok(d)
        };
        let sg = cfg.geom(G4LayerType::SlidingAttention);
        let fg = cfg.geom(G4LayerType::FullAttention);
        Ok(G4Kernels {
            eps: t.rms_norm_eps as f32,
            inv_freq_sliding: up_f32(cfg.inv_freq(G4LayerType::SlidingAttention))?,
            inv_freq_full: up_f32(cfg.inv_freq(G4LayerType::FullAttention))?,
            dummy_bf16: DevTensor::zeros(stream, GraphDType::BF16, &[16])?,
            buckets: HashMap::new(),
            attn: AttnKernel::from_env(numerics)?,
            sliding_tiles: G4AttnTiles::for_head_dim(sg.head_dim, sg.heads / sg.kv_heads),
            full_tiles: G4AttnTiles::for_head_dim(fg.head_dim, fg.heads / fg.kv_heads),
            sliding_tiles1: G4Attn1Tiles::for_head_dim(sg.head_dim, sg.heads / sg.kv_heads)
                .with_env("SYSONE_G4_ATTN_TILES_SLIDING")?,
            full_tiles1: G4Attn1Tiles::for_head_dim(fg.head_dim, fg.heads / fg.kv_heads)
                .with_env("SYSONE_G4_ATTN_TILES_FULL")?,
            moe: Mutex::new(MoeScratch::new(stream, host_tokens * t.top_k_experts, t.hidden_size, t.moe_intermediate_size)?),
            grouped,
            real_tokens: AtomicUsize::new(0),
            sms,
            cfg: cfg.clone(),
            qdq,
        })
    }

    /// The largest `K` and `N·K` of the NVFP4 projections (dense gate/up and down, expert gate/up and down).
    fn qdq_dims(cfg: &Gemma4Config) -> (usize, usize) {
        let t = &cfg.text_config;
        let (h, i, mi) = (t.hidden_size, t.intermediate_size, t.moe_intermediate_size);
        (h.max(i).max(mi), (2 * i * h).max(h * i).max(2 * mi * h).max(h * mi))
    }

    pub fn numerics(&self) -> Nvfp4Numerics {
        if self.qdq.is_some() { Nvfp4Numerics::Qdq } else { Nvfp4Numerics::Fp4 }
    }

    /// Device bytes of the MoE scratch for an engine whose largest bucket has `max_tokens` tokens (an upper bound
    /// for a checkpoint without shared gate/up input scales, which gets no bf16 weight cache).
    pub fn scratch_bytes_for(cfg: &Gemma4Config, max_tokens: usize, numerics: Nvfp4Numerics, path: MoePath)
        -> Result<usize> {
        let t = &cfg.text_config;
        let (kmax, wmax) = Self::qdq_dims(cfg);
        let qdq = match numerics {
            Nvfp4Numerics::Qdq => 2 * (max_tokens.max(1) * kmax + wmax),
            Nvfp4Numerics::Fp4 => 0,
        };
        let moe = match path {
            MoePath::Host => MoeScratch::bytes_for(max_tokens * t.top_k_experts, t.hidden_size, t.moe_intermediate_size),
            MoePath::Grouped => GroupedMoe::bytes_for(&GroupedMoe::shape(cfg)?, max_tokens, moe_chunk_tokens()?,
                                                      moe_bf16_cache(numerics)?, t.num_hidden_layers)
                + t.num_hidden_layers * MOE_SCALES * t.num_experts * 4,
        };
        Ok(moe + qdq)
    }

    pub fn moe_path(&self) -> MoePath {
        if self.grouped.is_some() { MoePath::Grouped } else { MoePath::Host }
    }

    pub fn scratch_bytes(&self) -> usize {
        let qdq = self.qdq.as_ref().and_then(|q| q.scratch.lock().ok().map(|s| s.x.bytes() + s.w.bytes())).unwrap_or(0);
        self.moe.lock().map(|m| m.bytes()).unwrap_or(0) + qdq + self.grouped.as_ref().map_or(0, |g| g.bytes())
    }

    /// Allocate `b`'s work lists (idempotent).
    pub fn prepare(&mut self, b: Bucket, stream: &Arc<Stream>) -> Result<()> {
        if self.buckets.contains_key(&b) {
            return Ok(());
        }
        let ns = G4AttnPlan::max_items(b.tokens, b.segments, self.attn_bm(true));
        let nf = G4AttnPlan::max_items(b.tokens, b.segments, self.attn_bm(false));
        let st = match self.attn {
            AttnKernel::Reference => {
                BucketState { sliding: KindWork { lists: vec![(AttnList::TwoPass, Work::new(stream, ns)?)] },
                              full: KindWork { lists: vec![(AttnList::TwoPass, Work::new(stream, nf)?)] } }
            }
            AttnKernel::Fast(bn) => {
                BucketState { sliding: KindWork { lists: vec![(AttnList::Fast(bn), Work::new(stream, ns)?)] },
                              full: KindWork { lists: vec![(AttnList::Fast(bn), Work::new(stream, nf)?)] } }
            }
            AttnKernel::ReferenceSinglePass => {
                // A sliding layer's prefix items run FlashAttention's 64-key blocks while the prefix is shorter than
                // the window, every other item the memory-efficient kernel's 128 (`G4AttnPlan`); full layers only 128.
                let sl = vec![(AttnList::Block(gk::SDPA_FLASH_BLOCK), Work::new(stream, ns)?),
                              (AttnList::Block(gk::SDPA_EFFICIENT_BLOCK), Work::new(stream, ns)?)];
                BucketState { sliding: KindWork { lists: sl },
                              full: KindWork { lists: vec![(AttnList::Block(gk::SDPA_EFFICIENT_BLOCK), Work::new(stream, nf)?)] } }
            }
        };
        self.buckets.insert(b, st);
        Ok(())
    }

    pub fn attn_kernel(&self) -> AttnKernel {
        self.attn
    }

    fn attn_bm(&self, sliding: bool) -> usize {
        match (self.attn, sliding) {
            (AttnKernel::Reference, true) => self.sliding_tiles.bm,
            (AttnKernel::Reference, false) => self.full_tiles.bm,
            (_, true) => self.sliding_tiles1.bm,
            (_, false) => self.full_tiles1.bm,
        }
    }

    fn full_mask(&self) -> G4Mask {
        if self.cfg.block_bidirectional() { G4Mask::BlockBidirectional } else { G4Mask::Causal }
    }

    /// Rewrite `b`'s attention work lists for `batch` (previous step complete).
    pub fn update(&mut self, b: Bucket, batch: &DecisionBatch, stream: &Arc<Stream>) -> Result<()> {
        if self.grouped.is_none() {
            let rows = batch.num_tokens() * self.cfg.text_config.top_k_experts;
            let cap = self.moe.lock().map_err(|_| anyhow!("MoE scratch poisoned"))?.rows;
            ensure!(rows <= cap, "{} tokens route {rows} rows; the MoE scratch holds {cap}", batch.num_tokens());
        }
        let window = self.cfg.text_config.sliding_window;
        let full_mask = self.full_mask();
        let (sbm, fbm) = (self.attn_bm(true), self.attn_bm(false));
        let st = self.buckets.get_mut(&b).with_context(|| format!("bucket {b:?} not prepared"))?;
        stream.context().bind_to_thread()?;
        for (kw, plan) in [(&mut st.sliding, G4AttnPlan::new(&batch.segments, sbm, G4Mask::Sliding(window))),
                           (&mut st.full, G4AttnPlan::new(&batch.segments, fbm, full_mask))] {
            let n = plan.num_items();
            let mut covered = 0;
            for (kind, work) in kw.lists.iter_mut() {
                let p = match kind {
                    AttnList::Block(sb) => plan.with_block(*sb),
                    AttnList::TwoPass | AttnList::Fast(_) => plan.clone(),
                };
                covered += p.num_items();
                work.upload(p, stream)?;
            }
            ensure!(covered >= n, "attention items with a key block no work list takes ({covered} of {n})");
        }
        self.real_tokens.store(batch.num_tokens(), Ordering::SeqCst);
        Ok(())
    }

    fn gemm(&self, cx: &Launch, q: &DevTensor, s: &DevTensor, w: &Linear, out: &DevTensor) -> Result<()> {
        let Linear::Nvfp4 { packed, scales, parts, a_gs, gate_up_block, .. } = w else {
            bail!("gemm_nvfp4 on a bf16 projection");
        };
        ensure!(gate_up_block.is_none(), "interleaved gate/up weight");
        ensure!(q.is_contiguous() && s.is_contiguous() && out.is_contiguous(), "gemm_nvfp4 needs contiguous operands");
        let parts: Vec<(usize, f32)> = parts
            .iter()
            .map(|p| Ok((p.rows, p.w_gs.context("NVFP4 part without weight_global_scale")?)))
            .collect::<Result<_>>()?;
        if q.rows() == 0 {
            return Ok(());
        }
        if let Some(qdq) = &self.qdq {
            return Self::gemm_qdq(qdq, cx, q, s, packed, scales, &parts, *a_gs, w.in_features(), out);
        }
        let alpha = RawAlpha::for_parts(*a_gs, &parts)?;
        let tiles = gemm_tiles(w.out_features(), w.in_features(), alpha.split_n)?;
        unsafe {
            let (x, xs) = (Arc::new(q.tile::<f4e2m1fnx2>()?), Arc::new(s.tile::<f8e4m3fn>()?));
            let (wp, ws) = (Arc::new(packed.tile::<f4e2m1fnx2>()?), Arc::new(scales.tile::<f8e4m3fn>()?));
            let z = Arc::new(out.tile::<bf16>()?);
            nvfp4::gemm_raw_op(&x, &xs, &wp, &ws, alpha, z, tiles, self.sms)?
                .execute(cx.exec)
                .map(|_| ())
                .map_err(launch_err("gemm_nvfp4"))
        }
    }

    /// The QDQ reference's product (module docs): dequantize the activation rows and the weight (per part, with its
    /// own `weight_global_scale`) to bf16, then one pinned bf16 GEMM.
    #[allow(clippy::too_many_arguments)]
    fn gemm_qdq(qdq: &Qdq, cx: &Launch, q: &DevTensor, s: &DevTensor, packed: &DevTensor, scales: &DevTensor,
                parts: &[(usize, f32)], a_gs: f32, k: usize, out: &DevTensor) -> Result<()> {
        let (m, n) = (q.rows(), packed.rows());
        let sc = qdq.scratch.lock().map_err(|_| anyhow!("QDQ scratch poisoned"))?;
        ensure!(m * k <= sc.x.numel() && n * k <= sc.w.numel(), "QDQ GEMM [{m}x{k}]x[{n}x{k}] over the scratch");
        let xd = DevTensor::new(sc.x.buf().clone(), sc.x.offset(), GraphDType::BF16, vec![m, k])?;
        let wd = DevTensor::new(sc.w.buf().clone(), sc.w.offset(), GraphDType::BF16, vec![n, k])?;
        unsafe {
            let (o, qt, st) = (xd.tile::<bf16>()?, q.tile::<f4e2m1fnx2>()?, s.tile::<f8e4m3fn>()?);
            gk::dequant_nvfp4(&o, &qt, &st, a_gs, m)?.execute(cx.exec).map_err(launch_err("g4_dequant_nvfp4 x"))?;
        }
        let mut r0 = 0;
        for &(rows, wgs) in parts {
            unsafe {
                let o = wd.rows_view(r0, rows)?.tile::<bf16>()?;
                let (pt, st) = (packed.rows_view(r0, rows)?.tile::<f4e2m1fnx2>()?, scales.rows_view(r0, rows)?.tile::<f8e4m3fn>()?);
                gk::dequant_nvfp4(&o, &pt, &st, wgs, rows)?.execute(cx.exec).map_err(launch_err("g4_dequant_nvfp4 w"))?;
            }
            r0 += rows;
        }
        ensure!(r0 == n, "NVFP4 parts cover {r0} of {n} rows");
        qdq.blas.gemm_bf16(cx.stream, &xd, &wd, out)
    }

    fn a_gs(cx: &Launch, w: WeightRef) -> Result<f32> {
        match cx.weights.linear(w)? {
            Linear::Nvfp4 { a_gs, .. } => Ok(*a_gs),
            Linear::Bf16 { .. } => bail!("{w:?} is bf16; NVFP4 quantization needs an NVFP4 projection"),
        }
    }

    /// The grouped MoE ([`gk::moe::run_moe`]) of `layer`: routes the real tokens (`header[0]`) without a host
    /// synchronization; a step of more than `g.chunk` tokens runs it per chunk of `g.chunk` tokens (each chunk's
    /// header computed on the device from the step's), bit-identical to one pass.
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped(&self, g: &GroupedMoe, cx: &Launch, layer: usize, x: &DevTensor, idx: &DevTensor, w: &DevTensor,
                   out: &DevTensor) -> Result<()> {
        let header = as_i32(&cx.meta.header, 8)?;
        let t = x.rows();
        if t <= g.chunk {
            return self.moe_grouped_part(g, cx, layer, x, idx, w, out, &header);
        }
        let n = t.div_ceil(g.chunk);
        ensure!(n <= g.chunk_hdr.len(), "{t} tokens need {n} MoE chunks of {}; the engine has {}", g.chunk,
                g.chunk_hdr.len());
        for (c, hdr) in g.chunk_hdr.iter().take(n).enumerate() {
            let c0 = c * g.chunk;
            let m = (t - c0).min(g.chunk);
            unsafe {
                let (ht, st) = (hdr.tile::<i32>()?, header.tile::<i32>()?);
                gk::moe::moe_chunk_header(&ht, &st, c0, m)?.execute(cx.exec).map_err(launch_err("g4_moe_chunk_header"))?;
            }
            self.moe_grouped_part(g, cx, layer, &x.rows_view(c0, m)?, &idx.rows_view(c0, m)?, &w.rows_view(c0, m)?,
                                  &out.rows_view(c0, m)?, hdr)?;
        }
        Ok(())
    }

    /// [`Self::moe_grouped`] over `x`'s rows, the real ones being the first `header[0]`.
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_part(&self, g: &GroupedMoe, cx: &Launch, layer: usize, x: &DevTensor, idx: &DevTensor,
                        w: &DevTensor, out: &DevTensor, header: &DevTensor) -> Result<()> {
        let tc = &self.cfg.text_config;
        let (k, e) = (tc.top_k_experts, tc.num_experts);
        let mw = cx.weights.moe(layer)?;
        ensure!(mw.experts.len() == e, "layer {layer}: {} experts loaded, config says {e}", mw.experts.len());
        let t = x.rows();
        ensure!(idx.is_contiguous() && w.is_contiguous() && idx.cols() == k && idx.rows() == t && w.rows() == t,
                "routing {idx:?} {w:?} for {t} rows");
        ensure!(x.is_contiguous() && out.is_contiguous() && out.rows() == t, "moe x {x:?} out {out:?}");
        // The experts of a layer live in two buffers (`weights::load_experts`): expert 0's views start them.
        let (Linear::Nvfp4 { packed: gp, scales: gs, .. }, Linear::Nvfp4 { packed: dp, scales: ds, .. }) =
            (&mw.experts[0].gate_up, &mw.experts[0].down) else { bail!("layer {layer}: experts are not NVFP4") };
        let (h, i) = (tc.hidden_size, tc.moe_intermediate_size);
        let all = |v: &DevTensor, rows: usize, cols: usize, dt: GraphDType| -> Result<DevTensor> {
            ensure!(v.row_stride == cols && v.cols() == cols, "expert weight view {v:?}");
            DevTensor::new(v.buf().clone(), v.offset(), dt, vec![rows, cols])
        };
        let gp = all(gp, e * 2 * i, h / 2, GraphDType::U8)?;
        let gs = all(gs, e * 2 * i, h / 16, GraphDType::F8E4M3)?;
        let dp = all(dp, e * h, i / 2, GraphDType::U8)?;
        let ds = all(ds, e * h, i / 16, GraphDType::F8E4M3)?;
        ensure!(gp.buf().bytes() >= gp.offset() + gp.bytes() && dp.buf().bytes() >= dp.offset() + dp.bytes(),
                "layer {layer}: expert buffers smaller than {e} experts");
        let sc = |which| g.scale(layer, which);
        let (s_ig, s_id) = (sc(S_IGS_GU)?, sc(S_IGS_DN)?);
        let (s_lo, s_hi, s_dn) = match self.numerics() {
            Nvfp4Numerics::Fp4 => (sc(S_ALPHA_LO)?, sc(S_ALPHA_HI)?, sc(S_ALPHA_DN)?),
            Nvfp4Numerics::Qdq => (sc(S_WGS_LO)?, sc(S_WGS_HI)?, sc(S_WGS_DN)?),
        };
        let cached = g.bf16_weights.get(layer);
        ensure!(cached.is_some() || g.bf16_weights.is_empty(), "layer {layer}: no cached bf16 expert weights");
        unsafe {
            let (xt, it, wt, ht, ot) = (x.tile::<bf16>()?, idx.reshape(&[t * k])?.tile::<i32>()?,
                                        w.reshape(&[t * k])?.tile::<f32>()?, header.tile::<i32>()?, out.tile::<bf16>()?);
            let (gpt, gst, dpt, dst) = (gp.tile::<f4e2m1fnx2>()?, gs.tile::<f8e4m3fn>()?, dp.tile::<f4e2m1fnx2>()?,
                                        ds.tile::<f8e4m3fn>()?);
            let (igt, idt, lot, hit, dnt) = (s_ig.tile::<f32>()?, s_id.tile::<f32>()?, s_lo.tile::<f32>()?,
                                             s_hi.tile::<f32>()?, s_dn.tile::<f32>()?);
            let cached_t = match cached {
                Some((cg, cd)) => Some((cg.tile::<bf16>()?, cd.tile::<bf16>()?)),
                None => None,
            };
            let tdq = match &g.tdq {
                Some(d) => Some(d.rows_view(0, t)?.tile::<bf16>()?),
                None => None,
            };
            let adq = match &g.adq {
                Some(d) => Some(d.tile::<bf16>()?),
                None => None,
            };
            let ex = gk::moe::MoeExperts {
                gu_packed: &gpt,
                gu_scales: &gst,
                dn_packed: &dpt,
                dn_scales: &dst,
                igs_gu: &igt,
                igs_dn: &idt,
                shared_igs_gu: g.shared_igs[layer],
                gemm: match (self.numerics(), &cached_t) {
                    (Nvfp4Numerics::Fp4, _) => gk::moe::MoeNumerics::Fp4 { gu_lo: &lot, gu_hi: &hit, dn: &dnt },
                    (Nvfp4Numerics::Qdq, Some((cg, cd))) if g.shared_igs[layer].is_some() =>
                        gk::moe::MoeNumerics::Bf16 { gu: cg, dn: cd },
                    (Nvfp4Numerics::Qdq, _) => gk::moe::MoeNumerics::Qdq { gu_lo: &lot, gu_hi: &hit, dn: &dnt },
                },
            };
            let rk = t * k;
            let v1 = |d: &DevTensor, n: usize| d.reshape(&[d.numel()]).and_then(|v| v.rows_view(0, n));
            let (counts, rank, inv) = (g.counts.tile::<i32>()?, v1(&g.rank, rk)?.tile::<i32>()?, v1(&g.inv, rk)?.tile::<i32>()?);
            let (off, cnt, ntiles) = (g.off.tile::<i32>()?, g.cnt.tile::<i32>()?, g.ntiles.tile::<i32>()?);
            let (te, perm) = (g.tile_expert.tile::<i32>()?, g.perm.tile::<i32>()?);
            let (tq, ts) = (g.tq.rows_view(0, t)?.tile::<f4e2m1fnx2>()?, g.ts.rows_view(0, t)?.tile::<f8e4m3fn>()?);
            let (xq, xs, gu) = (g.xq.tile::<f4e2m1fnx2>()?, g.xs.tile::<f8e4m3fn>()?, g.gu.tile::<bf16>()?);
            let (aq, as_, y) = (g.aq.tile::<f4e2m1fnx2>()?, g.as_.tile::<f8e4m3fn>()?, g.y.tile::<bf16>()?);
            let scr = gk::moe::MoeScratchTiles {
                tq: &tq,
                ts: &ts,
                counts: &counts,
                rank: &rank,
                inv: &inv,
                off: &off,
                cnt: &cnt,
                ntiles: &ntiles,
                tile_expert: &te,
                perm: &perm,
                xq: &xq,
                xs: &xs,
                gu: &gu,
                aq: &aq,
                as_: &as_,
                y: &y,
                tdq: tdq.as_ref(),
                adq: adq.as_ref(),
            };
            gk::moe::run_moe(cx.exec, &g.shape, &xt, &it, &wt, &ht, &ot, &ex, &scr, &|l| cx.mark(l))
        }
    }

    fn moe(&self, cx: &Launch, layer: usize, x: &DevTensor, idx: &DevTensor, w: &DevTensor, out: &DevTensor)
        -> Result<()> {
        if let Some(g) = &self.grouped {
            return self.moe_grouped(g, cx, layer, x, idx, w, out);
        }
        let tc = &self.cfg.text_config;
        let (k, e) = (tc.top_k_experts, tc.num_experts);
        let mw = cx.weights.moe(layer)?;
        ensure!(mw.experts.len() == e, "layer {layer}: {} experts loaded, config says {e}", mw.experts.len());
        let t = self.real_tokens.load(Ordering::SeqCst).min(x.rows());
        if t == 0 {
            return Ok(());
        }
        let rows = t * k;
        let mut sc = self.moe.lock().map_err(|_| anyhow!("MoE scratch poisoned"))?;
        ensure!(rows <= sc.rows, "{rows} routed rows over the scratch's {}", sc.rows);
        ensure!(idx.is_contiguous() && w.is_contiguous() && idx.cols() == k, "routing {idx:?} {w:?}");
        let stream = cx.stream;
        // 1. Routing to the host.
        unsafe {
            cuda_core::memory::memcpy_dtoh_async(sc.idx_host.as_mut_ptr(), idx.ptr(), rows * 4, stream.cu_stream())?
        };
        stream.synchronize()?;
        // 2. Group by expert: expert-major, then token, then slot.
        let ids: Vec<i32> = sc.idx_host.as_slice()[..rows].to_vec();
        let mut counts = vec![0usize; e];
        for (i, &x) in ids.iter().enumerate() {
            ensure!(x >= 0 && (x as usize) < e, "layer {layer}: token {} slot {} routed to expert {x}", i / k, i % k);
            counts[x as usize] += 1;
        }
        let mut off = vec![0usize; e + 1];
        for j in 0..e {
            off[j + 1] = off[j] + counts[j];
        }
        let mut next = off.clone();
        {
            let (perm, inv) = (sc.perm_host.as_mut_slice().as_mut_ptr(), sc.inv_host.as_mut_slice().as_mut_ptr());
            let (gi, di) = (sc.igs_gu_host.as_mut_slice().as_mut_ptr(), sc.igs_dn_host.as_mut_slice().as_mut_ptr());
            for (i, &x) in ids.iter().enumerate() {
                let x = x as usize;
                let r = next[x];
                next[x] += 1;
                // SAFETY: r, i < rows <= the pinned buffers' length; the buffers are not aliased.
                unsafe {
                    *perm.add(r) = (i / k) as i32;
                    *inv.add(i) = r as i32;
                    *gi.add(r) = mw.gate_up_igs[x];
                    *di.add(r) = mw.down_igs[x];
                }
            }
        }
        unsafe {
            let s = stream.cu_stream();
            cuda_core::memory::memcpy_htod_async(sc.perm.ptr(), sc.perm_host.as_ptr(), rows * 4, s)?;
            cuda_core::memory::memcpy_htod_async(sc.inv.ptr(), sc.inv_host.as_ptr(), rows * 4, s)?;
            cuda_core::memory::memcpy_htod_async(sc.igs_gu.ptr(), sc.igs_gu_host.as_ptr(), rows * 4, s)?;
            cuda_core::memory::memcpy_htod_async(sc.igs_dn.ptr(), sc.igs_dn_host.as_ptr(), rows * 4, s)?;
        }
        let r = |d: &DevTensor| d.rows_view(0, rows);
        // 3. Gather + quantize with each row's expert's gate/up scale.
        unsafe {
            let (q, s) = (r(&sc.xq)?.tile::<f4e2m1fnx2>()?, r(&sc.xs)?.tile::<f8e4m3fn>()?);
            let (xt, pt, it) = (x.tile::<bf16>()?, sc.perm.rows_view(0, rows)?.tile::<i32>()?,
                                sc.igs_gu.rows_view(0, rows)?.tile::<f32>()?);
            gk::gather_quant(&q, &s, &xt, &pt, &it, rows)?.execute(cx.exec).map_err(launch_err("g4_gather_quant"))?;
        }
        // 4. Gate/up per expert.
        for j in 0..e {
            let n = counts[j];
            if n == 0 {
                continue;
            }
            let ex = &mw.experts[j];
            self.gemm(cx, &sc.xq.rows_view(off[j], n)?, &sc.xs.rows_view(off[j], n)?, &ex.gate_up,
                      &sc.gu.rows_view(off[j], n)?)?;
        }
        // 5. GELU-tanh · mul + quantize with each row's expert's down scale.
        unsafe {
            let (q, s) = (r(&sc.aq)?.tile::<f4e2m1fnx2>()?, r(&sc.as_)?.tile::<f8e4m3fn>()?);
            let (gu, it) = (r(&sc.gu)?.tile::<bf16>()?, sc.igs_dn.rows_view(0, rows)?.tile::<f32>()?);
            gk::gelu_mul_nvfp4(&q, &s, &gu, &it, true, 0.0, rows)?
                .execute(cx.exec)
                .map_err(launch_err("g4_gelu_mul_nvfp4"))?;
        }
        // 6. Down per expert.
        for j in 0..e {
            let n = counts[j];
            if n == 0 {
                continue;
            }
            let ex = &mw.experts[j];
            self.gemm(cx, &sc.aq.rows_view(off[j], n)?, &sc.as_.rows_view(off[j], n)?, &ex.down,
                      &sc.y.rows_view(off[j], n)?)?;
        }
        // 7. Combine in top-k order.
        unsafe {
            let (o, y) = (out.rows_view(0, t)?.tile::<bf16>()?, r(&sc.y)?.tile::<bf16>()?);
            let (inv, wt) = (sc.inv.rows_view(0, rows)?.tile::<i32>()?, w.reshape(&[w.numel()])?.tile::<f32>()?);
            gk::moe_combine(&o, &y, &inv, &wt, k, t)?.execute(cx.exec).map_err(launch_err("g4_moe_combine"))?;
        }
        Ok(())
    }
}

impl Kernels for G4Kernels {
    fn gemm_nvfp4(&self, cx: &Launch, q: &DevTensor, s: &DevTensor, w: &Linear, out: &DevTensor) -> Result<()> {
        self.gemm(cx, q, s, w, out)
    }

    fn profile_label(&self, op: &GraphOp) -> String {
        op.profile_label()
    }

    fn g4(&self, cx: &Launch, op: &G4Op, value: &dyn Fn(TensorRef) -> Result<DevTensor>) -> Result<()> {
        let v = |x: crate::engine::graph::ValueId| value(x.into());
        let wt = |w: WeightRef| cx.weights.tensor(w);
        let lw = |l: usize, s: LayerWeight| cx.weights.tensor(WeightRef::Layer(l, s));
        let eps = self.eps;
        match *op {
            G4Op::EmbedScale { scale, out } => {
                let o = v(out)?;
                let ids = as_i32(&cx.meta.token_ids, o.rows())?;
                unsafe {
                    let (ot, tt, it) = (o.tile::<bf16>()?, wt(WeightRef::Embed)?.tile::<bf16>()?, ids.tile::<i32>()?);
                    gk::embed_scale(&ot, &tt, &it, scale, o.rows())?.execute(cx.exec).map_err(launch_err("g4_embed_scale"))?;
                }
            }
            G4Op::ScaleRows { x, scale, out } => unsafe {
                let (o, xt) = (v(out)?.tile::<bf16>()?, v(x)?.tile::<bf16>()?);
                gk::scale_rows(&o, &xt, scale, xt.shape()[0] as usize)?.execute(cx.exec).map_err(launch_err("g4_scale_rows"))?;
            },
            G4Op::RmsNorm { x, w, out } => unsafe {
                let (o, xt, w) = (v(out)?.tile::<bf16>()?, value(x)?.tile::<bf16>()?, wt(w)?.tile::<bf16>()?);
                gk::rms_norm(&o, &xt, &w, true, xt.shape()[0] as usize, eps)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_rms_norm"))?;
            },
            G4Op::AddNorm { x, w, residual_out, .. } => unsafe {
                let (r, xt, w) = (v(residual_out)?.tile::<bf16>()?, v(x)?.tile::<bf16>()?, wt(w)?.tile::<bf16>()?);
                gk::add_norm(&r, &xt, &w, xt.shape()[0] as usize, eps)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_add_norm"))?;
            },
            G4Op::RmsNormNvfp4 { x, norm, w, q, s } => unsafe {
                let igs = Self::a_gs(cx, w)?;
                let (qt, st) = (v(q)?.tile::<f4e2m1fnx2>()?, v(s)?.tile::<f8e4m3fn>()?);
                let (xt, nw) = (v(x)?.tile::<bf16>()?, wt(norm)?.tile::<bf16>()?);
                gk::rms_norm_nvfp4(&qt, &st, &xt, &nw, igs, xt.shape()[0] as usize, eps)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_rms_norm_nvfp4"))?;
            },
            G4Op::GeluMulNvfp4 { gu, w, q, s } => unsafe {
                let igs = Self::a_gs(cx, w)?;
                let (qt, st) = (v(q)?.tile::<f4e2m1fnx2>()?, v(s)?.tile::<f8e4m3fn>()?);
                let g = v(gu)?.tile::<bf16>()?;
                gk::moe::gelu_quant_rows(&qt, &st, &g, igs, g.shape()[0] as usize)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_gelu_quant_rows"))?;
            },
            G4Op::HeadNormRope { layer, x, heads, head_dim, norm, rope, out } => {
                let xv = value(x)?;
                let o = v(out)?;
                let rows = xv.rows();
                ensure!(xv.cols() == heads * head_dim && o.is_contiguous() && o.rows() == rows, "head_norm_rope {xv:?} -> {o:?}");
                let pos = as_i32(&cx.meta.positions, rows)?;
                let inv = match self.cfg.text_config.layer_types[layer] {
                    G4LayerType::SlidingAttention => &self.inv_freq_sliding,
                    G4LayerType::FullAttention => &self.inv_freq_full,
                };
                let w = match norm {
                    Some(n) => wt(n)?,
                    None => &self.dummy_bf16,
                };
                unsafe {
                    let (wt, pt, it) = (w.tile::<bf16>()?, pos.tile::<i32>()?, inv.tile::<f32>()?);
                    gk::g4_head_norm_rope(dptr(&o), dptr(&xv), xv.row_stride.max(xv.cols()), rows, heads, head_dim, &wt,
                                          norm.is_some(), rope, &pt, &it, eps)?
                        .execute(cx.exec)
                        .map_err(launch_err("g4_head_norm_rope"))?;
                }
            }
            G4Op::Attn { layer, q, k, v: vv, out } => {
                let geo = self.cfg.layer_geom(layer);
                let st = self.buckets.get(&cx.bucket).with_context(|| format!("bucket {:?} not prepared", cx.bucket))?;
                let (kw, tiles, tiles1, mask) = if geo.sliding {
                    (&st.sliding, self.sliding_tiles, self.sliding_tiles1,
                     G4Mask::Sliding(self.cfg.text_config.sliding_window))
                } else {
                    (&st.full, self.full_tiles, self.full_tiles1, self.full_mask())
                };
                let (qt, kt, vt, ot) = (v(q)?, v(k)?, v(vv)?, v(out)?);
                for (n, x, c) in [("q", &qt, geo.q_cols()), ("k", &kt, geo.kv_cols()), ("v", &vt, geo.kv_cols()),
                                  ("out", &ot, geo.q_cols())] {
                    ensure!(x.is_contiguous() && x.cols() == c, "g4_attn {n}: {x:?}");
                }
                for (kind, work) in &kw.lists {
                    let args = G4AttnArgs {
                        out: dptr(&ot),
                        q: dptr(&qt),
                        k: dptr(&kt),
                        v: dptr(&vt),
                        work: dptr(&work.dev),
                        num_items: work.items,
                        heads: geo.heads,
                        kv_heads: geo.kv_heads,
                        head_dim: geo.head_dim,
                        scale: 1.0,
                        causal: mask.causal(),
                        window: mask.window(),
                    };
                    match *kind {
                        AttnList::TwoPass => {
                            unsafe { gk::g4_attn(args, tiles)?.execute(cx.exec) }.map_err(launch_err("g4_attn"))?;
                        }
                        AttnList::Block(bn) | AttnList::Fast(bn) => {
                            unsafe { gk::g4_attn1(args, tiles1, bn)?.execute(cx.exec) }.map_err(launch_err("g4_attn1"))?;
                        }
                    }
                }
            }
            G4Op::RouterNorm { layer, x, root, out } => unsafe {
                let (o, xt, sw) = (v(out)?.tile::<bf16>()?, v(x)?.tile::<bf16>()?,
                                   lw(layer, LayerWeight::RouterScale)?.tile::<bf16>()?);
                gk::router_norm(&o, &xt, &sw, root, xt.shape()[0] as usize, eps)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_router_norm"))?;
            },
            G4Op::RouterTopK { layer, logits, idx, w } => unsafe {
                let (it, wt2) = (v(idx)?.tile::<i32>()?, v(w)?.tile::<f32>()?);
                let (lt, pes) = (v(logits)?.tile::<bf16>()?, lw(layer, LayerWeight::PerExpertScale)?.tile::<bf16>()?);
                let k = it.shape()[1] as usize;
                gk::router_topk(&it, &wt2, &lt, &pes, k, lt.shape()[0] as usize)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_router_topk"))?;
            },
            G4Op::Moe { layer, x, idx, w, out } => self.moe(cx, layer, &v(x)?, &v(idx)?, &v(w)?, &v(out)?)?,
            G4Op::FfnOut { layer, mlp, moe, layer_scalar, residual_out, .. } => unsafe {
                let (r, a, b) = (v(residual_out)?.tile::<bf16>()?, v(mlp)?.tile::<bf16>()?, v(moe)?.tile::<bf16>()?);
                let w1 = lw(layer, LayerWeight::PostFfNorm1)?.tile::<bf16>()?;
                let w2 = lw(layer, LayerWeight::PostFfNorm2)?.tile::<bf16>()?;
                let w = lw(layer, LayerWeight::PostFfNorm)?.tile::<bf16>()?;
                gk::ffn_out(&r, &a, &b, &w1, &w2, &w, layer_scalar, r.shape()[0] as usize, eps)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_ffn_out"))?;
            },
            G4Op::PostAttn { layer, x, w, norm_ff, w_mlp, root, norm_ff2, q, s, rn, xe, residual_out, .. } => unsafe {
                let igs = Self::a_gs(cx, w_mlp)?;
                let (r, o, wp) = (v(residual_out)?.tile::<bf16>()?, v(x)?.tile::<bf16>()?, wt(w)?.tile::<bf16>()?);
                let (qt, st, wf) = (v(q)?.tile::<f4e2m1fnx2>()?, v(s)?.tile::<f8e4m3fn>()?, wt(norm_ff)?.tile::<bf16>()?);
                let (rnt, rs) = (v(rn)?.tile::<bf16>()?, lw(layer, LayerWeight::RouterScale)?.tile::<bf16>()?);
                let (xet, wf2) = (v(xe)?.tile::<bf16>()?, wt(norm_ff2)?.tile::<bf16>()?);
                gk::post_attn(&r, &o, &wp, &qt, &st, &wf, igs, &rnt, &rs, root, &xet, &wf2, r.shape()[0] as usize, eps)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_post_attn"))?;
            },
            G4Op::FfnOutNorm { layer, mlp, moe, layer_scalar, w_next, hn, residual_out, .. } => unsafe {
                let (r, a, b) = (v(residual_out)?.tile::<bf16>()?, v(mlp)?.tile::<bf16>()?, v(moe)?.tile::<bf16>()?);
                let w1 = lw(layer, LayerWeight::PostFfNorm1)?.tile::<bf16>()?;
                let w2 = lw(layer, LayerWeight::PostFfNorm2)?.tile::<bf16>()?;
                let w = lw(layer, LayerWeight::PostFfNorm)?.tile::<bf16>()?;
                let (h, wn) = (v(hn)?.tile::<bf16>()?, wt(w_next)?.tile::<bf16>()?);
                gk::ffn_out_norm(&r, &a, &b, &w1, &w2, &w, layer_scalar, &h, &wn, r.shape()[0] as usize, eps)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_ffn_out_norm"))?;
            },
            G4Op::GatherAnswers { src, out } => {
                let o = v(out)?;
                let idx = as_i32(&cx.meta.answer_rows, o.rows())?;
                unsafe {
                    let (ot, st, it) = (o.tile::<bf16>()?, v(src)?.tile::<bf16>()?, idx.tile::<i32>()?);
                    gk::gather_rows(&ot, &st, &it, o.rows())?.execute(cx.exec).map_err(launch_err("g4_gather_rows"))?;
                }
            }
            G4Op::Softcap { x, cap, out } => unsafe {
                let (o, xt) = (v(out)?.tile::<f32>()?, v(x)?.tile::<f32>()?);
                gk::softcap(&o, &xt, cap, xt.shape()[0] as usize)?.execute(cx.exec).map_err(launch_err("g4_softcap"))?;
            },
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `SYSONE_G4_ATTN_BN` matters (and is checked) only for the fast kernel.
    #[test]
    fn attn_kernel_choice() {
        assert_eq!(AttnKernel::parse(None, None).unwrap(), AttnKernel::Reference);
        assert_eq!(AttnKernel::parse(None, Some("garbage")).unwrap(), AttnKernel::Reference);
        assert_eq!(AttnKernel::parse(Some("reference1"), Some("7")).unwrap(), AttnKernel::ReferenceSinglePass);
        assert_eq!(AttnKernel::parse(Some("fast"), None).unwrap(), AttnKernel::Fast(FAST_ATTN_BLOCK));
        assert_eq!(AttnKernel::parse(Some("fast"), Some("32")).unwrap(), AttnKernel::Fast(32));
        assert!(AttnKernel::parse(Some("fast"), Some("7")).is_err() && AttnKernel::parse(Some("fast"), Some("x")).is_err());
        assert!(AttnKernel::parse(Some("other"), None).is_err());
    }
}
