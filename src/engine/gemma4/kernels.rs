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
//! **NVFP4 GEMM numerics** ([`Nvfp4Numerics`], `SYSONE_G4_FP4_GEMM`). `qdq` (the default): the QDQ reference's
//! arithmetic (compressed-tensors `run_compressed=False`, docs/R1.md): the activation rows and the weight are each
//! dequantized to bf16 (`bf16(e2m1 · (s8 / global_scale))`, [`gk::dequant_nvfp4`]; the weight per call, into a
//! scratch) and multiplied by a bf16 cuBLAS GEMM with fp32 accumulation and one pinned algorithm per weight shape
//! (row-independent, so batch-invariant). `fp4`: the block-scaled FP4 MMA (cuTile `Raw`), every product exact and
//! one `1/(igs·wgs)` epilogue scale; faster, but each operand differs from the reference's bf16-rounded one by up
//! to 2^-9, which FP4 activation rounding amplifies (docs/G0.md).
//!
//! Only the batch's real token rows are routed (the bucket's padding rows are skipped; their MoE output rows keep
//! stale values that no real row reads).

use crate::contract::DecisionBatch;
use crate::engine::gemm::{Blas, GemmMode};
use crate::engine::gemma4::config::{G4LayerType, Gemma4Config};
use crate::engine::gemma4::ops::G4Op;
use crate::engine::graph::tensor::{DevTensor, GraphDType};
use crate::engine::graph::{Bucket, GraphOp, Kernels, LayerWeight, Launch, TensorRef, WeightRef};
use crate::engine::weights::Linear;
use crate::kernels::gemma4::{self as gk, G4_WORK_FIELDS, G4AttnArgs, G4AttnPlan, G4AttnTiles, G4Mask};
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

struct BucketState {
    sliding: Work,
    full: Work,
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
    /// The QDQ reference's: bf16-dequantized operands, bf16 GEMM (the default).
    Qdq,
    /// The block-scaled FP4 MMA.
    Fp4,
}

impl Nvfp4Numerics {
    pub fn name(self) -> &'static str {
        match self {
            Self::Qdq => "qdq",
            Self::Fp4 => "fp4",
        }
    }

    /// `$SYSONE_G4_FP4_GEMM` (`qdq` or `fp4`), default `qdq`.
    pub fn from_env() -> Result<Self> {
        match std::env::var("SYSONE_G4_FP4_GEMM").as_deref() {
            Err(_) | Ok("") | Ok("qdq") => Ok(Self::Qdq),
            Ok("fp4") => Ok(Self::Fp4),
            Ok(other) => bail!("SYSONE_G4_FP4_GEMM={other:?}: expected qdq or fp4"),
        }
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
    dummy_f32: DevTensor,
    buckets: HashMap<Bucket, BucketState>,
    sliding_tiles: G4AttnTiles,
    full_tiles: G4AttnTiles,
    moe: Mutex<MoeScratch>,
    /// Real (unpadded) tokens of the staged batch: the rows the MoE routes.
    real_tokens: AtomicUsize,
    sms: usize,
}

// SAFETY: device buffers owned by this struct; the engine drives one step at a time from one thread.
unsafe impl Send for G4Kernels {}
unsafe impl Sync for G4Kernels {}

impl G4Kernels {
    pub fn new(stream: &Arc<Stream>, cfg: &Gemma4Config, max_tokens: usize, numerics: Nvfp4Numerics) -> Result<Self> {
        let t = &cfg.text_config;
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
            dummy_f32: DevTensor::zeros(stream, GraphDType::F32, &[16])?,
            buckets: HashMap::new(),
            sliding_tiles: G4AttnTiles::for_head_dim(sg.head_dim, sg.heads / sg.kv_heads),
            full_tiles: G4AttnTiles::for_head_dim(fg.head_dim, fg.heads / fg.kv_heads),
            moe: Mutex::new(MoeScratch::new(stream, max_tokens * t.top_k_experts, t.hidden_size, t.moe_intermediate_size)?),
            real_tokens: AtomicUsize::new(0),
            sms: stream.context().multiprocessor_count()? as usize,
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

    /// Device bytes of the MoE scratch for an engine whose largest bucket has `max_tokens` tokens.
    pub fn scratch_bytes_for(cfg: &Gemma4Config, max_tokens: usize, numerics: Nvfp4Numerics) -> usize {
        let t = &cfg.text_config;
        let (kmax, wmax) = Self::qdq_dims(cfg);
        let qdq = match numerics {
            Nvfp4Numerics::Qdq => 2 * (max_tokens.max(1) * kmax + wmax),
            Nvfp4Numerics::Fp4 => 0,
        };
        MoeScratch::bytes_for(max_tokens * t.top_k_experts, t.hidden_size, t.moe_intermediate_size) + qdq
    }

    pub fn scratch_bytes(&self) -> usize {
        let qdq = self.qdq.as_ref().and_then(|q| q.scratch.lock().ok().map(|s| s.x.bytes() + s.w.bytes())).unwrap_or(0);
        self.moe.lock().map(|m| m.bytes()).unwrap_or(0) + qdq
    }

    /// Allocate `b`'s work lists (idempotent).
    pub fn prepare(&mut self, b: Bucket, stream: &Arc<Stream>) -> Result<()> {
        if self.buckets.contains_key(&b) {
            return Ok(());
        }
        let ns = G4AttnPlan::max_items(b.tokens, b.segments, self.sliding_tiles.bm);
        let nf = G4AttnPlan::max_items(b.tokens, b.segments, self.full_tiles.bm);
        self.buckets.insert(b, BucketState { sliding: Work::new(stream, ns)?, full: Work::new(stream, nf)? });
        Ok(())
    }

    fn full_mask(&self) -> G4Mask {
        if self.cfg.block_bidirectional() { G4Mask::BlockBidirectional } else { G4Mask::Causal }
    }

    /// Rewrite `b`'s attention work lists for `batch` (previous step complete).
    pub fn update(&mut self, b: Bucket, batch: &DecisionBatch, stream: &Arc<Stream>) -> Result<()> {
        let rows = batch.num_tokens() * self.cfg.text_config.top_k_experts;
        let cap = self.moe.lock().map_err(|_| anyhow!("MoE scratch poisoned"))?.rows;
        ensure!(rows <= cap, "{} tokens route {rows} rows; the MoE scratch holds {cap}", batch.num_tokens());
        let window = self.cfg.text_config.sliding_window;
        let full_mask = self.full_mask();
        let (sbm, fbm) = (self.sliding_tiles.bm, self.full_tiles.bm);
        let st = self.buckets.get_mut(&b).with_context(|| format!("bucket {b:?} not prepared"))?;
        stream.context().bind_to_thread()?;
        st.sliding.upload(G4AttnPlan::new(&batch.segments, sbm, G4Mask::Sliding(window)), stream)?;
        st.full.upload(G4AttnPlan::new(&batch.segments, fbm, full_mask), stream)?;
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

    fn moe(&self, cx: &Launch, layer: usize, x: &DevTensor, idx: &DevTensor, w: &DevTensor, out: &DevTensor)
        -> Result<()> {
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
                let (g, d) = (v(gu)?.tile::<bf16>()?, self.dummy_f32.tile::<f32>()?);
                gk::gelu_mul_nvfp4(&qt, &st, &g, &d, false, igs, g.shape()[0] as usize)?
                    .execute(cx.exec)
                    .map_err(launch_err("g4_gelu_mul_nvfp4"))?;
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
                let (work, tiles, mask) = if geo.sliding {
                    (&st.sliding, self.sliding_tiles, G4Mask::Sliding(self.cfg.text_config.sliding_window))
                } else {
                    (&st.full, self.full_tiles, self.full_mask())
                };
                let (qt, kt, vt, ot) = (v(q)?, v(k)?, v(vv)?, v(out)?);
                for (n, x, c) in [("q", &qt, geo.q_cols()), ("k", &kt, geo.kv_cols()), ("v", &vt, geo.kv_cols()),
                                  ("out", &ot, geo.q_cols())] {
                    ensure!(x.is_contiguous() && x.cols() == c, "g4_attn {n}: {x:?}");
                }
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
                unsafe { gk::g4_attn(args, tiles)?.execute(cx.exec) }.map_err(launch_err("g4_attn"))?;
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
