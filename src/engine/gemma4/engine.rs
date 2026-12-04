//! The Gemma 4 GPU [`DecisionEngine`] (G0): the same step structure as [`GpuEngine`](crate::engine::gpu::GpuEngine)
//! (T buckets with one planned activation arena, the batch metadata upload, the slot readout into a pinned buffer,
//! splitting a batch that does not fit one step), with the Gemma 4 forward ([`forward::build`]) on [`G4Kernels`].
//!
//! With the grouped MoE (G1, the default) nothing in the forward synchronizes with the host, so in bucketed mode
//! the first step of each bucket runs eagerly and is then captured as a CUDA graph that later steps of the bucket
//! replay (`EngineOptions::cuda_graphs`, as elephant's [`GpuEngine`](crate::engine::gpu::GpuEngine)). G0's
//! host-synchronized MoE (`SYSONE_G4_MOE=host`) runs every step eagerly.

use crate::contract::{DecisionBatch, DecisionEngine, MAX_SLOTS, SlotLogits, StepLimits};
use crate::engine::config::WeightFormat;
use crate::engine::gemm::Blas;
use crate::engine::gemma4::config::Gemma4Config;
use crate::engine::gemma4::forward::{self, G4Forward};
use crate::engine::gemma4::kernels::{G4Kernels, MoePath, Nvfp4Numerics};
use crate::engine::gemma4::weights::Gemma4Weights;
use crate::engine::gpu::{EngineOptions, ExecutionMode, StepInfo, device_memory, split_batch};
use crate::engine::graph::tensor::GraphDType;
use crate::engine::graph::{Bucket, BucketGraphs, Executor, Profiler, StepShape, ValueId};
use crate::engine::loader::{Checkpoint, StreamOptions};
use crate::engine::meta::{MetaShape, MetaUploader};
use crate::engine::weights::LoadReport;
use anyhow::{Context as _, Result, bail, ensure};
use cuda_core::{Context, PinnedHostBuffer, Stream};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub struct Gemma4Engine {
    pub cfg: Gemma4Config,
    pub opts: EngineOptions,
    pub load_report: LoadReport,
    pub fwd: G4Forward,
    // Field order is drop order: buffers before the context.
    graphs: BucketGraphs,
    kernels: G4Kernels,
    meta: MetaUploader,
    host_logits: PinnedHostBuffer<f32>,
    blas: Blas,
    weights: Gemma4Weights,
    stream: Arc<Stream>,
    ctx: Arc<Context>,
    pub last: StepInfo,
    pub arch: String,
}

// SAFETY: as `GpuEngine`: device/pinned allocations owned here, driven from one worker thread at a time.
unsafe impl Send for Gemma4Engine {}

const GIB: f64 = (1u64 << 30) as f64;

impl Gemma4Engine {
    /// Load a gemma4 checkpoint onto device 0. `slot_ids` are the slot label token ids (the readout rows of the tied
    /// embedding).
    pub fn load(model_dir: &Path, slot_ids: &[u32], opts: EngineOptions) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = Gemma4Config::load(model_dir)?;
        let format = cfg.profile()?.weights;
        if let Some(want) = opts.weights {
            ensure!(want == format, "the {} engine needs a {} checkpoint, but {} is a {} gemma4 checkpoint",
                    want.name(), want.name(), model_dir.display(), format.name());
        }
        ensure!(format == WeightFormat::Nvfp4, "gemma4: only the NVFP4 checkpoint is supported");
        ensure!(!slot_ids.is_empty() && slot_ids.len() <= MAX_SLOTS, "{} slot ids", slot_ids.len());
        ensure!(!opts.buckets.is_empty(), "no buckets");
        let biggest = opts.buckets.iter().copied().max().unwrap_or(0);
        ensure!(biggest <= cfg.max_step_tokens(),
                "gemma4: a {biggest}-token bucket exceeds the engine's {}-token step limit (32-bit attention offsets: \
                 tokens x heads x head_dim must stay within 2^31); lower --token-budget, --max-step-tokens or \
                 --max-request-tokens", cfg.max_step_tokens());
        ensure!(!opts.taps.answer_rows && opts.debug_permute_hidden.is_none(),
                "gemma4: only per-layer (sublayer) and final-norm taps are supported");
        let ctx = Context::new(0)?;
        let (major, minor) = ctx.compute_capability()?;
        let arch = format!("sm_{major}{minor}");
        let stream = ctx.new_stream()?;
        let ckpt = Checkpoint::open(model_dir)?;
        let (weights, load_report) = Gemma4Weights::load(&cfg, &ckpt, &stream, slot_ids, &StreamOptions::default())?;
        let fwd = forward::build(&cfg, &weights, slot_ids.len(), &opts.taps)?;
        let mut opts = opts;
        let moe_path = MoePath::from_env()?;
        if moe_path == MoePath::Host {
            opts.cuda_graphs = false;
        }
        if let Some(g) = opts.fp4_gemm {
            // elephant's FP4 down-GEMM choice; gemma4's NVFP4 GEMMs follow SYSONE_G4_FP4_GEMM (reported in /metrics)
            eprintln!("sysone engine: gemma4 ignores the FP4 down GEMM option {} (see SYSONE_G4_FP4_GEMM)", g.name());
        }
        if let Some(frac) = opts.memory_fraction {
            ctx.bind_to_thread()?;
            opts.buckets = fit_buckets(&cfg, &fwd, &opts, slot_ids.len(), frac)?;
        }
        let plan = opts.bucket_plan(&opts.buckets)?;
        let largest = plan.largest();
        let graphs = BucketGraphs::new(&fwd.graph, plan, &stream)?;
        let kernels = G4Kernels::new(&stream, &cfg, &weights, largest.tokens, Nvfp4Numerics::from_env()?, moe_path)?;
        let meta = MetaUploader::new(&stream, MetaShape { tokens: largest.tokens, segments: largest.segments,
                                                          answers: largest.answers })?;
        let host_logits = PinnedHostBuffer::zeroed(&ctx, largest.answers * slot_ids.len())?;
        let blas = Blas::with_mode(&stream, opts.gemm)?;
        let mut e = Self {
            cfg,
            opts,
            load_report,
            fwd,
            graphs,
            kernels,
            meta,
            host_logits,
            blas,
            weights,
            stream,
            ctx,
            last: StepInfo::default(),
            arch,
        };
        eprintln!(
            "sysone engine: gemma4 nvfp4 weights ({} NVFP4 projections): loaded {:.1} GiB in {:.1} s; arena {:.2} GiB \
             (largest bucket {} tokens), MoE/QDQ scratch {:.2} GiB; NVFP4 GEMMs {}; MoE {}; attention {}; {}; full attention {}",
            e.load_report.nvfp4_projections,
            e.load_report.device_bytes as f64 / GIB,
            t0.elapsed().as_secs_f64(),
            e.graphs.arena.bytes() as f64 / GIB,
            largest.tokens,
            e.kernels.scratch_bytes() as f64 / GIB,
            e.kernels.numerics().name(),
            e.kernels.moe_path().name(),
            e.kernels.attn_kernel().name(),
            e.opts.execution_mode.name(e.graphs_enabled()),
            if e.cfg.block_bidirectional() { "block-bidirectional" } else { "causal" }
        );
        if e.opts.warmup {
            let t = Instant::now();
            let mut b = DecisionBatch::default();
            let v = e.cfg.text_config.vocab_size as u32;
            let ids: Vec<u32> = (0..100).map(|i| (1000 + i) % v).collect();
            b.push_request(&ids[..60], &[(&ids[60..], 2)])?;
            e.run(&b)?;
            eprintln!("sysone engine: warm-up step (kernel JIT) {:.1} s", t.elapsed().as_secs_f64());
        }
        Ok(e)
    }

    pub fn device_name(&self) -> Result<String> {
        Ok(self.ctx.device_name()?)
    }

    /// How the NVFP4 projections multiply (`SYSONE_G4_FP4_GEMM`, default the block-scaled FP4 MMA).
    pub fn numerics(&self) -> Nvfp4Numerics {
        self.kernels.numerics()
    }

    pub fn memory(&self) -> Result<(usize, usize)> {
        self.ctx.bind_to_thread()?;
        device_memory()
    }

    pub fn weights(&self) -> &Gemma4Weights {
        &self.weights
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    pub fn arena_bytes(&self) -> usize {
        self.graphs.arena.bytes()
    }

    pub fn moe_scratch_bytes(&self) -> usize {
        self.kernels.scratch_bytes()
    }

    pub fn bucket_plan(&self) -> &crate::engine::graph::BucketPlan {
        &self.graphs.plan
    }

    /// The smallest bucket that fits `batch` (with at least `min_tokens` tokens).
    pub fn pick_bucket(&self, batch: &DecisionBatch, min_tokens: usize) -> Option<Bucket> {
        let (t, q, s) = (batch.num_tokens().max(min_tokens), batch.num_branches(), batch.segments.len());
        let b = self.graphs.plan.pick(t, q, s)?;
        let pad = (b.tokens > batch.num_tokens()) as usize;
        (s + pad <= b.segments).then_some(b)
    }

    fn execution_shape(&self, batch: &DecisionBatch, b: Bucket) -> StepShape {
        match self.opts.execution_mode {
            ExecutionMode::Bucketed => b.shape(),
            ExecutionMode::ExactEager => StepShape {
                tokens: batch.num_tokens(),
                answers: batch.num_branches(),
                segments: batch.segments.len(),
            },
        }
    }

    fn executor<'a>(&'a self, b: Bucket, shape: StepShape, profiler: Option<&'a Profiler>) -> Result<Executor<'a>> {
        Ok(Executor {
            graph: &self.fwd.graph,
            plan: self.graphs.pool(b)?,
            shape,
            arena: &self.graphs.arena,
            weights: &self.weights,
            kernels: &self.kernels,
            blas: &self.blas,
            meta: &self.meta.dev,
            cfg: None,
            profiler,
        })
    }

    fn stage(&mut self, batch: &DecisionBatch, b: Bucket, shape: StepShape) -> Result<()> {
        self.ctx.bind_to_thread()?;
        ensure!(shape.fits(b), "logical shape {shape:?} exceeds capacity {b:?}");
        self.kernels.prepare(b, &self.stream)?;
        let slot = self.meta.pack(batch, shape.tokens)?;
        self.meta.upload(slot, &self.stream)?;
        self.kernels.update(b, batch, &self.stream)
    }

    /// One step in bucket `b` (a graph replay once the bucket is captured).
    pub fn step(&mut self, batch: &DecisionBatch, b: Bucket) -> Result<SlotLogits> {
        self.step_with(batch, b, false)
    }

    /// CUDA graphs are captured and replayed (bucketed mode, grouped MoE, `cuda_graphs`).
    pub fn graphs_enabled(&self) -> bool {
        self.opts.execution_mode == ExecutionMode::Bucketed && self.opts.cuda_graphs
            && self.kernels.moe_path() == MoePath::Grouped
    }

    /// Steps of bucket `b` replay a captured graph.
    pub fn is_captured(&self, b: Bucket) -> bool {
        self.graphs.is_captured(b)
    }

    /// One step in bucket `b`: replay its graph, or run eagerly (and capture the bucket's graph when graphs are
    /// enabled). `eager` forces an eager run.
    pub fn step_with(&mut self, batch: &DecisionBatch, b: Bucket, eager: bool) -> Result<SlotLogits> {
        // Text-only input: multimodal placeholder ids embed as the pad token (Gemma4Model.forward).
        if let Some(ids) = self.cfg.text_only_ids(&batch.token_ids) {
            let mut mapped = batch.clone();
            mapped.token_ids = ids;
            return self.step_inner(&mapped, b, eager);
        }
        self.step_inner(batch, b, eager)
    }

    fn step_inner(&mut self, batch: &DecisionBatch, b: Bucket, eager: bool) -> Result<SlotLogits> {
        let q = batch.num_branches();
        ensure!(q <= b.answers, "{q} answers over the bucket's {}", b.answers);
        let shape = self.execution_shape(batch, b);
        self.stage(batch, b, shape)?;
        let graphs = self.graphs_enabled();
        let replay = graphs && !eager && self.graphs.is_captured(b);
        if replay {
            self.graphs.launch(b, &self.stream)?;
        } else {
            self.executor(b, shape, None)?.run_eager(&self.stream)?;
            if graphs && !self.graphs.is_captured(b) {
                let g = self.executor(b, shape, None)?.capture(&self.stream)
                    .with_context(|| format!("capturing bucket {b:?}"))?;
                self.graphs.insert(b, g)?;
            }
        }
        let logits = self.read_logits(b, shape, q)?;
        self.last = StepInfo {
            bucket_tokens: b.tokens,
            bucket_answers: b.answers,
            bucket_segments: b.segments,
            logical_tokens: batch.num_tokens(),
            logical_answers: batch.num_branches(),
            logical_segments: batch.segments.len(),
            execution_tokens: shape.tokens,
            execution_answers: shape.answers,
            execution_segments: shape.segments,
            execution_mode: self.opts.execution_mode,
            replayed: replay,
            steps: 1,
            total_bucket_tokens: b.tokens,
        };
        Ok(logits)
    }

    fn read_logits(&mut self, b: Bucket, shape: StepShape, q: usize) -> Result<SlotLogits> {
        let n = self.fwd.n_slots;
        let src = self.executor(b, shape, None)?.value(self.fwd.logits)?;
        let bytes = q * n * 4;
        if bytes > 0 {
            unsafe {
                cuda_core::memory::memcpy_dtoh_async(self.host_logits.as_mut_ptr(), src.ptr(), bytes,
                                                     self.stream.cu_stream())?
            };
        }
        self.stream.synchronize()?;
        let host = &self.host_logits.as_slice()[..q * n];
        let mut data = vec![0f32; q * MAX_SLOTS];
        for (r, row) in host.chunks_exact(n.max(1)).enumerate().take(q) {
            data[r * MAX_SLOTS..r * MAX_SLOTS + n].copy_from_slice(row);
        }
        Ok(SlotLogits { rows: q, data })
    }

    /// Host bytes of value `v` of the last step (first `rows` rows).
    pub fn read_value(&self, v: ValueId, rows: usize) -> Result<Vec<u8>> {
        let b = self.graphs.plan.buckets.iter().copied().find(|b| b.tokens == self.last.bucket_tokens)
            .context("no step has run")?;
        let execution = StepShape {
            tokens: self.last.execution_tokens,
            answers: self.last.execution_answers,
            segments: self.last.execution_segments,
        };
        self.executor(b, execution, None)?.value(v)?.rows_view(0, rows)?.to_host_bytes(&self.stream)
    }

    /// A tap (`layer{i}`, `mid{i}`, `mlp{i}`, `moe{i}`, `norm`) of the last step as f32 `[rows, hidden]`.
    pub fn read_tap(&self, name: &str, rows: usize) -> Result<Vec<f32>> {
        let v = self.fwd.taps.iter().find(|(n, _)| n == name).with_context(|| format!("no tap {name}"))?.1;
        ensure!(self.fwd.graph.spec(v).dtype == GraphDType::BF16, "tap {name} is not bf16");
        Ok(crate::engine::graph::tensor::bf16_from_bytes(&self.read_value(v, rows)?))
    }

    /// Run `batch` eagerly in bucket `b` with a CUDA-event mark per op: `(label, ms, launches)` and the total ms.
    pub fn profile(&mut self, batch: &DecisionBatch, b: Bucket) -> Result<(Vec<(String, f64, usize)>, f64)> {
        let mapped;
        let batch = match self.cfg.text_only_ids(&batch.token_ids) {
            Some(ids) => {
                mapped = DecisionBatch { token_ids: ids, ..batch.clone() };
                &mapped
            }
            None => batch,
        };
        let shape = self.execution_shape(batch, b);
        self.stage(batch, b, shape)?;
        let prof = Profiler::new(&self.ctx);
        self.executor(b, shape, Some(&prof))?.run_eager(&self.stream)?;
        self.stream.synchronize()?;
        prof.summary()
    }

    fn split(&self, batch: &DecisionBatch) -> Result<Vec<(DecisionBatch, Vec<usize>)>> {
        split_batch(batch, |b| self.pick_bucket(b, 0).is_some())
            .with_context(|| format!("largest bucket {:?}", self.graphs.plan.largest()))
    }
}

/// Device bytes beyond the weights for a largest bucket of `tokens`: arena, MoE scratch, metadata, readback.
pub fn step_bytes(cfg: &Gemma4Config, fwd: &G4Forward, opts: &EngineOptions, n_slots: usize, tokens: usize)
    -> Result<usize> {
    let plan = opts.bucket_plan(&[tokens])?;
    let b = plan.largest();
    let arena = fwd.graph.plan(b)?.arena_bytes;
    let moe = G4Kernels::scratch_bytes_for(cfg, tokens, Nvfp4Numerics::from_env()?, MoePath::from_env()?)?;
    let meta = 2 * (12 * b.tokens + 20 * b.segments + 12 * b.answers + 4096);
    Ok(arena + moe + meta + b.answers * n_slots * 8)
}

fn fit_buckets(cfg: &Gemma4Config, fwd: &G4Forward, opts: &EngineOptions, n_slots: usize, frac: f64)
    -> Result<Vec<usize>> {
    ensure!(frac > 0.0 && frac <= 1.0, "memory fraction {frac} must be in (0, 1]");
    let (free, _) = device_memory()?;
    let budget = (free as f64 * frac) as usize;
    let mut buckets = opts.buckets.clone();
    buckets.sort_unstable();
    buckets.dedup();
    let mut keep = Vec::new();
    for &t in &buckets {
        if step_bytes(cfg, fwd, opts, n_slots, t)? > budget {
            break;
        }
        keep.push(t);
    }
    ensure!(!keep.is_empty(), "not even the smallest bucket fits in {frac} of {:.2} GiB free", free as f64 / GIB);
    Ok(keep)
}

impl DecisionEngine for Gemma4Engine {
    fn max_tokens_per_step(&self) -> usize {
        self.graphs.plan.largest().tokens
    }

    fn info(&self) -> Vec<(&'static str, String)> {
        vec![
            ("engine", "nvfp4".into()),
            ("model_family", "gemma4".into()),
            ("gemm", self.opts.gemm.name().into()),
            ("execution_mode", self.opts.execution_mode.name(self.graphs_enabled()).into()),
            ("cuda_graphs", if self.graphs_enabled() { "enabled" } else { "disabled" }.into()),
            ("moe", self.kernels.moe_path().name().into()),
            ("nvfp4_gemm", self.kernels.numerics().name().into()),
            ("attention_kernel", self.kernels.attn_kernel().name().into()),
            ("full_attention", if self.cfg.block_bidirectional() { "block_bidirectional" } else { "causal" }.into()),
            ("arch", self.arch.clone()),
        ]
    }

    fn step_limits(&self) -> StepLimits {
        let largest = self.graphs.plan.largest();
        StepLimits {
            buckets: self.graphs.plan.buckets.iter().map(|b| b.tokens).collect(),
            max_answers: largest.answers,
            max_segments: largest.segments - 1,
            max_prefixes: largest.segments - 1,
            tokens_per_answer: self.opts.tokens_per_answer,
        }
    }

    fn last_bucket_tokens(&self) -> Option<usize> {
        Some(self.last.total_bucket_tokens)
    }

    fn run(&mut self, batch: &DecisionBatch) -> Result<SlotLogits> {
        let max = self.max_tokens_per_step();
        ensure!(batch.num_tokens() <= max, "batch of {} tokens over the engine's {max} per step", batch.num_tokens());
        if batch.num_branches() == 0 {
            return Ok(SlotLogits { rows: 0, data: vec![] });
        }
        let parts = self.split(batch)?;
        let n = parts.len();
        if n == 1 && parts[0].1.iter().enumerate().all(|(i, &a)| i == a) {
            let b = self.pick_bucket(batch, 0).context("no bucket fits")?;
            return self.step(batch, b);
        }
        let mut data = vec![0f32; batch.num_branches() * MAX_SLOTS];
        let mut total = 0;
        for (sub, rows) in parts {
            let Some(b) = self.pick_bucket(&sub, 0) else { bail!("no bucket fits a split batch") };
            let l = self.step(&sub, b)?;
            total += b.tokens;
            for (r, &a) in rows.iter().enumerate() {
                data[a * MAX_SLOTS..(a + 1) * MAX_SLOTS].copy_from_slice(&l.data[r * MAX_SLOTS..(r + 1) * MAX_SLOTS]);
            }
        }
        self.last.steps = n;
        self.last.total_bucket_tokens = total;
        Ok(SlotLogits { rows: batch.num_branches(), data })
    }
}
