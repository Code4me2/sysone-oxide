//! Gemma 4 (groundhog-1) forward benchmark (G0): packed steps of synthetic requests planned by the real frontend
//! (each request: a ~`state-words` JSON state and 3 questions, as `bench_forward`) at several T, timed as eager steps
//! and (when the engine captures CUDA graphs: the grouped MoE, G1) as graph replays, a per-op profile (eager, CUDA
//! events), and memory use (weights, arena, MoE scratch, device memory in use after the runs).
//!
//!     scripts/gpu.sh ./target/release/bench_g4 --tokens 1024,4096,16384
//!
//! Refuses to run while another process holds a CUDA context (`--allow-shared-gpu` overrides and marks the
//! output as not authoritative).

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;
use sysone::api::schema::SystemOneRequest;
use sysone::contract::DecisionBatch;
use sysone::engine::gemma4::engine::Gemma4Engine;
use sysone::engine::gpu::EngineOptions;
use sysone::engine::platform::require_idle_gpu;
use sysone::frontend::{Frontend, Limits};

#[derive(Parser, Debug)]
#[command(about = "Gemma 4 engine forward benchmark, per-op profile and memory")]
struct Args {
    #[arg(long, default_value = "/home/velvet/Desktop/hf_models/groundhog-1-nvfp4")]
    model: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "1024,4096,16384")]
    tokens: Vec<usize>,
    /// State words per request (~2 tokens per word with the benchmark vocabulary).
    #[arg(long, default_value_t = 350)]
    state_words: usize,
    #[arg(long, default_value_t = 3)]
    iters: usize,
    #[arg(long)]
    no_profile: bool,
    #[arg(long)]
    allow_shared_gpu: bool,
    /// More engine buckets beyond `--tokens` (not run), e.g. `--extra-buckets 65536` to time small steps in an engine
    /// sized like the server's default (scratch for a 65k bucket).
    #[arg(long, value_delimiter = ',')]
    extra_buckets: Vec<usize>,
    /// Long branches (G2): each step is one request whose state fills the target (with the 3 questions), instead of
    /// many ~600-token requests. The frontend gets the long-context limits.
    #[arg(long)]
    long: bool,
}

const VOCAB: [&str; 16] = [
    "order", "refund", "late", "billing", "error", "customer", "angry", "shipment", "account", "card", "retry", "ok",
    "package", "warehouse", "address", "invoice",
];

fn body(i: usize, words: usize) -> String {
    let mut x = (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
    let w: Vec<&str> = (0..words)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            VOCAB[(x % VOCAB.len() as u64) as usize]
        })
        .collect();
    let q = [
        format!(r#""q0": {{"type": "noul", "instructions": "Should case {i} be escalated?"}}"#),
        format!(r#""q1": {{"type": "choice", "instructions": "Route case {i}", "criteria": {{"billing": "Billing team", "tech": "Technical support", "ship": "Shipping", "fraud": "Fraud review", "other": null}}}}"#),
        format!(r#""q2": {{"type": "score", "instructions": "Urgency of case {i}", "criteria": ["low", "medium", "high", "critical"]}}"#),
    ];
    format!(r#"{{"state": {{"ticket": "{}", "case": {i}}}, "questions": {{{}}}}}"#, w.join(" "), q.join(", "))
}

fn batch(fe: &Frontend, target: usize, words: usize) -> Result<(DecisionBatch, usize)> {
    let mut b = DecisionBatch::default();
    let mut n = 0;
    loop {
        let req = SystemOneRequest::from_body(body(n, words).as_bytes()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let plan = fe.plan(&req, 1).map_err(|e| anyhow::anyhow!("{e}"))?;
        if b.num_tokens() + plan.total > target {
            break;
        }
        plan.push_into(&mut b)?;
        n += 1;
    }
    ensure!(n > 0, "one request of {words} words does not fit {target} tokens");
    b.validate()?;
    Ok((b, n))
}

/// One request whose state is as long as fits `target` tokens with its 3 questions.
fn long_batch(fe: &Frontend, target: usize) -> Result<(DecisionBatch, usize)> {
    // About one token per benchmark word; start above the target and shrink.
    let mut words = target + 64;
    loop {
        ensure!(words > 16, "no long request fits {target} tokens");
        let req = SystemOneRequest::from_body(body(0, words).as_bytes()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let plan = fe.plan(&req, 1).map_err(|e| anyhow::anyhow!("{e}"))?;
        if plan.total <= target {
            let mut b = DecisionBatch::default();
            plan.push_into(&mut b)?;
            b.validate()?;
            return Ok((b, 1));
        }
        words = ((words as f64 * target as f64 / plan.total as f64 * 0.999) as usize).min(words - 1);
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

const GIB: f64 = (1u64 << 30) as f64;

fn main() -> Result<()> {
    let a = Args::parse();
    let note = require_idle_gpu(a.allow_shared_gpu)?;
    println!("# bench_g4: {note}");
    let limits = if a.long {
        Limits { max_branch_tokens: usize::MAX / 4, max_request_tokens: usize::MAX / 4 }
    } else {
        Limits::default()
    };
    let fe = Frontend::load(&a.model, limits).context("frontend")?;
    let mut buckets: Vec<usize> = a.tokens.iter().chain(&a.extra_buckets).copied().collect();
    buckets.sort_unstable();
    buckets.dedup();
    let opts = EngineOptions { buckets, warmup: false, ..Default::default() };
    let t0 = Instant::now();
    let mut e = Gemma4Engine::load(&a.model, &fe.slot_ids, opts)?;
    let (free0, total) = e.memory()?;
    println!("# load {:.1} s; weights {:.2} GiB, arena {:.2} GiB, MoE scratch {:.2} GiB; device memory in use {:.2} of \
              {:.2} GiB", t0.elapsed().as_secs_f64(), e.load_report.device_bytes as f64 / GIB, e.arena_bytes() as f64 / GIB,
             e.moe_scratch_bytes() as f64 / GIB, (total - free0) as f64 / GIB, total as f64 / GIB);
    for &target in &a.tokens {
        let (b, n_req) = if a.long { long_batch(&fe, target)? } else { batch(&fe, target, a.state_words)? };
        let bucket = e.pick_bucket(&b, 0).context("no bucket")?;
        let t = b.num_tokens();
        let t0 = Instant::now();
        e.step(&b, bucket)?;
        let first = t0.elapsed().as_secs_f64();
        let mut runs = Vec::new();
        for _ in 0..a.iters {
            let t0 = Instant::now();
            e.step_with(&b, bucket, true)?;
            runs.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let m = median(runs.clone());
        let mut graph_runs = Vec::new();
        if e.graphs_enabled() {
            for _ in 0..a.iters {
                let t0 = Instant::now();
                e.step(&b, bucket)?;
                ensure!(e.last.replayed, "bucket {bucket:?} was not replayed");
                graph_runs.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        let gm = if graph_runs.is_empty() { f64::NAN } else { median(graph_runs.clone()) };
        let best = if gm.is_nan() { m } else { gm };
        println!("\nT={t} (bucket {}, {n_req} requests, {} branches): eager step median {m:.1} ms (min {:.1}), graph replay \
                  median {gm:.1} ms, first step {first:.1} s; {:.0} packed tok/s, {:.1} requests/s",
                 bucket.tokens, b.num_branches(), runs.iter().cloned().fold(f64::INFINITY, f64::min),
                 t as f64 / best * 1e3, n_req as f64 / best * 1e3);
        let mut rec = serde_json::json!({"tokens": t, "bucket": bucket.tokens, "requests": n_req,
                                         "branches": b.num_branches(), "eager_ms_median": m, "eager_ms": runs,
                                         "graph_ms_median": if gm.is_nan() { serde_json::Value::Null } else { serde_json::json!(gm) },
                                         "graph_ms": graph_runs, "tok_s": t as f64 / best * 1e3});
        if !a.no_profile {
            let (ops, total_ms) = e.profile(&b, bucket)?;
            println!("  per-op profile (CUDA events; total {total_ms:.1} ms):");
            let mut sorted = ops.clone();
            sorted.sort_by(|x, y| y.1.total_cmp(&x.1));
            let mut classes: BTreeMap<String, f64> = BTreeMap::new();
            for (label, ms, n) in &sorted {
                if label == "end" {
                    continue;
                }
                println!("  {label:<28} {ms:>9.2} {:>6.1}% {n:>6}", ms / total_ms * 100.0);
                *classes.entry(label.split('.').next().unwrap_or(label).to_string()).or_default() += ms;
            }
            let cl: Vec<String> =
                classes.iter().map(|(k, v)| format!("{k} {v:.1} ms ({:.1}%)", v / total_ms * 100.0)).collect();
            println!("  by class: {}", cl.join(", "));
            rec["profile_total_ms"] = serde_json::json!(total_ms);
            rec["profile"] = serde_json::json!(ops.iter().map(|(l, ms, n)| serde_json::json!([l, ms, n])).collect::<Vec<_>>());
        }
        let (free, total) = e.memory()?;
        rec["device_gib_in_use"] = serde_json::json!((total - free) as f64 / GIB);
        rec["longest_branch"] = serde_json::json!(b.segments.iter().filter(|s| !s.is_prefix() && s.parent >= 0)
            .map(|s| s.pos0 + s.len).max().unwrap_or(0));
        println!("{rec}");
    }
    let (free, total) = e.memory()?;
    println!("# device memory in use after the runs: {:.2} of {:.2} GiB", (total - free) as f64 / GIB, total as f64 / GIB);
    Ok(())
}
