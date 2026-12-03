//! The Gemma 4 engine end to end (G0), against the CPU reference `engine::gemma4::cpu_ref` (written from the Python
//! sources) on a tiny random checkpoint with groundhog-1's layout and head geometry
//! (`engine::gemma4::testmodel`; sliding windows shorter than the prefixes) and on the real checkpoint.
//!
//! W4A4 makes the forward chaotic: a one-ulp difference in a quantizer's input can move an e2m1 value by a whole
//! step, and the tiny model's dense MLP moves by up to ~40% of its rms when 1% of its inputs move by one ulp. Two
//! independent implementations therefore drift apart over layers even when both are right, so the engine is checked
//! **stage by stage with teacher forcing**: every CPU stage (attention block, dense gate/up, dense down, MoE, layer
//! end, readout) is computed from the GPU's own input to that stage (debug taps) and compared tightly with the GPU's
//! output of that stage, with the CPU's NVFP4 GEMMs in the engine's numerics (QDQ products, or exact block-scaled products for
//! `SYSONE_G4_FP4_GEMM=fp4`, `Stages::exact`) so that a stage's quantizers see the same inputs on both sides. The end-to-end distance is
//! reported next to the CPU reference's own distance under a one-ulp input perturbation.
//!
//! - `tiny_stages_match_cpu_reference`, `tiny_end_to_end_within_noise`: the above on the tiny model (block-bidirectional
//!   and causal full attention).
//! - `branches_are_batch_invariant`: each request alone, packed with others, and in a larger bucket: bit-identical.
//! - `real_checkpoint_loads` (needs `~/Desktop/hf_models/groundhog-1-nvfp4` or `$SYSONE_G4_DIR`): loader (11,610 NVFP4
//!   projections, equal gate/up scales), finite logits, packing invariance on the real weights; saves taps of layers
//!   0, 4, 5, 28, 29 for `real_checkpoint_cpu_reference` (CPU only, ignored by default), which checks the stages of
//!   layers 0 (sliding), 5 (full) and 29 (last) and the readout against the CPU reference over the real weights.
//!
//! Run: `scripts/gpu.sh cargo test --release --test gemma4_engine -- --nocapture --test-threads 1`, then
//! `cargo test --release --test gemma4_engine real_checkpoint_cpu_reference -- --ignored --nocapture`.

use std::path::PathBuf;
use sysone::contract::{DecisionBatch, DecisionEngine, MAX_SLOTS};
use sysone::engine::gemma4::config::Gemma4Config;
use sysone::engine::gemma4::cpu_ref::{self, G4Source};
use sysone::engine::gemma4::engine::Gemma4Engine;
use sysone::engine::gemma4::kernels::Nvfp4Numerics;
use sysone::engine::gemma4::testmodel::{self, TinySpec};
use sysone::engine::gpu::EngineOptions;

fn tiny_dir(name: &str, spec: &TinySpec, seed: u64) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sysone-g4-{name}-{}", std::process::id()));
    testmodel::write(&dir, spec, seed).unwrap();
    dir
}

fn opts(buckets: &[usize]) -> EngineOptions {
    EngineOptions { buckets: buckets.to_vec(), max_answers: 64, max_segments: 64, warmup: false, ..Default::default() }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn ids(&mut self, n: usize, vocab: u32) -> Vec<u32> {
        (0..n).map(|_| (self.next() % vocab as u64) as u32).collect()
    }
}

/// Requests `(prefix_len, [suffix_len])`.
fn batch(rng: &mut Rng, vocab: u32, reqs: &[(usize, &[usize])], slots: u16) -> DecisionBatch {
    let mut b = DecisionBatch::default();
    for (p, sufs) in reqs {
        let pre = rng.ids(*p, vocab);
        let s: Vec<Vec<u32>> = sufs.iter().map(|&n| rng.ids(n, vocab)).collect();
        let br: Vec<(&[u32], u16)> = s.iter().map(|x| (&x[..], slots)).collect();
        b.push_request(&pre, &br).unwrap();
    }
    b
}

fn softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = x.iter().map(|&v| (v as f64 - m).exp()).collect();
    let z: f64 = e.iter().sum();
    e.iter().map(|v| v / z).collect()
}

/// `(max |dlogit|, max |dp|, top-1 disagreements)` of GPU vs CPU logits over the first `n` slots.
fn diff(gpu: &[f32], cpu: &[Vec<f32>], n: usize) -> (f32, f64, usize) {
    let (mut dl, mut dp, mut top) = (0f32, 0f64, 0);
    for (r, c) in cpu.iter().enumerate() {
        let g = &gpu[r * MAX_SLOTS..r * MAX_SLOTS + n];
        for (a, b) in g.iter().zip(c) {
            dl = dl.max((a - b).abs());
        }
        let (pg, pc) = (softmax(g), softmax(c));
        for (a, b) in pg.iter().zip(&pc) {
            dp = dp.max((a - b).abs());
        }
        let am = |p: &[f64]| p.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        top += (am(&pg) != am(&pc)) as usize;
    }
    (dl, dp, top)
}

/// Per-row max |got - want| / max |want| over the first `rows` rows of `[rows, n]` values: `(max, p90)`.
fn row_err(got: &[f32], want: &[f32], n: usize, rows: usize) -> (f32, f32) {
    let mut e: Vec<f32> = (0..rows)
        .map(|r| {
            let (g, w) = (&got[r * n..(r + 1) * n], &want[r * n..(r + 1) * n]);
            let m = w.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-30);
            g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / m
        })
        .collect();
    e.sort_by(f32::total_cmp);
    (*e.last().unwrap(), e[(rows * 9) / 10])
}

/// Teacher-forced stage checks of layers `layers` from the engine's taps (the engine ran `b` with sublayer taps of
/// those layers and of each layer before them). Returns the worst `(stage, max err / row max)` per stage kind.
fn check_stages(st: &cpu_ref::Stages, tap: &dyn Fn(&str) -> Vec<f32>, b: &DecisionBatch, layers: &[usize])
    -> Vec<(String, f32, f32)> {
    let (h, t) = (st.cfg.text_config.hidden_size, b.num_tokens());
    let it = st.cfg.text_config.intermediate_size;
    let mut out = Vec::new();
    for &i in layers {
        let x_in = if i == 0 { st.embed(b).unwrap() } else { tap(&format!("layer{}", i - 1)) };
        let (mid, gu, mlp, moe, lay) = (tap(&format!("mid{i}")), tap(&format!("gu{i}")), tap(&format!("mlp{i}")),
                                         tap(&format!("moe{i}")), tap(&format!("layer{i}")));
        let stages: Vec<(&str, Vec<f32>, &Vec<f32>, usize)> = vec![
            ("attention block", st.attn(i, &x_in).unwrap(), &mid, h),
            ("dense gate/up", st.mlp_gate_up(i, &mid).unwrap(), &gu, 2 * it),
            ("dense down", st.mlp_down(i, &gu).unwrap(), &mlp, h),
            ("moe", st.moe(i, &mid).unwrap(), &moe, h),
            ("layer end", st.layer_end(i, &mid, &mlp, &moe).unwrap(), &lay, h),
        ];
        for (name, want, got, n) in stages {
            let (mx, p90) = row_err(got, &want, n, t);
            println!("  layer {i:>2} {name:<16} max err/rowmax {mx:.2e}, p90 {p90:.2e}");
            out.push((name.to_string(), mx, p90));
        }
    }
    out
}

fn assert_stages(res: &[(String, f32, f32)]) {
    for (name, mx, p90) in res {
        // With the GPU's NVFP4 numerics on the CPU (`Stages::exact` for `fp4`, the QDQ products for `qdq`) every
        // stage agrees to about one bf16 ulp of the row maximum (attention: both round P to bf16 per key block, so a
        // last-bit difference in a score can move one P by 2^-8). The MoE also routes inside the stage: a router
        // logit one bf16 ulp apart can swap a token's 8th expert, so only its p90 is bounded.
        let (lim_max, lim_p90) = match name.as_str() {
            "moe" => (f32::INFINITY, 2f32.powi(-7)),
            "attention block" => (2f32.powi(-5), 2f32.powi(-7)),
            _ => (2f32.powi(-7), 2f32.powi(-8)),
        };
        assert!(*mx <= lim_max && *p90 <= lim_p90, "{name}: max {mx:e} (limit {lim_max:e}), p90 {p90:e} (limit {lim_p90:e})");
    }
}

fn tiny_specs() -> Vec<(&'static str, TinySpec)> {
    vec![("block", TinySpec::default()), ("causal", TinySpec { block_bidirectional: false, window: 9, ..TinySpec::default() })]
}

#[test]
fn tiny_stages_match_cpu_reference() {
    for (name, spec) in tiny_specs() {
        let dir = tiny_dir(&format!("stages-{name}"), &spec, 0x5eed + spec.window as u64);
        let slots: Vec<u32> = (300..326).collect();
        let layers: Vec<usize> = (0..spec.full.len()).collect();
        let taps = sysone::engine::forward::Taps { layers: layers.clone(), sublayers: true, ..Default::default() };
        let mut e = Gemma4Engine::load(&dir, &slots, EngineOptions { taps, ..opts(&[256, 512]) }).unwrap();
        let cfg = Gemma4Config::load(&dir).unwrap();
        let src = G4Source::open(&dir).unwrap();
        let mut rng = Rng(77);
        let b = batch(&mut rng, spec.vocab as u32, &[(60usize, &[5usize, 17, 1][..]), (7, &[30][..]), (150, &[3, 40][..])], 26);
        let gpu = e.run(&b).unwrap();
        let mut st = cpu_ref::Stages::new(&cfg, &src, &b);
        st.exact = e.numerics() == Nvfp4Numerics::Fp4;
        println!("tiny[{name}] {} tokens, {} answers:", b.num_tokens(), b.num_branches());
        let t = b.num_tokens();
        let res = check_stages(&st, &|n: &str| e.read_tap(n, t).unwrap(), &b, &layers);
        let last = e.read_tap(&format!("layer{}", spec.full.len() - 1), t).unwrap();
        let ro = st.readout(&last, &b, &slots).unwrap();
        let (dl, dp, top) = diff(&gpu.data, &ro, slots.len());
        println!("  readout from the GPU's last layer: max |dlogit| {dl:.2e}, max |dp| {dp:.2e}, top-1 changes {top}");
        assert_stages(&res);
        assert!(dl < 0.05 && top == 0, "readout: |dlogit| {dl}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn tiny_end_to_end_within_noise() {
    for (name, spec) in tiny_specs() {
        let dir = tiny_dir(&format!("e2e-{name}"), &spec, 0x5eed + spec.window as u64);
        let slots: Vec<u32> = (300..326).collect();
        let mut e = Gemma4Engine::load(&dir, &slots, opts(&[256, 512])).unwrap();
        let cfg = Gemma4Config::load(&dir).unwrap();
        let src = G4Source::open(&dir).unwrap();
        let mut rng = Rng(77);
        let b = batch(&mut rng, spec.vocab as u32, &[(60usize, &[5usize, 17, 1][..]), (7, &[30][..]), (150, &[3, 40][..])], 26);
        let gpu = e.run(&b).unwrap();
        let cpu = cpu_ref::forward(&cfg, &src, &b, &slots, false).unwrap();
        let noisy = cpu_ref::forward_with(&cfg, &src, &b, &slots, false, true, false).unwrap();
        let (dl, dp, top) = diff(&gpu.data, &cpu.logits, slots.len());
        let flat: Vec<f32> = noisy.logits.iter().flat_map(|r| { let mut v = r.clone(); v.resize(MAX_SLOTS, 0.0); v }).collect();
        let (nl, np, ntop) = diff(&flat, &cpu.logits, slots.len());
        println!("tiny[{name}] end to end: GPU vs CPU max |dlogit| {dl:.3}, max |dp| {dp:.3}, top-1 changes {top}/{}; \
                  CPU vs CPU with 1-ulp embedding noise: max |dlogit| {nl:.3}, max |dp| {np:.3}, top-1 changes {ntop}",
                 b.num_branches());
        assert!(gpu.data.iter().all(|x| x.is_finite()));
        // Same order as the reference's own sensitivity to one-ulp input noise.
        assert!(dp <= (3.0 * np).max(0.02), "GPU vs CPU |dp| {dp} far outside the CPU's own noise {np}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn branches_are_batch_invariant() {
    let spec = TinySpec::default();
    let dir = tiny_dir("inv", &spec, 99);
    let slots: Vec<u32> = (300..326).collect();
    let mut e = Gemma4Engine::load(&dir, &slots, opts(&[256, 512, 1024])).unwrap();
    let mut rng = Rng(3);
    let v = spec.vocab as u32;
    let reqs: Vec<(Vec<u32>, Vec<Vec<u32>>)> = [(70usize, vec![4usize, 31]), (9, vec![12]), (130, vec![2, 2, 9])]
        .iter()
        .map(|(p, s)| (rng.ids(*p, v), s.iter().map(|&n| rng.ids(n, v)).collect()))
        .collect();
    let mk = |which: &[usize]| {
        let mut b = DecisionBatch::default();
        for &i in which {
            let br: Vec<(&[u32], u16)> = reqs[i].1.iter().map(|x| (&x[..], 26)).collect();
            b.push_request(&reqs[i].0, &br).unwrap();
        }
        b
    };
    let packed = e.run(&mk(&[0, 1, 2])).unwrap();
    let mut row = 0;
    for i in 0..3 {
        let b = mk(&[i]);
        let alone = e.run(&b).unwrap();
        let n = b.num_branches();
        assert_eq!(alone.data[..n * MAX_SLOTS], packed.data[row * MAX_SLOTS..(row + n) * MAX_SLOTS],
                   "request {i}: alone != packed");
        // The same request in the largest bucket.
        let big = e.bucket_plan().largest();
        let l = e.step(&b, big).unwrap();
        assert_eq!(l.data[..n * MAX_SLOTS], alone.data[..n * MAX_SLOTS], "request {i}: bucket {} != {}",
                   big.tokens, e.pick_bucket(&b, 0).unwrap().tokens);
        row += n;
    }
    println!("3 requests: alone == packed == largest bucket, bit for bit");
    let _ = std::fs::remove_dir_all(&dir);
}

fn real_dir() -> Option<PathBuf> {
    let d = std::env::var_os("SYSONE_G4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/velvet/Desktop/hf_models/groundhog-1-nvfp4"));
    d.join("model.safetensors").exists().then_some(d)
}

#[test]
fn real_checkpoint_loads() {
    let Some(dir) = real_dir() else {
        eprintln!("skipped: no groundhog-1 checkpoint");
        return;
    };
    let fe = sysone::frontend::Frontend::load(&dir, sysone::frontend::Limits::default()).unwrap();
    assert_eq!(fe.slot_ids.len(), 256);
    assert!(fe.noncausal, "groundhog-1 declares block-bidirectional full attention");
    let t0 = std::time::Instant::now();
    let taps = sysone::engine::forward::Taps { layers: REAL_TAPS.to_vec(), sublayers: true, ..Default::default() };
    let mut e = Gemma4Engine::load(&dir, &fe.slot_ids, EngineOptions { taps, ..opts(&[256, 1024]) }).unwrap();
    println!("loaded in {:.1} s: {} NVFP4 projections, {:.2} GiB", t0.elapsed().as_secs_f64(),
             e.load_report.nvfp4_projections, e.load_report.device_bytes as f64 / (1u64 << 30) as f64);
    assert_eq!(e.load_report.nvfp4_projections, 11_610);
    for l in &e.weights().layers {
        assert_eq!(l.moe.experts.len(), 128);
        assert!(l.moe.gate_up_igs.iter().all(|&g| g.to_bits() == l.moe.gate_up_igs[0].to_bits()));
    }
    // One short batch: finite logits. The GPU logits are saved (`$SYSONE_G4_GPU_OUT`, default in the temp dir) for
    // `real_checkpoint_cpu_reference`, which recomputes them on the CPU without holding the GPU.
    let b = real_batch();
    let gpu = e.run(&b).unwrap();
    let rows = &gpu.data[..b.num_branches() * MAX_SLOTS];
    assert!(rows.iter().all(|x| x.is_finite()));
    let out = gpu_out();
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("logits.json"), serde_json::to_vec(&rows.to_vec()).unwrap()).unwrap();
    for (name, _) in &e.fwd.taps {
        let v = e.read_tap(name, b.num_tokens()).unwrap();
        std::fs::write(out.join(format!("{name}.f32")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    let mut packed = DecisionBatch::default();
    let mut rng = Rng(5);
    let extra = batch(&mut rng, 262_144, &[(300, &[9, 4][..])], 2);
    for src in [&extra, &b] {
        let segs = &src.segments;
        let mut i = 0;
        while i < segs.len() {
            let p = segs[i];
            let mut sufs = Vec::new();
            let mut j = i + 1;
            while j < segs.len() && segs[j].parent == i as i32 {
                sufs.push(&src.token_ids[segs[j].start as usize..segs[j].end() as usize]);
                j += 1;
            }
            let br: Vec<(&[u32], u16)> = sufs.iter().map(|x| (*x, 2)).collect();
            packed.push_request(&src.token_ids[p.start as usize..p.end() as usize], &br).unwrap();
            i = j;
        }
    }
    let pl = e.run(&packed).unwrap();
    let n0 = extra.num_branches();
    assert_eq!(pl.data[n0 * MAX_SLOTS..(n0 + b.num_branches()) * MAX_SLOTS], rows[..], "real weights: packed != alone");
    println!("real weights: {} tokens, finite logits; the batch packed after another request is bit-identical",
             b.num_tokens());
    // Real prompts (the model corpus's first requests) for the CPU end-to-end comparison.
    let pb = prompt_batch(&fe, 4);
    let pl = e.run(&pb).unwrap();
    std::fs::write(out.join("prompt_logits.json"), serde_json::to_vec(&pl.data[..pb.num_branches() * MAX_SLOTS].to_vec()).unwrap())
        .unwrap();
    println!("real weights, {} corpus requests ({} tokens, {} branches): logits saved", 4, pb.num_tokens(), pb.num_branches());
}

/// The first `n` requests of the model corpus (`reference/corpus_model`), planned by the real frontend.
fn prompt_batch(fe: &sysone::frontend::Frontend, n: usize) -> DecisionBatch {
    use sysone::frontend::pyjson;
    let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("reference/corpus_model/requests.jsonl"))
        .unwrap();
    let mut b = DecisionBatch::default();
    for line in text.split('\n').filter(|l| !l.is_empty()).take(n) {
        let rec = pyjson::parse(line.as_bytes()).unwrap();
        let body = rec.get("request").unwrap().dumps_compact().unwrap();
        let req = sysone::api::schema::SystemOneRequest::from_body(body.as_bytes()).unwrap();
        fe.plan(&req, 1).unwrap().push_into(&mut b).unwrap();
    }
    b
}

fn real_batch() -> DecisionBatch {
    let mut rng = Rng(11);
    batch(&mut rng, 262_144, &[(97, &[11, 23][..]), (40, &[6][..])], 2)
}

/// Layers whose taps (with sublayers) the real-checkpoint test saves: the stages of layers 0, 5 and 29 and their inputs.
const REAL_TAPS: [usize; 5] = [0, 4, 5, 28, 29];

fn gpu_out() -> PathBuf {
    std::env::var_os("SYSONE_G4_GPU_OUT").map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("sysone-g4-real-gpu"))
}

/// CPU only (no GPU lock needed): the CPU reference over the real weights for `real_checkpoint_loads`'s batch, against
/// the GPU logits it saved. Minutes of CPU; run after `real_checkpoint_loads`:
/// `cargo test --release --test gemma4_engine real_checkpoint_cpu_reference -- --ignored --nocapture`.
#[test]
#[ignore]
fn real_checkpoint_cpu_reference() {
    let Some(dir) = real_dir() else {
        eprintln!("skipped: no groundhog-1 checkpoint");
        return;
    };
    let out = gpu_out();
    let gpu: Vec<f32> = serde_json::from_slice(&std::fs::read(out.join("logits.json")).expect("run real_checkpoint_loads first"))
        .unwrap();
    let fe = sysone::frontend::Frontend::load(&dir, sysone::frontend::Limits::default()).unwrap();
    let cfg = Gemma4Config::load(&dir).unwrap();
    let src = G4Source::open(&dir).unwrap();
    let b = real_batch();
    let mut st = cpu_ref::Stages::new(&cfg, &src, &b);
    // The NVFP4 numerics the GPU ran with (the same `SYSONE_G4_FP4_GEMM` as `real_checkpoint_loads`).
    let exact = Nvfp4Numerics::from_env().unwrap() == Nvfp4Numerics::Fp4;
    st.exact = exact;
    let tap = |n: &str| -> Vec<f32> {
        std::fs::read(out.join(format!("{n}.f32"))).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let t0 = std::time::Instant::now();
    println!("real weights, {} tokens:", b.num_tokens());
    let res = check_stages(&st, &tap, &b, &[0, 5, 29]);
    let ro = st.readout(&tap("layer29"), &b, &fe.slot_ids).unwrap();
    let (dl, dp, top) = diff(&gpu, &ro, fe.slot_ids.len());
    println!("  readout from the GPU's last layer: max |dlogit| {dl:.2e}, max |dp| {dp:.2e}, top-1 changes {top} ({:.0} s of CPU)",
             t0.elapsed().as_secs_f64());
    assert_stages(&res);
    assert!(dl < 0.05 && top == 0, "readout: |dlogit| {dl}");
    // End to end over all 30 layers, next to the CPU reference's own spread under one-ulp embedding noise.
    let t1 = std::time::Instant::now();
    let cpu = cpu_ref::forward(&cfg, &src, &b, &fe.slot_ids, false).unwrap();
    let noisy = cpu_ref::forward_with(&cfg, &src, &b, &fe.slot_ids, false, true, false).unwrap();
    let ex = cpu_ref::forward_with(&cfg, &src, &b, &fe.slot_ids, false, false, exact).unwrap();
    let (el, ep, etop) = diff(&gpu, &ex.logits, fe.slot_ids.len());
    println!("  end to end vs the CPU reference with the kernels' NVFP4 numerics: max |dlogit| {el:.3}, max |dp| {ep:.4}, \
              top-1 changes {etop}");
    let (dl, dp, top) = diff(&gpu, &cpu.logits, fe.slot_ids.len());
    let flat: Vec<f32> = noisy.logits.iter().flat_map(|r| { let mut v = r.clone(); v.resize(MAX_SLOTS, 0.0); v }).collect();
    let (nl, np, ntop) = diff(&flat, &cpu.logits, fe.slot_ids.len());
    println!("  end to end: GPU vs CPU max |dlogit| {dl:.3}, max |dp| {dp:.4}, top-1 changes {top}/{}; CPU vs CPU with \
              1-ulp embedding noise: max |dlogit| {nl:.3}, max |dp| {np:.4}, top-1 changes {ntop} ({:.0} s of CPU)",
             b.num_branches(), t1.elapsed().as_secs_f64());
    for (r, c) in cpu.logits.iter().enumerate() {
        println!("  answer {r}: A, B logits GPU {:?} CPU {:?}", &gpu[r * MAX_SLOTS..r * MAX_SLOTS + 2], &c[..2]);
    }
    // Real prompts: the model corpus's first requests.
    let pb = prompt_batch(&fe, 4);
    if let Ok(bytes) = std::fs::read(out.join("prompt_logits.json")) {
        let pg: Vec<f32> = serde_json::from_slice(&bytes).unwrap();
        let cpu = cpu_ref::forward(&cfg, &src, &pb, &fe.slot_ids, false).unwrap();
        let noisy = cpu_ref::forward_with(&cfg, &src, &pb, &fe.slot_ids, false, true, false).unwrap();
        let ex = cpu_ref::forward_with(&cfg, &src, &pb, &fe.slot_ids, false, false, exact).unwrap();
        // Over each branch's own slots only (the probabilities qev reports).
        let (mut dpg, mut dpn, mut dpe) = (0f64, 0f64, 0f64);
        let mut tops = (0, 0, 0);
        for (r, ((c, nz), x)) in cpu.logits.iter().zip(&noisy.logits).zip(&ex.logits).enumerate() {
            let k = pb.answer_slots[r] as usize;
            let (g, c, nz, x) = (softmax(&pg[r * MAX_SLOTS..r * MAX_SLOTS + k]), softmax(&c[..k]), softmax(&nz[..k]),
                                 softmax(&x[..k]));
            let d = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            dpg = dpg.max(d(&g, &c));
            dpn = dpn.max(d(&nz, &c));
            dpe = dpe.max(d(&g, &x));
            let am = |p: &[f64]| p.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            tops.0 += (am(&g) != am(&c)) as usize;
            tops.1 += (am(&nz) != am(&c)) as usize;
            tops.2 += (am(&g) != am(&x)) as usize;
        }
        println!("  corpus prompts ({} tokens, {} branches), probabilities over each branch's slots: GPU vs CPU (QDQ) max \
                  |dp| {dpg:.4}, top-1 changes {}; CPU vs CPU with 1-ulp embedding noise: max |dp| {dpn:.4}, top-1 \
                  changes {}; GPU vs CPU with the kernels' NVFP4 numerics: max |dp| {dpe:.4}, top-1 changes {}",
                 pb.num_tokens(), pb.num_branches(), tops.0, tops.1, tops.2);
        assert!(dpg <= (3.0 * dpn).max(0.02), "corpus prompts: GPU vs CPU |dp| {dpg} far outside the CPU's own noise {dpn}");
    }
}

// ---------------------------------------------------------------------------------------------------------
// Long inputs (G2). Without long-context reference data (workstream L1 builds it), the engine is checked at long
// branches against the CPU reference stage by stage on sampled rows (the attention block of a sampled row needs every
// row's keys and values, which the CPU computes from the GPU's input to the layer), and for batch invariance.

/// Rows to check in a long batch: around every window and chunk boundary of the long prefix, its end, and the first,
/// middle and last rows of every other segment.
fn long_rows(b: &DecisionBatch, window: usize) -> Vec<usize> {
    let mut rows = Vec::new();
    for s in &b.segments {
        if s.parent < -1 || s.len == 0 {
            continue;
        }
        let (a, n) = (s.start as usize, s.len as usize);
        let mut add = |o: usize| {
            if o < n {
                rows.push(a + o);
            }
        };
        for o in [0, 1, n / 2, n - 1] {
            add(o);
        }
        if n > window {
            for o in [window - 1, window, window + 1, 2 * window + 3, n - window - 1, n - window, n - 2] {
                add(o);
            }
            let mut c = 32768;
            while c < n {
                add(c - 1);
                add(c);
                c += 32768;
            }
            for i in 1..8 {
                add(n * i / 8 + 7);
            }
        }
    }
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// Teacher-forced stage checks of `layers` on the rows `rows` only. `full(name)` gives a tap over every row (only the
/// layer inputs `layer{i-1}` are needed in full), `part(name)` a tap over `rows`.
fn check_stages_rows(st: &mut cpu_ref::Stages, full: &dyn Fn(&str) -> Vec<f32>, part: &dyn Fn(&str) -> Vec<f32>,
                     b: &DecisionBatch, rows: &[usize], layers: &[usize]) -> Vec<(String, f32, f32)> {
    let (h, n) = (st.cfg.text_config.hidden_size, rows.len());
    let it = st.cfg.text_config.intermediate_size;
    let t_all = st.t;
    let mut out = Vec::new();
    for &i in layers {
        let x_in = if i == 0 { st.embed(b).unwrap() } else { full(&format!("layer{}", i - 1)) };
        st.t = t_all;
        let attn = st.attn_rows(i, &x_in, rows).unwrap();
        let (mid, gu, mlp, moe, lay) = (part(&format!("mid{i}")), part(&format!("gu{i}")), part(&format!("mlp{i}")),
                                         part(&format!("moe{i}")), part(&format!("layer{i}")));
        // The per-row stages over the sampled rows as a batch of their own.
        st.t = n;
        let stages: Vec<(&str, Vec<f32>, &Vec<f32>, usize)> = vec![
            ("attention block", attn, &mid, h),
            ("dense gate/up", st.mlp_gate_up(i, &mid).unwrap(), &gu, 2 * it),
            ("dense down", st.mlp_down(i, &gu).unwrap(), &mlp, h),
            ("moe", st.moe(i, &mid).unwrap(), &moe, h),
            ("layer end", st.layer_end(i, &mid, &mlp, &moe).unwrap(), &lay, h),
        ];
        for (name, want, got, cols) in stages {
            let (mx, p90) = row_err(got, &want, cols, n);
            println!("  layer {i:>2} {name:<16} max err/rowmax {mx:.2e}, p90 {p90:.2e} ({n} rows)");
            out.push((name.to_string(), mx, p90));
        }
    }
    st.t = t_all;
    out
}

fn take_rows(v: &[f32], rows: &[usize], cols: usize) -> Vec<f32> {
    rows.iter().flat_map(|&r| v[r * cols..(r + 1) * cols].to_vec()).collect()
}

/// Long synthetic inputs on the tiny model with groundhog-1's 1,024-token window: a prefix of `$SYSONE_G4_LONG_PREFIX`
/// tokens (default 40,000: several windows, two MoE chunks) with two questions, and a short request after it. Stages
/// vs the CPU reference on sampled rows (positions up to the end of the long branch), and batch invariance: each
/// request alone equals its rows packed, bit for bit.
#[test]
fn tiny_long_context_stages_and_batch_invariance() {
    let p: usize = std::env::var("SYSONE_G4_LONG_PREFIX").ok().and_then(|v| v.parse().ok()).unwrap_or(40_000);
    let spec = TinySpec { window: 1024, ..TinySpec::default() };
    let dir = tiny_dir("long", &spec, 0x10_6);
    let slots: Vec<u32> = (300..326).collect();
    let mut rng = Rng(101);
    let v = spec.vocab as u32;
    let b = batch(&mut rng, v, &[(p, &[300usize, 1500][..]), (1200, &[40][..])], 26);
    let t = b.num_tokens();
    let bucket = t.next_power_of_two();
    let layers: Vec<usize> = (0..spec.full.len()).collect();
    let taps = sysone::engine::forward::Taps { layers: layers.clone(), sublayers: true, ..Default::default() };
    let mut e = Gemma4Engine::load(&dir, &slots, EngineOptions { taps, ..opts(&[4096, bucket]) }).unwrap();
    let t0 = std::time::Instant::now();
    let gpu = e.run(&b).unwrap();
    println!("tiny, long: {t} tokens (bucket {bucket}), {:.1} s", t0.elapsed().as_secs_f64());
    assert!(gpu.data[..b.num_branches() * MAX_SLOTS].iter().all(|x| x.is_finite()));
    let cfg = Gemma4Config::load(&dir).unwrap();
    let src = G4Source::open(&dir).unwrap();
    let mut st = cpu_ref::Stages::new(&cfg, &src, &b);
    st.exact = e.numerics() == Nvfp4Numerics::Fp4;
    let rows = long_rows(&b, spec.window);
    let h = spec.hidden;
    let it = spec.inter;
    let full = |n: &str| e.read_tap(n, t).unwrap();
    let part = |n: &str| {
        let cols = if n.starts_with("gu") { 2 * it } else { h };
        let all = if cols == h { e.read_tap(n, t).unwrap() } else {
            sysone::engine::graph::tensor::bf16_from_bytes(&e.read_value(e.fwd.taps.iter().find(|(x, _)| x == n).unwrap().1, t).unwrap())
        };
        take_rows(&all, &rows, cols)
    };
    let t1 = std::time::Instant::now();
    let res = check_stages_rows(&mut st, &full, &part, &b, &rows, &layers);
    println!("  CPU stage checks on {} rows: {:.0} s", rows.len(), t1.elapsed().as_secs_f64());
    assert_stages(&res);
    // Batch invariance at long lengths: the long request alone, and the short request alone (its rows sit after
    // the long one's when packed).
    let (n0, n1) = (2, 1);
    for (which, row0) in [((p, vec![300usize, 1500]), 0usize), ((1200, vec![40]), n0)] {
        let mut one = DecisionBatch::default();
        let segs = &b.segments;
        let pi = if row0 == 0 { 0 } else { 3 };
        let pre = &b.token_ids[segs[pi].start as usize..segs[pi].end() as usize];
        assert_eq!(pre.len(), which.0);
        let sufs: Vec<&[u32]> = (pi + 1..pi + 1 + which.1.len())
            .map(|j| &b.token_ids[segs[j].start as usize..segs[j].end() as usize]).collect();
        let br: Vec<(&[u32], u16)> = sufs.iter().map(|x| (*x, 26)).collect();
        one.push_request(pre, &br).unwrap();
        let l = e.run(&one).unwrap();
        let k = one.num_branches();
        assert_eq!(l.data[..k * MAX_SLOTS], gpu.data[row0 * MAX_SLOTS..(row0 + k) * MAX_SLOTS],
                   "long batch: request {row0} alone != packed");
    }
    let _ = n1;
    println!("  each request alone == packed, bit for bit");
    let _ = std::fs::remove_dir_all(&dir);
}

fn long_real_tokens() -> usize {
    std::env::var("SYSONE_G4_LONG_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(33_000)
}

/// The real-weights long batch: a `long_real_tokens()`-token state with two questions, then a short request.
fn real_long_batch() -> DecisionBatch {
    let mut rng = Rng(17);
    batch(&mut rng, 200_000, &[(long_real_tokens(), &[200usize, 60][..]), (500, &[30][..])], 2)
}

fn long_out() -> PathBuf {
    std::env::var_os("SYSONE_G4_LONG_OUT").map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("sysone-g4-real-long-{}", long_real_tokens())))
}

/// GPU, real weights, long branch (G2; `--ignored`, minutes): a `$SYSONE_G4_LONG_TOKENS`-token state (default
/// 33,000) with two questions and a short request packed after it. Finite logits; each request alone equals its rows
/// packed, bit for bit; saves the taps the CPU check needs (`real_checkpoint_long_cpu`): layers 0, 5 and 29 on the
/// sampled rows of [`long_rows`] and the full inputs of layers 5 and 29.
#[test]
#[ignore]
fn real_checkpoint_long() {
    let Some(dir) = real_dir() else {
        eprintln!("skipped: no groundhog-1 checkpoint");
        return;
    };
    let fe = sysone::frontend::Frontend::load(&dir, sysone::frontend::Limits::default()).unwrap();
    let b = real_long_batch();
    let t = b.num_tokens();
    let taps = sysone::engine::forward::Taps { layers: REAL_TAPS.to_vec(), sublayers: true, ..Default::default() };
    let mut e = Gemma4Engine::load(&dir, &fe.slot_ids, EngineOptions { taps, ..opts(&[t.next_power_of_two()]) }).unwrap();
    let t0 = std::time::Instant::now();
    let gpu = e.run(&b).unwrap();
    println!("real weights, long: {t} tokens (bucket {}), first step {:.1} s; arena {:.2} GiB, MoE scratch {:.2} GiB",
             t.next_power_of_two(), t0.elapsed().as_secs_f64(), e.arena_bytes() as f64 / (1u64 << 30) as f64,
             e.moe_scratch_bytes() as f64 / (1u64 << 30) as f64);
    let rows_l = &gpu.data[..b.num_branches() * MAX_SLOTS];
    assert!(rows_l.iter().all(|x| x.is_finite()));
    let out = long_out();
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("logits.json"), serde_json::to_vec(&rows_l.to_vec()).unwrap()).unwrap();
    let window = Gemma4Config::load(&dir).unwrap().text_config.sliding_window;
    let rows = long_rows(&b, window);
    let h = 2816;
    for (name, v) in &e.fwd.taps {
        let bytes = e.read_value(*v, t).unwrap();
        let cols = bytes.len() / 2 / t;
        if name == "layer4" || name == "layer28" {
            std::fs::write(out.join(format!("{name}.bf16")), &bytes).unwrap();
        }
        let part: Vec<u8> = rows.iter().flat_map(|&r| bytes[r * cols * 2..(r + 1) * cols * 2].to_vec()).collect();
        std::fs::write(out.join(format!("{name}.rows.bf16")), part).unwrap();
        let _ = h;
    }
    // Batch invariance at long lengths: each request alone.
    let segs = b.segments.clone();
    let mut row0 = 0;
    let mut i = 0;
    while i < segs.len() {
        let p = segs[i];
        let mut sufs = Vec::new();
        let mut j = i + 1;
        while j < segs.len() && segs[j].parent == i as i32 {
            sufs.push(&b.token_ids[segs[j].start as usize..segs[j].end() as usize]);
            j += 1;
        }
        let mut one = DecisionBatch::default();
        let br: Vec<(&[u32], u16)> = sufs.iter().map(|x| (*x, 2)).collect();
        one.push_request(&b.token_ids[p.start as usize..p.end() as usize], &br).unwrap();
        let l = e.run(&one).unwrap();
        let k = one.num_branches();
        assert_eq!(l.data[..k * MAX_SLOTS], gpu.data[row0 * MAX_SLOTS..(row0 + k) * MAX_SLOTS],
                   "real weights, long batch: request at answer {row0} alone != packed");
        row0 += k;
        i = j;
    }
    println!("real weights, long: each request alone == packed, bit for bit; taps saved to {}", out.display());
}

/// CPU only, after `real_checkpoint_long`: the stages of layers 0, 5 and 29 on the sampled rows of the long batch,
/// teacher-forced, against the CPU reference over the real weights.
#[test]
#[ignore]
fn real_checkpoint_long_cpu() {
    let Some(dir) = real_dir() else {
        eprintln!("skipped: no groundhog-1 checkpoint");
        return;
    };
    let out = long_out();
    let cfg = Gemma4Config::load(&dir).unwrap();
    let src = G4Source::open(&dir).unwrap();
    let b = real_long_batch();
    let rows = long_rows(&b, cfg.text_config.sliding_window);
    let mut st = cpu_ref::Stages::new(&cfg, &src, &b);
    st.exact = Nvfp4Numerics::from_env().unwrap() == Nvfp4Numerics::Fp4;
    let read = |f: String| sysone::engine::graph::tensor::bf16_from_bytes(&std::fs::read(out.join(&f))
        .unwrap_or_else(|e| panic!("{f}: {e} (run real_checkpoint_long first)")));
    let full = |n: &str| read(format!("{n}.bf16"));
    let part = |n: &str| read(format!("{n}.rows.bf16"));
    let t0 = std::time::Instant::now();
    println!("real weights, long: {} tokens, {} sampled rows (positions up to {}):", b.num_tokens(), rows.len(),
             b.segments.iter().map(|s| s.pos0 + s.len).max().unwrap());
    let res = check_stages_rows(&mut st, &full, &part, &b, &rows, &[0, 5, 29]);
    println!("  {:.0} s of CPU", t0.elapsed().as_secs_f64());
    assert_stages(&res);
}
