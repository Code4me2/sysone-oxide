//! groundhog-1's corpus gates (`[groundhog.*]` of tests/tolerances.toml, fixed by R1 from reference-only data,
//! docs/R1.md) evaluated on the sysone Gemma 4 engine. One test, one engine load (about 16 GiB of weights):
//!
//! - **e2e** `[groundhog.e2e]` / `[groundhog.e2e.card]`: every corpus request of `corpus.json` (265 requests, 658
//!   branches, branches <= 4096 tokens) run alone through the frontend and the engine; per option |dp| and |dlogit|
//!   vs the golden `gh_batched` (p99, max), over all requests and over the <= 624-token card subset; the top choice
//!   must agree wherever the golden's top-1 margin exceeds `top1_margin`. The prefix and suffix token ids are checked
//!   against the golden's sha256 first (the same prompts). The other four reference realizations are reported.
//! - **batch invariance** `[groundhog.batch_invariance]`: each request alone vs packed with others (greedy groups up
//!   to 16,384 tokens) and vs alone in a 4x larger bucket: max |dp| and |dlogit| (bit-identity is reported).
//! - **hidden** `[groundhog.hidden.<tap>]`: the 9 tap requests alone, the residual stream after layers 0, 4, 5, 15,
//!   28, 29 and the final norm over every prefix and suffix row, vs the golden's bf16 taps
//!   (`<sysone-ref>/golden/dev/groundhog/taps/gh_batched/`): per row e = ||h - h_golden|| / ||h_golden||, gated on
//!   mean and p99 per tap.
//!
//! **bf16-anchored gates** `[groundhog_bf16.*]` (B1, docs/B1.md, fixed from reference-only data): e2e and card vs the
//! bf16 golden `bf_batched` (per option |dp| mean, p99, max; |dlogit| p99, max; the top-1 disagreement rate over
//! multi-option branches; flips above `top1_margin`) and the hidden taps vs `taps/bf_batched` (mean, p50, p99).
//!
//! **Which gates bind** follows the engine's NVFP4 numerics (`SYSONE_G4_FP4_GEMM`, the user's gate policy, docs/B1.md):
//! - `qdq` (the default): every `[groundhog]` gate; the `[groundhog_bf16]` results are reported only.
//! - `fp4` (native FP4): every `[groundhog_bf16]` gate plus `[groundhog]` e2e, card, top-1 and batch invariance;
//!   `[groundhog.hidden.*]` is replaced by `[groundhog_bf16.hidden.*]` and reported only.
//!
//! The eval gates run through the HTTP server: `reference/groundhog/run_sysone.sh` (the binding set follows the
//! server's `nvfp4_gemm`: an fp4 server also binds `[groundhog_bf16.eval]`).
//! `groundhog_layer_diag` (ignored, not a gate) compares sublayers with the reference's (docs/G0.md).
//! The candidate's corpus results are written (outside the repo) to
//! `<sysone-ref>/golden/dev/groundhog/candidates/<name>/corpus.json` in the reference runs' format.
//!
//! Needs the GPU and `~/Desktop/hf_models/groundhog-1-nvfp4` (`$SYSONE_G4_DIR`):
//! `scripts/gpu.sh cargo test --release --test groundhog_gates -- --ignored --nocapture`

use std::collections::HashMap;
use std::path::PathBuf;

use serde_json::Value;
use sha2::{Digest, Sha256};
use sysone::contract::DecisionEngine;
use sysone::engine::config::checkpoint_profile;
use sysone::engine::forward::Taps;
use sysone::engine::gemma4::engine::Gemma4Engine;
use sysone::engine::goldens::{self, SafeTensors};
use sysone::engine::gpu::EngineOptions;
use sysone::frontend::{Frontend, Limits, Plan, pyjson};
use sysone::engine::gemma4::kernels::Nvfp4Numerics;
use sysone::tolerances::{GroundhogBf16Gates, GroundhogGates, Stats, Tolerances};

const TAP_LAYERS: [usize; 6] = [0, 4, 5, 15, 28, 29];
const REF_RUNS: [&str; 5] = ["gh_batched", "gh_batched_r2", "gh_sequential", "gh_perq", "gh_perq_bN"];

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn model_dir() -> PathBuf {
    std::env::var_os("SYSONE_G4_DIR").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/velvet/Desktop/hf_models/groundhog-1-nvfp4"))
}

fn ref_dir() -> PathBuf {
    std::env::var_os("SYSONE_REF").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/home/velvet/Desktop/sysone-ref"))
}

fn golden() -> PathBuf {
    repo().join("tests/golden/dev/groundhog")
}

/// `ghref.sha256_ids`: sha256 of `json.dumps(ids, separators=(",", ":"))`.
fn sha_ids(ids: &[u32]) -> String {
    let s = format!("[{}]", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    Sha256::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

struct Req {
    id: String,
    card: bool,
    taps: bool,
    plan: Plan,
}

/// The corpus.json selection, planned by the frontend (`run.py load_set("corpus")`: bodies from the render corpus
/// and the groundhog extras, each with its own debias).
fn load_corpus(fe: &Frontend) -> Vec<Req> {
    let sel: Value = serde_json::from_str(&std::fs::read_to_string(golden().join("corpus.json")).unwrap()).unwrap();
    let mut bodies: HashMap<String, (String, i64)> = HashMap::new();
    for key in ["corpus", "corpus_extra"] {
        let text = std::fs::read_to_string(repo().join(sel[key].as_str().unwrap())).unwrap();
        for line in text.split('\n').filter(|l| !l.trim().is_empty()) {
            let j = pyjson::parse(line.as_bytes()).unwrap();
            let id = j.get("id").and_then(|v| v.as_str()).unwrap().to_string();
            let debias = match j.get("debias") {
                Some(pyjson::Json::Int(n)) => n.parse().unwrap(),
                _ => 1,
            };
            bodies.insert(id, (j.get("body").unwrap().dumps_compact().unwrap(), debias));
        }
    }
    sel["selected"].as_array().unwrap().iter().map(|e| {
        let id = e["id"].as_str().unwrap().to_string();
        let (body, debias) = &bodies[&id];
        let req = sysone::api::schema::SystemOneRequest::from_body(body.as_bytes())
            .unwrap_or_else(|e| panic!("{id}: request rejected: {e:?}"));
        let plan = fe.plan(&req, *debias).unwrap_or_else(|e| panic!("{id}: {e}"));
        Req { card: e["tier"] == "card", taps: e["taps"].as_bool().unwrap_or(false), id, plan }
    }).collect()
}

/// A reference corpus run: id -> (prefix sha, [(suffix sha, logits, probs)]).
type Run = HashMap<String, (String, Vec<(String, Vec<f64>, Vec<f64>)>)>;

fn load_run(name: &str) -> Run {
    let v: Value =
        serde_json::from_str(&std::fs::read_to_string(golden().join(format!("corpus/runs/{name}.json"))).unwrap()).unwrap();
    assert!(v["missing"].as_array().unwrap().is_empty(), "{name}: requests missing");
    let f = |x: &Value| x.as_array().unwrap().iter().map(|y| y.as_f64().unwrap()).collect::<Vec<_>>();
    v["results"].as_array().unwrap().iter().map(|r| {
        let br = r["branches"].as_array().unwrap().iter()
            .map(|b| (b["suffix_sha256"].as_str().unwrap().to_string(), f(&b["logits"]), f(&b["probs"]))).collect();
        (r["id"].as_str().unwrap().to_string(), (r["prefix_sha256"].as_str().unwrap().to_string(), br))
    }).collect()
}

fn argmax(p: &[f64]) -> usize {
    // Python's max(range(n), key=...) keeps the first maximum.
    let mut best = 0;
    for (i, &x) in p.iter().enumerate() {
        if x > p[best] {
            best = i;
        }
    }
    best
}

fn margin(p: &[f64]) -> f64 {
    let mut s = p.to_vec();
    s.sort_by(|a, b| b.total_cmp(a));
    if s.len() > 1 { s[0] - s[1] } else { 1.0 }
}

struct Cmp {
    dp: Vec<f64>,
    dl: Vec<f64>,
    /// branches with more than one option (the top-1 disagreement rate's denominator)
    multi: usize,
    /// (id, branch, golden margin, our margin)
    flips: Vec<(String, usize, f64, f64)>,
}

/// `gates.py compare_branches(ours, gold, ids)`.
fn compare(ours: &HashMap<String, Vec<Vec<f64>>>, gold: &Run, ids: &[&str]) -> Cmp {
    let mut c = Cmp { dp: vec![], dl: vec![], multi: 0, flips: vec![] };
    for id in ids {
        let (_, gb) = &gold[*id];
        let ob = &ours[*id];
        assert_eq!(ob.len(), gb.len(), "{id}: branch count");
        for (i, (x, (_, gl, gp))) in ob.iter().zip(gb).enumerate() {
            assert_eq!(x.len(), gl.len(), "{id} branch {i}: slot count");
            let px = goldens::softmax(x);
            c.dp.extend(px.iter().zip(gp).map(|(a, b)| (a - b).abs()));
            c.dl.extend(x.iter().zip(gl).map(|(a, b)| (a - b).abs()));
            c.multi += (x.len() > 1) as usize;
            if x.len() > 1 && argmax(&px) != argmax(gp) {
                c.flips.push((id.to_string(), i, margin(gp), margin(&px)));
            }
        }
    }
    c
}

fn rows_of(l: &sysone::contract::SlotLogits, first: usize, p: &Plan) -> Vec<Vec<f64>> {
    p.branches.iter().enumerate().map(|(i, b)| l.row(first + i, b.n_slots()).iter().map(|&x| x as f64).collect()).collect()
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

#[test]
#[ignore]
fn groundhog_gates() {
    let dir = model_dir();
    let t = Tolerances::load_default().unwrap();
    let g = GroundhogGates::load(&t).unwrap();
    let g16 = GroundhogBf16Gates::load(&t).unwrap();
    let (_, profile) = checkpoint_profile(&dir).unwrap();
    let fe = Frontend::load(&dir, Limits { max_branch_tokens: profile.max_branch_tokens,
                                           max_request_tokens: profile.max_request_tokens })
        .unwrap();
    let reqs = load_corpus(&fe);
    let gold = load_run(&g.golden);
    let gold16 = load_run(&g16.golden);
    let mut failed: Vec<String> = Vec::new();
    // results of gates that do not bind in this mode (reported, never asserted)
    let mut info_failed: Vec<String> = Vec::new();

    // Same prompts as the reference (token ids by sha256).
    let mut tok_mismatch = Vec::new();
    for r in &reqs {
        let (psha, gb) = &gold[&r.id];
        if &sha_ids(&r.plan.prefix_ids) != psha
            || r.plan.branches.iter().zip(gb).any(|(b, (s, _, _))| &sha_ids(&b.suffix_ids) != s)
            || r.plan.branches.len() != gb.len()
        {
            tok_mismatch.push(r.id.clone());
        }
    }
    println!("tokenization: {} of {} requests have the golden's prefix and suffix ids ({} branches)",
             reqs.len() - tok_mismatch.len(), reqs.len(), reqs.iter().map(|r| r.plan.branches.len()).sum::<usize>());
    assert!(tok_mismatch.is_empty(), "token ids differ from the golden: {tok_mismatch:?}");

    let taps = Taps { layers: TAP_LAYERS.to_vec(), norm: true, ..Default::default() };
    let opts = EngineOptions { buckets: EngineOptions::buckets_up_to(16384), warmup: false, taps, ..Default::default() };
    let t0 = std::time::Instant::now();
    let mut e = Gemma4Engine::load(&dir, &fe.slot_ids, opts).unwrap();
    println!("engine loaded in {:.0} s", t0.elapsed().as_secs_f64());
    let numerics = e.numerics();
    let native_fp4 = numerics == Nvfp4Numerics::Fp4;
    println!("NVFP4 numerics {}: binding gates {}", numerics.name(),
             if native_fp4 { "[groundhog_bf16] + [groundhog] e2e/card/top-1/batch invariance (R1 hidden reported only)" }
             else { "[groundhog] (all; [groundhog_bf16] reported only)" });

    // ---- alone ----
    let t1 = std::time::Instant::now();
    let mut alone: HashMap<String, Vec<Vec<f64>>> = HashMap::new();
    let mut hidden: HashMap<&str, Vec<f64>> = GroundhogGates::TAPS.iter().map(|t| (*t, Vec::new())).collect();
    let mut hidden_kind: HashMap<(&str, bool), Vec<f64>> = HashMap::new();
    let mut hidden16: HashMap<&str, Vec<f64>> = GroundhogGates::TAPS.iter().map(|t| (*t, Vec::new())).collect();
    for r in &reqs {
        let (b, first) = goldens::batch_of(&[&r.plan]).unwrap();
        let l = e.run(&b).unwrap();
        assert_eq!(e.last.steps, 1, "{}: split", r.id);
        alone.insert(r.id.clone(), rows_of(&l, first[0], &r.plan));
        if r.taps {
            let path = ref_dir().join(format!("golden/dev/groundhog/taps/{}/{}.safetensors", g.golden, r.id));
            let st = SafeTensors::read(&path).unwrap();
            let path16 = ref_dir().join(format!("golden/dev/groundhog/taps/{}/{}.safetensors", g16.golden, r.id));
            let st16 = SafeTensors::read(&path16).unwrap();
            let p = r.plan.prefix_ids.len();
            let gp: Vec<u32> = st.i64("ids/prefix").unwrap().iter().map(|&x| x as u32).collect();
            assert_eq!(gp, r.plan.prefix_ids, "{}: tap prefix ids", r.id);
            let gp16: Vec<u32> = st16.i64("ids/prefix").unwrap().iter().map(|&x| x as u32).collect();
            assert_eq!(gp16, r.plan.prefix_ids, "{}: bf16 tap prefix ids", r.id);
            let hdim = 2816;
            for tap in GroundhogGates::TAPS {
                let ours = e.read_tap(tap, b.num_tokens()).unwrap();
                let mut segs = vec![("prefix".to_string(), 0usize, p)];
                let mut off = p;
                for (i, br) in r.plan.branches.iter().enumerate() {
                    segs.push((format!("suffix{i}"), off, br.suffix_ids.len()));
                    off += br.suffix_ids.len();
                }
                assert_eq!(off, b.num_tokens());
                for (name, start, n) in segs {
                    let gv = st.bf16(&format!("{tap}/{name}")).unwrap();
                    assert_eq!(gv.len(), n * hdim, "{} {tap}/{name}: rows", r.id);
                    let gv16 = st16.bf16(&format!("{tap}/{name}")).unwrap();
                    assert_eq!(gv16.len(), n * hdim, "{} bf16 {tap}/{name}: rows", r.id);
                    for row in 0..n {
                        let o = &ours[(start + row) * hdim..(start + row + 1) * hdim];
                        let rel_to = |gr: &[f32]| {
                            let (mut num, mut den) = (0f64, 0f64);
                            for (a, b) in o.iter().zip(gr) {
                                num += ((*a as f64) - (*b as f64)).powi(2);
                                den += (*b as f64).powi(2);
                            }
                            num.sqrt() / den.sqrt().max(1e-30)
                        };
                        let rel = rel_to(&gv[row * hdim..(row + 1) * hdim]);
                        hidden.get_mut(tap).unwrap().push(rel);
                        hidden_kind.entry((tap, name == "prefix")).or_default().push(rel);
                        hidden16.get_mut(tap).unwrap().push(rel_to(&gv16[row * hdim..(row + 1) * hdim]));
                    }
                }
            }
        }
    }
    let n_br: usize = alone.values().map(Vec::len).sum();
    println!("ran {} requests ({n_br} branches) alone in {:.1} s", reqs.len(), t1.elapsed().as_secs_f64());

    // ---- e2e ----
    let ids_all: Vec<&str> = reqs.iter().map(|r| r.id.as_str()).collect();
    let ids_card: Vec<&str> = reqs.iter().filter(|r| r.card).map(|r| r.id.as_str()).collect();
    for run in REF_RUNS {
        let rr = if run == g.golden { gold.clone() } else { load_run(run) };
        for (what, ids, gate) in [("all", &ids_all, Some(&g.e2e)), ("card", &ids_card, Some(&g.e2e_card))] {
            let c = compare(&alone, &rr, ids);
            let (dp, dl) = (Stats::of(&c.dp).unwrap(), Stats::of(&c.dl).unwrap());
            let maxm = c.flips.iter().map(|f| f.2).fold(0.0, f64::max);
            println!("sysone vs {run} [{what}, {} requests]: dp {dp} mean={:.3e}; dlogit {dl}; top-1 flips {} (max ref \
                      margin {maxm:.4})", ids.len(), mean(&c.dp), c.flips.len());
            if run != g.golden {
                continue;
            }
            let gate = gate.unwrap();
            println!("    gate: dp_p99 {} dp_max {} dlogit_p99 {} dlogit_max {}", gate.dp_p99, gate.dp_max, gate.dlogit_p99,
                     gate.dlogit_max);
            for f in gate.failures(&dp, &dl) {
                failed.push(format!("e2e.{what}: {f}"));
            }
            if what == "all" {
                for (id, b, m, om) in &c.flips {
                    println!("    flip {id} branch {b}: golden margin {m:.4}, ours {om:.4}");
                    if *m > g.top1_margin {
                        failed.push(format!("e2e top1: {id} branch {b} flips at golden margin {m:.4} > {}", g.top1_margin));
                    }
                }
            }
        }
    }

    // ---- e2e vs the bf16 golden ([groundhog_bf16.e2e], `gates_bf16.py compare`) ----
    for (what, ids, gate) in [("all", &ids_all, &g16.e2e), ("card", &ids_card, &g16.e2e_card)] {
        let c = compare(&alone, &gold16, ids);
        let (dp, dl) = (Stats::of(&c.dp).unwrap(), Stats::of(&c.dl).unwrap());
        let disagree = if c.multi == 0 { 0.0 } else { c.flips.len() as f64 / c.multi as f64 }; // as gates_bf16.py
        let margins: Vec<f64> = c.flips.iter().map(|f| f.2).collect();
        let maxm = margins.iter().copied().fold(0.0, f64::max);
        println!("sysone vs {} [{what}, {} requests]: dp {dp} mean={:.4e}; dlogit {dl}; top-1 flips {}/{} = {disagree:.4} \
                  (max bf16 margin {maxm:.4})", g16.golden, ids.len(), mean(&c.dp), c.flips.len(), c.multi);
        println!("    bf16 gate: dp_mean {} dp_p99 {} dp_max {} dlogit_p99 {} dlogit_max {} top1_disagree {} top1_margin {}",
                 gate.dp_mean, gate.prob.dp_p99, gate.prob.dp_max, gate.prob.dlogit_p99, gate.prob.dlogit_max,
                 gate.top1_disagree, gate.top1_margin);
        for f in gate.failures(&dp, mean(&c.dp), &dl, disagree, &margins) {
            (if native_fp4 { &mut failed } else { &mut info_failed }).push(format!("bf16 e2e.{what}: {f}"));
        }
    }

    // ---- hidden ----
    for tap in GroundhogGates::TAPS {
        let v = &hidden[tap];
        let s = Stats::of(v).unwrap();
        let (lm, lp) = g.hidden[GroundhogGates::TAPS.iter().position(|x| *x == tap).unwrap()];
        let pre = Stats::of(&hidden_kind[&(tap, true)]).unwrap();
        let suf = Stats::of(&hidden_kind[&(tap, false)]).unwrap();
        println!("hidden {tap:7}: rows {} mean {:.4e} (gate {lm}) p99 {:.4e} (gate {lp}) p50 {:.3e} max {:.3e}; prefix p50 \
                  {:.3e} p99 {:.3e}; suffix p50 {:.3e} p99 {:.3e}", s.n, mean(v), s.p99, s.p50, s.max, pre.p50, pre.p99,
                 suf.p50, suf.p99);
        assert_eq!(s.n, g.hidden_rows, "{tap}: rows");
        for f in g.hidden_failures(tap, v).unwrap() {
            (if native_fp4 { &mut info_failed } else { &mut failed }).push(format!("hidden: {f}"));
        }
    }
    for tap in GroundhogGates::TAPS {
        let v = &hidden16[tap];
        let s = Stats::of(v).unwrap();
        let (lm, l50, l99) = g16.hidden[GroundhogGates::TAPS.iter().position(|x| *x == tap).unwrap()];
        println!("bf16 hidden {tap:7}: rows {} mean {:.4e} (gate {lm}) p50 {:.4e} (gate {l50}) p99 {:.4e} (gate {l99}) \
                  max {:.3e}", s.n, mean(v), s.p50, s.p99, s.max);
        assert_eq!(s.n, g16.hidden_rows, "bf16 {tap}: rows");
        for f in g16.hidden_failures(tap, v).unwrap() {
            (if native_fp4 { &mut failed } else { &mut info_failed }).push(format!("bf16 hidden: {f}"));
        }
    }

    // ---- batch invariance ----
    let mut packed: HashMap<String, Vec<Vec<f64>>> = HashMap::new();
    let (mut i, mut groups) = (0, 0);
    while i < reqs.len() {
        let (mut j, mut tokens) = (i, 0);
        while j < reqs.len() && (j == i || tokens + reqs[j].plan.total <= 16384) {
            tokens += reqs[j].plan.total;
            j += 1;
        }
        let group: Vec<&Plan> = reqs[i..j].iter().map(|r| &r.plan).collect();
        let (b, first) = goldens::batch_of(&group).unwrap();
        let l = e.run(&b).unwrap();
        for (k, r) in reqs[i..j].iter().enumerate() {
            packed.insert(r.id.clone(), rows_of(&l, first[k], &r.plan));
        }
        groups += 1;
        i = j;
    }
    println!("packed: {} requests in {groups} steps", reqs.len());
    let mut bigger: HashMap<String, Vec<Vec<f64>>> = HashMap::new();
    for r in &reqs {
        let (b, first) = goldens::batch_of(&[&r.plan]).unwrap();
        let Some(bucket) = e.pick_bucket(&b, b.num_tokens() * 4) else { continue };
        let l = e.step(&b, bucket).unwrap();
        bigger.insert(r.id.clone(), rows_of(&l, first[0], &r.plan));
    }
    let (mut wdp, mut wdl) = (0f64, 0f64);
    for (what, other) in [("packed", &packed), ("4x bucket", &bigger)] {
        let (mut same, mut total, mut dp, mut dl) = (0, 0, vec![], vec![]);
        for (id, br) in other {
            for (x, y) in alone[id].iter().zip(br) {
                total += 1;
                same += (x == y) as usize;
                let (px, py) = (goldens::softmax(x), goldens::softmax(y));
                dp.extend(px.iter().zip(&py).map(|(a, b)| (a - b).abs()));
                dl.extend(x.iter().zip(y).map(|(a, b)| (a - b).abs()));
            }
        }
        let (sp, sl) = (Stats::of(&dp).unwrap(), Stats::of(&dl).unwrap());
        wdp = wdp.max(sp.max);
        wdl = wdl.max(sl.max);
        println!("alone vs {what}: {same}/{total} branches bit-identical; dp {sp}; dlogit {sl}");
    }
    println!("batch invariance: max |dp| {wdp:.3e} (gate {}), max |dlogit| {wdl:.3e} (gate {})", g.batch_dp_max,
             g.batch_dlogit_max);
    if !(wdp <= g.batch_dp_max) {
        failed.push(format!("batch_invariance dp_max {wdp} > {}", g.batch_dp_max));
    }
    if !(wdl <= g.batch_dlogit_max) {
        failed.push(format!("batch_invariance dlogit_max {wdl} > {}", g.batch_dlogit_max));
    }

    // ---- candidate run file (outside the repo) ----
    let name = std::env::var("SYSONE_G4_CANDIDATE").unwrap_or_else(|_| "sysone_g0".into());
    let out = ref_dir().join(format!("golden/dev/groundhog/candidates/{name}"));
    std::fs::create_dir_all(&out).unwrap();
    let results: Vec<Value> = reqs.iter().map(|r| {
        let br: Vec<Value> = r.plan.branches.iter().zip(&alone[&r.id]).map(|(b, l)| serde_json::json!({
            "question": b.question, "chunk": b.chunk, "n_slots": l.len(), "suffix_tokens": b.suffix_ids.len(), "suffix_sha256": sha_ids(&b.suffix_ids),
            "logits": l, "probs": goldens::softmax(l)})).collect();
        serde_json::json!({"id": r.id, "status": 200, "prefix_tokens": r.plan.prefix_ids.len(),
                           "prefix_sha256": sha_ids(&r.plan.prefix_ids), "branches": br})
    }).collect();
    let run = serde_json::json!({"name": name, "set": "corpus", "path": "alone (one request per step)",
                                 "engine": e.info().iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<HashMap<_, _>>(),
                                 "missing": [], "results": results});
    std::fs::write(out.join("corpus.json"), serde_json::to_vec(&run).unwrap()).unwrap();
    println!("candidate run: {}", out.join("corpus.json").display());

    if info_failed.is_empty() {
        println!("non-binding gates in this mode: all pass");
    } else {
        println!("non-binding gates in this mode (reported, not asserted):\n  {}", info_failed.join("\n  "));
    }
    assert!(failed.is_empty(), "groundhog gate failures ({}):\n  {}", numerics.name(), failed.join("\n  "));
    println!("all binding groundhog corpus gates pass ({})", numerics.name());
}

/// Diagnostic (not a gate): sysone's layer sublayers vs the R1 reference's, prefix rows of a few corpus requests,
/// plus CPU-reference stages teacher-forced on the reference's own stage inputs (QDQ and exact NVFP4 numerics).
/// Needs `$SYSONE_G4_REF_SUB`: the output directory of `reference/groundhog/sublayers.py` (the reference's `in{i}`,
/// `mid{i}`, `gate{i}`, `up{i}`, `mlp{i}`, `moe{i}`, `ridx{i}`, `rw{i}`, `layer{i}` of the prefix forward).
/// `SYSONE_G4_DIAG_LAYERS` (default `0,4,5`), `SYSONE_G4_DIAG_GPU=0` for the CPU part only.
#[test]
#[ignore]
fn groundhog_layer_diag() {
    use sysone::engine::gemma4::config::Gemma4Config;
    use sysone::engine::gemma4::cpu_ref::{G4Source, Stages};
    let Some(refdir) = std::env::var_os("SYSONE_G4_REF_SUB").map(PathBuf::from) else { panic!("set SYSONE_G4_REF_SUB") };
    let layers: Vec<usize> = std::env::var("SYSONE_G4_DIAG_LAYERS").unwrap_or_else(|_| "0,4,5".into())
        .split(',').map(|x| x.parse().unwrap()).collect();
    let dir = model_dir();
    let (_, profile) = checkpoint_profile(&dir).unwrap();
    let fe = Frontend::load(&dir, Limits { max_branch_tokens: profile.max_branch_tokens,
                                           max_request_tokens: profile.max_request_tokens }).unwrap();
    let reqs = load_corpus(&fe);
    let cfg = Gemma4Config::load(&dir).unwrap();
    let src = G4Source::open(&dir).unwrap();
    let gpu = std::env::var("SYSONE_G4_DIAG_GPU").map(|v| v != "0").unwrap_or(true);
    let mut e = gpu.then(|| {
        let taps = Taps { layers: layers.clone(), sublayers: true, ..Default::default() };
        Gemma4Engine::load(&dir, &fe.slot_ids, EngineOptions { buckets: EngineOptions::buckets_up_to(4096), warmup: false,
                                                               taps, ..Default::default() }).unwrap()
    });
    let h = 2816;
    // per row relative error of a [rows, n] pair
    let rel = |a: &[f32], b: &[f32], n: usize| -> Vec<f64> {
        a.chunks(n).zip(b.chunks(n)).map(|(x, y)| {
            let (mut num, mut den) = (0f64, 0f64);
            for (p, q) in x.iter().zip(y) {
                num += ((*p as f64) - (*q as f64)).powi(2);
                den += (*q as f64).powi(2);
            }
            num.sqrt() / den.sqrt().max(1e-30)
        }).collect()
    };
    let show = |what: &str, v: &[f64]| {
        let s = Stats::of(v).unwrap();
        let zero = v.iter().filter(|x| **x == 0.0).count();
        println!("  {what:40} mean {:.3e} p50 {:.3e} p99 {:.3e} max {:.3e} (exact rows {zero}/{})", mean(v), s.p50, s.p99,
                 s.max, v.len());
    };
    for entry in std::fs::read_dir(&refdir).unwrap() {
        let path = entry.unwrap().path();
        let id = path.file_stem().unwrap().to_str().unwrap().to_string();
        let r = reqs.iter().find(|r| r.id == id).unwrap();
        let st = SafeTensors::read(&path).unwrap();
        let p = r.plan.prefix_ids.len();
        println!("{id}: prefix {p} rows");
        let get = |n: &str| -> Vec<f32> {
            match st.bf16(n) { Ok(v) => v, Err(_) => st.f32(n).unwrap() }
        };
        if let Some(e) = e.as_mut() {
            let (b, _) = goldens::batch_of(&[&r.plan]).unwrap();
            e.run(&b).unwrap();
            for &i in &layers {
                for (ours, theirs) in [(format!("mid{i}"), format!("mid{i}")), (format!("mlp{i}"), format!("mlp{i}")),
                                       (format!("moe{i}"), format!("moe{i}")), (format!("layer{i}"), format!("layer{i}"))] {
                    let o = e.read_tap(&ours, p).unwrap();
                    show(&format!("GPU {ours} vs ref"), &rel(&o, &get(&theirs), h));
                }
                let gu = e.read_tap(&format!("gu{i}"), p).unwrap();
                let it = gu.len() / p / 2;
                let og: Vec<f32> = gu.chunks(2 * it).flat_map(|r| r[..it].to_vec()).collect();
                let ou: Vec<f32> = gu.chunks(2 * it).flat_map(|r| r[it..].to_vec()).collect();
                show(&format!("GPU gate{i} vs ref"), &rel(&og, &get(&format!("gate{i}")), it));
                show(&format!("GPU up{i} vs ref"), &rel(&ou, &get(&format!("up{i}")), it));
            }
        }
        // CPU stages on the reference's own inputs (prefix rows as one causal block: exact for sliding layers).
        let mut b = sysone::contract::DecisionBatch::default();
        b.push_request(&r.plan.prefix_ids[..p - 1], &[(&r.plan.prefix_ids[p - 1..], 2)]).unwrap();
        for &i in &layers {
            let mid = get(&format!("mid{i}"));
            for exact in [false, true] {
                let mut s = Stages::new(&cfg, &src, &b);
                s.exact = exact;
                let tag = if exact { "exact" } else { "qdq" };
                if cfg.layer_geom(i).sliding {
                    let a = s.attn(i, &get(&format!("in{i}"))).unwrap();
                    show(&format!("CPU attn{i} (from ref in) vs ref mid"), &rel(&a, &mid, h));
                    let gu = s.mlp_gate_up(i, &a).unwrap();
                    let m = s.mlp_down(i, &gu).unwrap();
                    let mo = s.moe(i, &a).unwrap();
                    let l = s.layer_end(i, &a, &m, &mo).unwrap();
                    show(&format!("CPU[{tag}] layer{i} from ref in (own attn) vs ref"), &rel(&l, &get(&format!("layer{i}")), h));
                }
                let gu = s.mlp_gate_up(i, &mid).unwrap();
                let it = gu.len() / p / 2;
                let cg: Vec<f32> = gu.chunks(2 * it).flat_map(|r| r[..it].to_vec()).collect();
                show(&format!("CPU[{tag}] gate{i} (ref mid) vs ref"), &rel(&cg, &get(&format!("gate{i}")), it));
                let m = s.mlp_down(i, &gu).unwrap();
                show(&format!("CPU[{tag}] mlp{i} (ref mid) vs ref"), &rel(&m, &get(&format!("mlp{i}")), h));
                if !exact {
                    let routes = s.route(i, &mid).unwrap();
                    let ri = st.i32(&format!("ridx{i}")).unwrap();
                    let rw = get(&format!("rw{i}"));
                    let k = routes[0].0.len();
                    let (mut set_diff, mut order_diff, mut wmax) = (0, 0, 0f64);
                    for (r, (idx, w)) in routes.iter().enumerate().take(p) {
                        let theirs: Vec<usize> = ri[r * k..(r + 1) * k].iter().map(|&x| x as usize).collect();
                        let (mut a, mut c) = (idx.clone(), theirs.clone());
                        a.sort();
                        c.sort();
                        set_diff += (a != c) as usize;
                        order_diff += (*idx != theirs) as usize;
                        if *idx == theirs {
                            for (x, y) in w.iter().zip(&rw[r * k..(r + 1) * k]) {
                                wmax = wmax.max(((*x as f64) - (*y as f64)).abs());
                            }
                        }
                    }
                    println!("  CPU route{i} (ref mid): top-k set differs in {set_diff}/{p} rows, order in {order_diff}; \
                              max |dw| where equal {wmax:.3e}");
                }
                let mo = s.moe(i, &mid).unwrap();
                show(&format!("CPU[{tag}] moe{i} (ref mid) vs ref"), &rel(&mo, &get(&format!("moe{i}")), h));
                let lc = s.layer_end(i, &mid, &m, &mo).unwrap();
                show(&format!("CPU[{tag}] layer{i} (ref mid, own mlp/moe) vs ref"), &rel(&lc, &get(&format!("layer{i}")), h));
                let lr = s.layer_end(i, &mid, &get(&format!("mlp{i}")), &mo).unwrap();
                show(&format!("CPU[{tag}] layer{i} (ref mid/mlp, own moe) vs ref"), &rel(&lr, &get(&format!("layer{i}")), h));
                let le = s.layer_end(i, &mid, &get(&format!("mlp{i}")), &get(&format!("moe{i}"))).unwrap();
                show(&format!("CPU layer_end{i} (ref mid/mlp/moe) vs ref"), &rel(&le, &get(&format!("layer{i}")), h));
            }
        }
    }
}
