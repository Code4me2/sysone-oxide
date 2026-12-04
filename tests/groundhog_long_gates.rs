//! groundhog-1's long-context gates (`[groundhog_long.*]` of tests/tolerances.toml, fixed by L1 from reference-only
//! data, docs/L1-long.md) evaluated on the sysone Gemma 4 engine. One test, one engine load:
//!
//! - **e2e**: every record of `tests/golden/dev/groundhog/long/set.json` (10 requests, 24 branches, branches of
//!   7.7k-130.8k tokens; requests in `<sysone-ref>/golden/dev/groundhog/long/requests.jsonl`, sha256-checked) run
//!   alone through the frontend and the engine. Per option |dp| and |dlogit| vs the W4A4 golden `gh_long_batched`
//!   (`[groundhog_long.qdq.e2e]`, top-1 flips above `top1_margin`) and vs the bf16 golden `bf_long_batched`
//!   (`[groundhog_long.bf16.e2e]`: dp mean/p99/max, dlogit p99/max, top-1 disagreement, flips above `top1_margin`).
//!   The prefix and suffix token ids are checked against the golden's sha256 first: the same prompts, untruncated.
//!   The other reference realizations are reported.
//! - **eval** `[groundhog_long.qdq.eval]`: the 15 labeled questions, answered from the alone run's slot logits by the
//!   server's own answer assembly (`Frontend::assemble`), vs `gh_long_batched`'s correct count. The same gate on the
//!   live server: `reference/groundhog/run_sysone_long.sh`.
//! - **batch invariance** `[groundhog_long.qdq.batch_invariance]`: each request alone vs packed with others (first
//!   fit, largest first, into the largest bucket, so every record shares a step) and vs alone in a larger bucket.
//!   Both modes must be bit-identical (the user's hard requirement); the gate's limits are reported next to it.
//! - **hidden**: the 5 tap records alone, the residual stream after layers 0, 4, 5, 15, 28, 29 and the final norm on
//!   the reference's sampled rows (`rows/<block>` of the golden tap files: the first rows, the sliding-window edge,
//!   the 32,768 boundary, strided rows, the last 64), per row e = ||h - h_golden|| / ||h_golden||, vs `gh_long_batched`
//!   (`[groundhog_long.qdq.hidden.*]`: mean, p99, per-row max at layers 0/4/5) and vs `bf_long_batched`
//!   (`[groundhog_long.bf16.hidden.*]`: mean, p50, p99, max at layers 0/4/5).
//!
//! **Which gates bind** (the user's policy, docs/L1-long.md "Which mode must pass what"):
//! - `SYSONE_G4_FP4_GEMM=qdq`: every `[groundhog_long.qdq.*]` gate; the bf16-anchored ones are reported.
//! - `fp4` (the default): every `[groundhog_long.bf16.*]` gate plus `qdq.e2e` (with `top1_margin`),
//!   `qdq.batch_invariance` and `qdq.eval`; `[groundhog_long.qdq.hidden.*]` is reported only.
//! - Both: bit-identical alone, packed and in a larger bucket.
//!
//! The limits must admit the set (131,072 tokens per branch; `mix-128k` is a 163,849-token request): the
//! long-context profile (the default for the `fp4` numerics, `G4_LONG_CONTEXT_DEFAULT`; the `qdq` numerics need
//! `SYSONE_G4_PROFILE=long`). Nothing is truncated: a request the frontend refuses fails the test.
//! The candidate's results are written (outside the repo) to
//! `<sysone-ref>/golden/dev/groundhog/candidates/<name>/long.json` in the reference runs' format (`answers` included).
//!
//! Needs the GPU and `~/Desktop/hf_models/groundhog-1-nvfp4` (`$SYSONE_G4_DIR`); about 57 min (alone ~19, packed ~19,
//! larger bucket ~19), engine allocations 82 GiB in `qdq` (weights 15.7, arena with taps 19.3, MoE state 47.2):
//! `SYSONE_G4_PROFILE=long [SYSONE_G4_FP4_GEMM=qdq] SYSONE_G4_CANDIDATE=<name> scripts/gpu.sh cargo test --release \
//!  --test groundhog_long_gates -- --ignored --exact groundhog_long_gates --nocapture`
//! With `SYSONE_G4_CANDIDATE` our sampled tap rows are also written next to the run file (`taps/<record>.safetensors`,
//! the reference taps' layout). `groundhog_long_row_dump` (ignored, not a gate) dumps chosen rows' sublayers.

use std::collections::HashMap;
use std::path::PathBuf;

use serde_json::Value;
use sha2::{Digest, Sha256};
use sysone::api::schema::{Answer, SystemOneRequest};
use sysone::contract::DecisionEngine;
use sysone::engine::config::checkpoint_profile;
use sysone::engine::forward::Taps;
use sysone::engine::gemma4::config::{long_buckets_up_to, long_context};
use sysone::engine::gemma4::engine::Gemma4Engine;
use sysone::engine::gemma4::kernels::Nvfp4Numerics;
use sysone::engine::goldens::{self, SafeTensors};
use sysone::engine::gpu::EngineOptions;
use sysone::frontend::{Frontend, Limits, Plan, pyjson};
use sysone::tolerances::{GroundhogGates, GroundhogLongGates, Stats, Tolerances};

const TAP_LAYERS: [usize; 6] = [0, 4, 5, 15, 28, 29];
const HIDDEN: usize = 2816;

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

fn long() -> PathBuf {
    repo().join("tests/golden/dev/groundhog/long")
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// `ghref.sha256_ids`: sha256 of `json.dumps(ids, separators=(",", ":"))`.
fn sha_ids(ids: &[u32]) -> String {
    let s = format!("[{}]", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    hex(&Sha256::digest(s.as_bytes()))
}

struct Req {
    id: String,
    taps: bool,
    longest: usize,
    /// question id -> gold option label
    gold: Vec<(String, String)>,
    req: SystemOneRequest,
    plan: Plan,
}

/// The long set, planned by the frontend with its limits (no truncation: a refused request fails).
fn load_set(fe: &Frontend) -> Vec<Req> {
    let set: Value = serde_json::from_str(&std::fs::read_to_string(long().join("set.json")).unwrap()).unwrap();
    let path = ref_dir().join(set["requests_file"].as_str().unwrap());
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e} (built by build_long_set.py)", path.display()));
    assert_eq!(hex(&Sha256::digest(&bytes)), set["requests_sha256"].as_str().unwrap(), "{}: sha256", path.display());
    let mut bodies: HashMap<String, String> = HashMap::new();
    for line in std::str::from_utf8(&bytes).unwrap().split('\n').filter(|l| !l.trim().is_empty()) {
        let j = pyjson::parse(line.as_bytes()).unwrap();
        let id = j.get("id").and_then(|v| v.as_str()).unwrap().to_string();
        bodies.insert(id, j.get("request").unwrap().dumps_compact().unwrap());
    }
    set["manifest"].as_array().unwrap().iter().map(|m| {
        let id = m["id"].as_str().unwrap().to_string();
        let body = &bodies[&id];
        let req = SystemOneRequest::from_body(body.as_bytes()).unwrap_or_else(|e| panic!("{id}: request rejected: {e:?}"));
        let debias = m["debias"].as_i64().unwrap();
        let plan = fe.plan(&req, debias).unwrap_or_else(|e| panic!("{id}: refused by the frontend's limits: {e}"));
        let longest = m["longest"].as_u64().unwrap() as usize;
        assert_eq!((plan.longest, plan.total, plan.prefix_ids.len()),
                   (longest, m["total"].as_u64().unwrap() as usize, m["prefix_tokens"].as_u64().unwrap() as usize),
                   "{id}: planned lengths differ from the reference's");
        let gold = m["gold"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string())).collect();
        Req { taps: m["taps"].as_bool().unwrap_or(false), longest, gold, id, req, plan }
    }).collect()
}

/// A reference run: id -> (prefix sha, [(suffix sha, logits, probs)]).
type Run = HashMap<String, (String, Vec<(String, Vec<f64>, Vec<f64>)>)>;

fn load_run(name: &str) -> Option<Run> {
    let p = long().join(format!("runs/{name}.json"));
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&p).ok()?).unwrap();
    let f = |x: &Value| x.as_array().unwrap().iter().map(|y| y.as_f64().unwrap()).collect::<Vec<_>>();
    Some(v["results"].as_array().unwrap().iter().map(|r| {
        let br = r["branches"].as_array().unwrap().iter()
            .map(|b| (b["suffix_sha256"].as_str().unwrap().to_string(), f(&b["logits"]), f(&b["probs"]))).collect();
        (r["id"].as_str().unwrap().to_string(), (r["prefix_sha256"].as_str().unwrap().to_string(), br))
    }).collect())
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

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

struct Cmp {
    requests: usize,
    dp: Vec<f64>,
    dl: Vec<f64>,
    multi: usize,
    /// (id, branch, golden margin, our margin)
    flips: Vec<(String, usize, f64, f64)>,
}

/// `gates_long.py compare(cand, ref, ids)`: over the requests both have.
fn compare(ours: &HashMap<String, Vec<Vec<f64>>>, gold: &Run, ids: &[&str]) -> Cmp {
    let mut c = Cmp { requests: 0, dp: vec![], dl: vec![], multi: 0, flips: vec![] };
    for id in ids {
        let (Some((_, gb)), Some(ob)) = (gold.get(*id), ours.get(*id)) else { continue };
        c.requests += 1;
        assert_eq!(ob.len(), gb.len(), "{id}: branch count");
        for (i, (x, (_, gl, gp))) in ob.iter().zip(gb).enumerate() {
            assert_eq!(x.len(), gl.len(), "{id} branch {i}: slot count");
            let px = goldens::softmax(x);
            c.dp.extend(px.iter().zip(gp).map(|(a, b)| (a - b).abs()));
            c.dl.extend(x.iter().zip(gl).map(|(a, b)| (a - b).abs()));
            if x.len() > 1 {
                c.multi += 1;
                if argmax(&px) != argmax(gp) {
                    c.flips.push((id.to_string(), i, margin(gp), margin(&px)));
                }
            }
        }
    }
    c
}

fn rows_of(l: &sysone::contract::SlotLogits, first: usize, p: &Plan) -> Vec<Vec<f64>> {
    p.branches.iter().enumerate().map(|(i, b)| l.row(first + i, b.n_slots()).iter().map(|&x| x as f64).collect()).collect()
}

fn rel(o: &[f32], g: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in o.iter().zip(g) {
        num += ((*a as f64) - (*b as f64)).powi(2);
        den += (*b as f64).powi(2);
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

/// Per question: (correct, p(gold), our choice), from the server's answer assembly over `logits`.
fn labeled(fe: &Frontend, r: &Req, logits: &[Vec<f64>]) -> Vec<(String, bool, f64, String)> {
    let rows: Vec<Vec<f32>> = logits.iter().map(|l| l.iter().map(|&x| x as f32).collect()).collect();
    let out = fe.assemble(&r.req, &r.plan, |i| rows[i].as_slice(), None).unwrap();
    r.gold.iter().map(|(qid, gold)| {
        let a = &out.answers.iter().find(|(q, _)| q == qid).unwrap_or_else(|| panic!("{}: no answer {qid}", r.id)).1;
        let Answer::Choice { probabilities, .. } = a else { panic!("{}/{qid}: not a choice", r.id) };
        let p: Vec<f64> = probabilities.iter().map(|x| x.1).collect();
        let best = &probabilities[argmax(&p)].0;
        let pg = probabilities.iter().find(|x| &x.0 == gold).unwrap_or_else(|| panic!("{}/{qid}: gold not an option", r.id)).1;
        (format!("{}/{qid}", r.id), best == gold, pg, best.clone())
    }).collect()
}

/// A safetensors file of `{tap}/{block}` bf16 `[rows, HIDDEN]` and `rows/{block}` i64 (the reference taps' layout).
fn write_taps(path: &std::path::Path, dump: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    let mut put = |name: String, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
        let (a, b) = (data.len(), data.len() + bytes.len());
        hdr.insert(name, serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [a, b]}));
        data.extend_from_slice(bytes);
    };
    let mut blocks_done = std::collections::HashSet::new();
    for (blk, tap, rows, bytes) in dump {
        put(format!("{tap}/{blk}"), "BF16", vec![rows.len(), HIDDEN], bytes);
        if blocks_done.insert(blk.clone()) {
            let b: Vec<u8> = rows.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect();
            put(format!("rows/{blk}"), "I64", vec![rows.len()], &b);
        }
    }
    let mut h = serde_json::to_vec(&hdr).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

#[test]
#[ignore]
fn groundhog_long_gates() {
    let dir = model_dir();
    let t = Tolerances::load_default().unwrap();
    let g = GroundhogLongGates::load(&t).unwrap();
    let (_, profile) = checkpoint_profile(&dir).unwrap();
    assert!(long_context().unwrap() && profile.max_branch_tokens >= g.max_branch_tokens,
            "the limits ({} per branch, {} per request; {}) do not admit the long set (longest branch {}): run with the \
             long-context profile (SYSONE_G4_PROFILE=long)", profile.max_branch_tokens, profile.max_request_tokens,
            profile.limits_source, g.max_branch_tokens);
    let fe = Frontend::load(&dir, Limits { max_branch_tokens: profile.max_branch_tokens,
                                           max_request_tokens: profile.max_request_tokens }).unwrap();
    let mut reqs = load_set(&fe);
    assert_eq!(reqs.len(), g.records);
    // Diagnostics only: `SYSONE_G4_LONG_ONLY=id,id` runs those records alone (hidden taps and per-row report), and the
    // test then fails as "not a gate result".
    let only: Option<Vec<String>> = std::env::var("SYSONE_G4_LONG_ONLY").ok().filter(|v| !v.is_empty())
        .map(|v| v.split(',').map(str::to_string).collect());
    if let Some(o) = &only {
        reqs.retain(|r| o.contains(&r.id));
        assert!(!reqs.is_empty(), "SYSONE_G4_LONG_ONLY={o:?}: no such record");
    }
    let cand_name = std::env::var("SYSONE_G4_CANDIDATE").ok();
    let gold = load_run(&g.golden_qdq).unwrap();
    let gold16 = load_run(&g.golden_bf16).unwrap();
    let mut failed: Vec<String> = Vec::new();
    let mut info_failed: Vec<String> = Vec::new();
    println!("limits: {} tokens per branch, {} per request ({})", profile.max_branch_tokens, profile.max_request_tokens,
             profile.limits_source);

    // Same prompts as the reference (token ids by sha256): nothing truncated or re-rendered.
    let mut tok_mismatch = Vec::new();
    for r in &reqs {
        let (psha, gb) = &gold[&r.id];
        if &sha_ids(&r.plan.prefix_ids) != psha || r.plan.branches.len() != gb.len()
            || r.plan.branches.iter().zip(gb).any(|(b, (s, _, _))| &sha_ids(&b.suffix_ids) != s)
        {
            tok_mismatch.push(r.id.clone());
        }
    }
    println!("tokenization: {} of {} requests have the golden's prefix and suffix ids ({} branches, longest branch {}, \
              largest request {})", reqs.len() - tok_mismatch.len(), reqs.len(),
             reqs.iter().map(|r| r.plan.branches.len()).sum::<usize>(), reqs.iter().map(|r| r.longest).max().unwrap(),
             reqs.iter().map(|r| r.plan.total).max().unwrap());
    assert!(tok_mismatch.is_empty(), "token ids differ from the golden: {tok_mismatch:?}");

    let taps = Taps { layers: TAP_LAYERS.to_vec(), norm: true, ..Default::default() };
    let opts = EngineOptions { buckets: long_buckets_up_to(profile.max_request_tokens), warmup: false, taps,
                               ..Default::default() };
    let t0 = std::time::Instant::now();
    let mut e = Gemma4Engine::load(&dir, &fe.slot_ids, opts).unwrap();
    println!("engine loaded in {:.0} s; arena {:.2} GiB, MoE scratch {:.2} GiB", t0.elapsed().as_secs_f64(),
             e.arena_bytes() as f64 / (1u64 << 30) as f64, e.moe_scratch_bytes() as f64 / (1u64 << 30) as f64);
    let numerics = e.numerics();
    let native_fp4 = numerics == Nvfp4Numerics::Fp4;
    println!("NVFP4 numerics {}: binding gates {}", numerics.name(),
             if native_fp4 { "[groundhog_long.bf16.*] + qdq e2e/top-1/batch invariance/eval (qdq hidden reported only)" }
             else { "[groundhog_long.qdq.*] (bf16-anchored reported only)" });

    // ---- alone (+ hidden taps) ----
    let t1 = std::time::Instant::now();
    let mut alone: HashMap<String, Vec<Vec<f64>>> = HashMap::new();
    let mut alone_bucket: HashMap<String, usize> = HashMap::new();
    let taps_names = GroundhogGates::TAPS;
    let mut hq: HashMap<&str, Vec<f64>> = taps_names.iter().map(|t| (*t, Vec::new())).collect();
    let mut hb: HashMap<&str, Vec<f64>> = taps_names.iter().map(|t| (*t, Vec::new())).collect();
    // worst row per tap: (rel, id/block, position in block)
    let mut worst_q: HashMap<&str, (f64, String)> = HashMap::new();
    let mut worst_b: HashMap<&str, (f64, String)> = HashMap::new();
    // per sampled row: (record, block, row) -> errors per tap vs the W4A4 / bf16 goldens
    let mut per_row: Vec<((String, String, usize), [f64; 7], [f64; 7])> = Vec::new();
    for r in &reqs {
        let (b, first) = goldens::batch_of(&[&r.plan]).unwrap();
        let ts = std::time::Instant::now();
        let l = e.run(&b).unwrap();
        assert_eq!(e.last.steps, 1, "{}: split", r.id);
        alone_bucket.insert(r.id.clone(), e.last.bucket_tokens);
        println!("  {:12} alone: {} tokens (longest branch {}) in bucket {}: {:.1} s", r.id, b.num_tokens(), r.longest,
                 e.last.bucket_tokens, ts.elapsed().as_secs_f64());
        alone.insert(r.id.clone(), rows_of(&l, first[0], &r.plan));
        if !r.taps {
            continue;
        }
        let st = SafeTensors::read(&ref_dir().join(format!("golden/dev/groundhog/taps/{}/{}.safetensors", g.golden_qdq, r.id)))
            .unwrap();
        let st16 = SafeTensors::read(&ref_dir().join(format!("golden/dev/groundhog/taps/{}/{}.safetensors", g.golden_bf16,
                                                             r.id))).unwrap();
        let mut segs = vec![("prefix".to_string(), 0usize, r.plan.prefix_ids.clone())];
        let mut off = r.plan.prefix_ids.len();
        for (i, br) in r.plan.branches.iter().enumerate() {
            segs.push((format!("suffix{i}"), off, br.suffix_ids.clone()));
            off += br.suffix_ids.len();
        }
        assert_eq!(off, b.num_tokens());
        for s in [&st, &st16] {
            for (name, _, ids) in &segs {
                let gi: Vec<u32> = s.i64(&format!("ids/{name}")).unwrap().iter().map(|&x| x as u32).collect();
                assert_eq!(&gi, ids, "{}: tap ids/{name}", r.id);
                assert_eq!(s.i64(&format!("rows/{name}")).unwrap(), st.i64(&format!("rows/{name}")).unwrap());
            }
        }
        let row0 = per_row.len();
        let mut dump: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        for (ti, tap) in taps_names.iter().copied().enumerate() {
            let ours = e.read_tap(tap, b.num_tokens()).unwrap();
            let mut pr = row0;
            for (name, start, ids) in &segs {
                let rows = st.i64(&format!("rows/{name}")).unwrap();
                let gv = st.bf16(&format!("{tap}/{name}")).unwrap();
                let gv16 = st16.bf16(&format!("{tap}/{name}")).unwrap();
                assert_eq!((gv.len(), gv16.len()), (rows.len() * HIDDEN, rows.len() * HIDDEN), "{} {tap}/{name}", r.id);
                for (k, &row) in rows.iter().enumerate() {
                    let row = row as usize;
                    assert!(row < ids.len(), "{} {name}: sampled row {row} outside the block", r.id);
                    let o = &ours[(start + row) * HIDDEN..(start + row + 1) * HIDDEN];
                    let eq = rel(o, &gv[k * HIDDEN..(k + 1) * HIDDEN]);
                    let eb = rel(o, &gv16[k * HIDDEN..(k + 1) * HIDDEN]);
                    hq.get_mut(tap).unwrap().push(eq);
                    hb.get_mut(tap).unwrap().push(eb);
                    if ti == 0 {
                        per_row.push(((r.id.clone(), name.clone(), row), [0.0; 7], [0.0; 7]));
                    }
                    per_row[pr].1[ti] = eq;
                    per_row[pr].2[ti] = eb;
                    pr += 1;
                    for (w, v) in [(&mut worst_q, eq), (&mut worst_b, eb)] {
                        let cur = w.entry(tap).or_insert((-1.0, String::new()));
                        if v > cur.0 {
                            *cur = (v, format!("{} {name} row {row}", r.id));
                        }
                    }
                }
                if cand_name.is_some() {
                    // our sampled rows, bf16 (the tap values are bf16), the reference tap files' layout
                    let bytes: Vec<u8> = rows.iter().flat_map(|&row| {
                        let o = &ours[(start + row as usize) * HIDDEN..(start + row as usize + 1) * HIDDEN];
                        o.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<u8>>()
                    }).collect();
                    dump.push((name.clone(), tap, rows.iter().map(|&x| x as usize).collect(), bytes));
                }
            }
        }
        if let Some(name) = &cand_name {
            let dir = ref_dir().join(format!("golden/dev/groundhog/candidates/{name}/taps"));
            std::fs::create_dir_all(&dir).unwrap();
            write_taps(&dir.join(format!("{}.safetensors", r.id)), &dump);
        }
    }
    {
        // the rows with the largest W4A4-anchored error at layers 4 and 5, every tap's error there
        let mut idx: Vec<usize> = (0..per_row.len()).collect();
        idx.sort_by(|&a, &b| (per_row[b].1[2].max(per_row[b].1[1])).total_cmp(&per_row[a].1[2].max(per_row[a].1[1])));
        println!("rows with the largest layer4/layer5 error vs {} (taps {:?}; vs {} in brackets):", g.golden_qdq,
                 taps_names, g.golden_bf16);
        for &i in idx.iter().take(8) {
            let ((id, blk, row), q, bb) = &per_row[i];
            println!("  {id} {blk} row {row}: {} [{}]", q.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" "),
                     bb.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" "));
        }
    }
    let n_br: usize = alone.values().map(Vec::len).sum();
    println!("ran {} requests ({n_br} branches) alone in {:.1} s", reqs.len(), t1.elapsed().as_secs_f64());

    if only.is_some() {
        for tap in taps_names {
            if let (Some(sq), Some(sb)) = (Stats::of(&hq[tap]), Stats::of(&hb[tap])) {
                println!("subset hidden {tap:7}: vs {} mean {:.4e} p99 {:.4e} max {:.4e}; vs {} mean {:.4e} max {:.4e}",
                         g.golden_qdq, mean(&hq[tap]), sq.p99, sq.max, g.golden_bf16, mean(&hb[tap]), sb.max);
            }
        }
        panic!("SYSONE_G4_LONG_ONLY: a diagnostic subset, not a gate result");
    }

    // ---- e2e ----
    let ids_all: Vec<&str> = reqs.iter().map(|r| r.id.as_str()).collect();
    for run in g.w4a4_paths.iter() {
        let rr = if *run == g.golden_qdq { gold.clone() } else { load_run(run).unwrap() };
        let c = compare(&alone, &rr, &ids_all);
        let (dp, dl) = (Stats::of(&c.dp).unwrap(), Stats::of(&c.dl).unwrap());
        let maxm = c.flips.iter().map(|f| f.2).fold(0.0, f64::max);
        println!("sysone vs {run} [{} requests]: dp {dp} mean={:.3e}; dlogit {dl}; top-1 flips {}/{} (max ref margin {maxm:.4})",
                 c.requests, mean(&c.dp), c.flips.len(), c.multi);
        if *run != g.golden_qdq {
            continue;
        }
        println!("    gate: dp_p99 {} dp_max {} dlogit_p99 {} dlogit_max {} top1_margin {}", g.qdq_e2e.dp_p99,
                 g.qdq_e2e.dp_max, g.qdq_e2e.dlogit_p99, g.qdq_e2e.dlogit_max, g.qdq_top1_margin);
        for (id, b, m, om) in &c.flips {
            println!("    flip {id} branch {b}: golden margin {m:.4}, ours {om:.4}");
        }
        let margins: Vec<f64> = c.flips.iter().map(|f| f.2).collect();
        for f in g.qdq_e2e_failures(&dp, &dl, &margins) {
            failed.push(format!("qdq.e2e: {f}"));
        }
        // by length (as report.json by_length)
        for (what, lo, hi) in [("<=16384", 0, 16384), ("16385-32768", 16385, 32768), ("32769-65536", 32769, 65536),
                               ("65537-131072", 65537, 131072)] {
            let sub: Vec<&str> = reqs.iter().filter(|r| (lo..=hi).contains(&r.longest)).map(|r| r.id.as_str()).collect();
            let c = compare(&alone, &rr, &sub);
            let c16 = compare(&alone, &gold16, &sub);
            println!("    longest {what:12}: {} requests; dp p99 vs {} {:.4}, vs {} {:.4}", sub.len(), g.golden_qdq,
                     Stats::of(&c.dp).unwrap().p99, g.golden_bf16, Stats::of(&c16.dp).unwrap().p99);
        }
    }
    {
        let c = compare(&alone, &gold16, &ids_all);
        let (dp, dl) = (Stats::of(&c.dp).unwrap(), Stats::of(&c.dl).unwrap());
        let disagree = if c.multi == 0 { 0.0 } else { c.flips.len() as f64 / c.multi as f64 };
        let margins: Vec<f64> = c.flips.iter().map(|f| f.2).collect();
        println!("sysone vs {} [{} requests]: dp {dp} mean={:.4e}; dlogit {dl}; top-1 flips {}/{} = {disagree:.4} (max bf16 \
                  margin {:.4})", g.golden_bf16, c.requests, mean(&c.dp), c.flips.len(), c.multi,
                 margins.iter().copied().fold(0.0, f64::max));
        let b = &g.bf16_e2e;
        println!("    bf16 gate: dp_mean {} dp_p99 {} dp_max {} dlogit_p99 {} dlogit_max {} top1_disagree {} top1_margin {}",
                 b.dp_mean, b.prob.dp_p99, b.prob.dp_max, b.prob.dlogit_p99, b.prob.dlogit_max, b.top1_disagree,
                 b.top1_margin);
        for f in b.failures(&dp, mean(&c.dp), &dl, disagree, &margins) {
            (if native_fp4 { &mut failed } else { &mut info_failed }).push(format!("bf16.e2e: {f}"));
        }
        for run in ["bf_long_batched_r2", "bf_long_sequential", "bf_long_perq", "bf_long_perq_bN"] {
            if let Some(rr) = load_run(run) {
                let c = compare(&alone, &rr, &ids_all);
                println!("sysone vs {run} [{} requests]: dp p99 {:.4} max {:.4}; top-1 flips {}/{}", c.requests,
                         Stats::of(&c.dp).unwrap().p99, Stats::of(&c.dp).unwrap().max, c.flips.len(), c.multi);
            }
        }
    }

    // ---- eval (labeled questions) ----
    // report.json is Python's json (bare NaN where a pair is empty): read as null.
    let text = std::fs::read_to_string(long().join("report.json")).unwrap()
        .replace(": NaN", ": null").replace(": -Infinity", ": null").replace(": Infinity", ": null");
    let report: Value = serde_json::from_str(&text).unwrap();
    let gref = &report["report"]["eval"]["runs"][&g.golden_qdq];
    let (mut correct, mut questions, mut pg_sum) = (0usize, 0usize, 0f64);
    let mut answers_json: HashMap<String, Value> = HashMap::new();
    for r in &reqs {
        for (key, ok, pg, best) in labeled(&fe, r, &alone[&r.id]) {
            let gok = gref["per_question"][&key].as_bool().unwrap();
            println!("    {key:22} {} p(gold) {pg:.4} (ours {best:?}; {} {})", if ok { "correct" } else { "wrong  " },
                     g.golden_qdq, if gok { "correct" } else { "wrong" });
            correct += ok as usize;
            questions += 1;
            pg_sum += pg;
        }
        let rows: Vec<Vec<f32>> = alone[&r.id].iter().map(|l| l.iter().map(|&x| x as f32).collect()).collect();
        let out = fe.assemble(&r.req, &r.plan, |i| rows[i].as_slice(), None).unwrap();
        answers_json.insert(r.id.clone(), Value::Object(out.answers.iter().map(|(q, a)| {
            let v = match a {
                Answer::Choice { probabilities, .. } | Answer::Score { probabilities, .. } =>
                    probabilities.iter().map(|x| x.1).collect::<Vec<_>>(),
                Answer::Noul { noul } => vec![*noul, 1.0 - noul],
            };
            (q.clone(), serde_json::json!(v))
        }).collect()));
    }
    let gcorrect = gref["correct"].as_u64().unwrap() as usize;
    assert_eq!(questions, gref["questions"].as_u64().unwrap() as usize);
    println!("eval: {correct}/{questions} correct, mean p(gold) {:.4}; {} {gcorrect}/{questions}; acc_drop {:.4} (gate {})",
             pg_sum / questions as f64, g.golden_qdq, (gcorrect as f64 - correct as f64) / questions as f64, g.qdq_acc_drop);
    for f in g.eval_failures(correct, gcorrect, questions) {
        failed.push(format!("qdq.eval: {f}"));
    }

    // ---- hidden ----
    for tap in taps_names {
        let v = &hq[tap];
        let s = Stats::of(v).unwrap();
        let (lm, lp, lx) = g.qdq_hidden[taps_names.iter().position(|x| *x == tap).unwrap()];
        println!("hidden {tap:7}: rows {} mean {:.4e} (gate {lm}) p99 {:.4e} (gate {lp}) max {:.4e} (gate {}) p50 {:.3e}; \
                  worst {}", s.n, mean(v), s.p99, s.max, lx.map_or("-".into(), |x| x.to_string()), s.p50, worst_q[tap].1);
        assert_eq!(s.n, g.qdq_hidden_rows, "{tap}: rows");
        for f in g.qdq_hidden_failures(tap, v).unwrap() {
            (if native_fp4 { &mut info_failed } else { &mut failed }).push(format!("qdq.hidden: {f}"));
        }
    }
    for tap in taps_names {
        let v = &hb[tap];
        let s = Stats::of(v).unwrap();
        let (lm, l50, l99, lx) = g.bf16_hidden[taps_names.iter().position(|x| *x == tap).unwrap()];
        println!("bf16 hidden {tap:7}: rows {} mean {:.4e} (gate {lm}) p50 {:.4e} (gate {l50}) p99 {:.4e} (gate {l99}) max \
                  {:.4e} (gate {}); worst {}", s.n, mean(v), s.p50, s.p99, s.max,
                 lx.map_or("-".into(), |x| x.to_string()), worst_b[tap].1);
        assert_eq!(s.n, g.bf16_hidden_rows, "bf16 {tap}: rows");
        for f in g.bf16_hidden_failures(tap, v).unwrap() {
            (if native_fp4 { &mut failed } else { &mut info_failed }).push(format!("bf16.hidden: {f}"));
        }
    }

    // ---- batch invariance ----
    // Packed: first fit, largest first, into the largest bucket (every record shares a step with another here).
    let cap = e.bucket_plan().largest().tokens;
    let mut order: Vec<usize> = (0..reqs.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(reqs[i].plan.total));
    let mut bins: Vec<(usize, Vec<usize>)> = Vec::new();
    for i in order {
        let n = reqs[i].plan.total;
        match bins.iter_mut().find(|(t, _)| t + n <= cap) {
            Some(bin) => {
                bin.0 += n;
                bin.1.push(i);
            }
            None => bins.push((n, vec![i])),
        }
    }
    let mut packed: HashMap<String, Vec<Vec<f64>>> = HashMap::new();
    for (tokens, members) in &bins {
        let group: Vec<&Plan> = members.iter().map(|&i| &reqs[i].plan).collect();
        let (b, first) = goldens::batch_of(&group).unwrap();
        let ts = std::time::Instant::now();
        let l = e.run(&b).unwrap();
        assert_eq!(e.last.steps, 1, "packed group split");
        println!("  packed {:?}: {tokens} tokens in bucket {}: {:.1} s",
                 members.iter().map(|&i| reqs[i].id.as_str()).collect::<Vec<_>>(), e.last.bucket_tokens,
                 ts.elapsed().as_secs_f64());
        for (k, &i) in members.iter().enumerate() {
            packed.insert(reqs[i].id.clone(), rows_of(&l, first[k], &reqs[i].plan));
        }
    }
    // A larger bucket: at least twice the tokens, else the largest bucket when it is larger than the alone one.
    let mut bigger: HashMap<String, Vec<Vec<f64>>> = HashMap::new();
    for r in &reqs {
        let (b, first) = goldens::batch_of(&[&r.plan]).unwrap();
        let bucket = e.pick_bucket(&b, 2 * b.num_tokens())
            .or_else(|| Some(e.bucket_plan().largest()).filter(|x| x.tokens > alone_bucket[&r.id]));
        let Some(bucket) = bucket else {
            println!("  {}: no bucket larger than {}", r.id, alone_bucket[&r.id]);
            continue;
        };
        let ts = std::time::Instant::now();
        let l = e.step(&b, bucket).unwrap();
        println!("  {:12} in bucket {} (alone {}): {:.1} s", r.id, bucket.tokens, alone_bucket[&r.id], ts.elapsed().as_secs_f64());
        bigger.insert(r.id.clone(), rows_of(&l, first[0], &r.plan));
    }
    let (mut wdp, mut wdl) = (0f64, 0f64);
    let mut not_identical = Vec::new();
    for (what, other) in [("packed", &packed), ("larger bucket", &bigger)] {
        let (mut same, mut total, mut dp, mut dl) = (0, 0, vec![], vec![]);
        for r in &reqs {
            let Some(br) = other.get(&r.id) else { continue };
            for (i, (x, y)) in alone[&r.id].iter().zip(br).enumerate() {
                total += 1;
                if x == y {
                    same += 1;
                } else {
                    not_identical.push(format!("{what}: {} branch {i}", r.id));
                }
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
    println!("batch invariance: max |dp| {wdp:.3e} (gate {}), max |dlogit| {wdl:.3e} (gate {}); bit-identical required",
             g.qdq_batch_dp_max, g.qdq_batch_dlogit_max);
    if !(wdp <= g.qdq_batch_dp_max) {
        failed.push(format!("qdq.batch_invariance dp_max {wdp} > {}", g.qdq_batch_dp_max));
    }
    if !(wdl <= g.qdq_batch_dlogit_max) {
        failed.push(format!("qdq.batch_invariance dlogit_max {wdl} > {}", g.qdq_batch_dlogit_max));
    }
    if !not_identical.is_empty() {
        failed.push(format!("batch invariance: not bit-identical: {not_identical:?}"));
    }

    // ---- candidate run file (outside the repo) ----
    let name = std::env::var("SYSONE_G4_CANDIDATE").unwrap_or_else(|_| format!("sysone_long_{}", numerics.name()));
    let out = ref_dir().join(format!("golden/dev/groundhog/candidates/{name}"));
    std::fs::create_dir_all(&out).unwrap();
    let results: Vec<Value> = reqs.iter().map(|r| {
        let br: Vec<Value> = r.plan.branches.iter().zip(&alone[&r.id]).map(|(b, l)| serde_json::json!({
            "qid": r.req.questions[b.question].0, "chunk": b.chunk, "n_slots": l.len(), "suffix_tokens": b.suffix_ids.len(),
            "suffix_sha256": sha_ids(&b.suffix_ids), "logits": l, "probs": goldens::softmax(l)})).collect();
        serde_json::json!({"id": r.id, "status": 200, "prefix_tokens": r.plan.prefix_ids.len(),
                           "prefix_sha256": sha_ids(&r.plan.prefix_ids), "branches": br, "answers": answers_json[&r.id]})
    }).collect();
    let run = serde_json::json!({"name": name, "set": "long", "path": "alone (one request per step)",
                                 "limits": {"max_branch_tokens": profile.max_branch_tokens,
                                            "max_request_tokens": profile.max_request_tokens},
                                 "engine": e.info().iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<HashMap<_, _>>(),
                                 "missing": [], "results": results});
    std::fs::write(out.join("long.json"), serde_json::to_vec(&run).unwrap()).unwrap();
    println!("candidate run: {}", out.join("long.json").display());

    if info_failed.is_empty() {
        println!("non-binding gates in this mode: all pass");
    } else {
        println!("non-binding gates in this mode (reported, not asserted):\n  {}", info_failed.join("\n  "));
    }
    assert!(failed.is_empty(), "groundhog long-context gate failures ({}):\n  {}", numerics.name(), failed.join("\n  "));
    println!("all binding groundhog long-context gates pass ({})", numerics.name());
}

/// Diagnostic (not a gate): one long record alone with sublayer taps, and the residual stream after attention
/// (`mid{i}`) and after the layer (`layer{i}`) at chosen prefix rows, as JSON, to compare with the reference's own
/// (e.g. where a hidden-state outlier row first departs, and how close its MoE routing is to a tie).
/// `SYSONE_G4_LONG_ONLY=<record> SYSONE_G4_DUMP_ROWS=90424,1002 SYSONE_G4_DUMP_LAYERS=1,2,3,4,5`, output
/// `$SYSONE_G4_DUMP_OUT` (JSON: `{"<row>/mid<i>": [...], "<row>/layer<i>": [...]}`).
#[test]
#[ignore]
fn groundhog_long_row_dump() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let id = env("SYSONE_G4_LONG_ONLY");
    let rows: Vec<usize> = env("SYSONE_G4_DUMP_ROWS").split(',').map(|x| x.parse().unwrap()).collect();
    let layers: Vec<usize> = env("SYSONE_G4_DUMP_LAYERS").split(',').map(|x| x.parse().unwrap()).collect();
    let dir = model_dir();
    let (_, profile) = checkpoint_profile(&dir).unwrap();
    let fe = Frontend::load(&dir, Limits { max_branch_tokens: profile.max_branch_tokens,
                                           max_request_tokens: profile.max_request_tokens }).unwrap();
    let r = load_set(&fe).into_iter().find(|r| r.id == id).unwrap();
    let taps = Taps { layers: layers.clone(), sublayers: true, ..Default::default() };
    let (b, _) = goldens::batch_of(&[&r.plan]).unwrap();
    // buckets only up to this request (the sublayer taps are 4 per layer at the largest bucket)
    let opts = EngineOptions { buckets: long_buckets_up_to(b.num_tokens()), warmup: false, taps, ..Default::default() };
    let mut e = Gemma4Engine::load(&dir, &fe.slot_ids, opts).unwrap();
    e.run(&b).unwrap();
    let mut out = serde_json::Map::new();
    let n = rows.iter().max().unwrap() + 1;
    for &i in &layers {
        for name in [format!("mid{i}"), format!("layer{i}")] {
            let v = e.read_tap(&name, n).unwrap();
            for &row in &rows {
                out.insert(format!("{row}/{name}"), serde_json::json!(v[row * HIDDEN..(row + 1) * HIDDEN].to_vec()));
            }
        }
    }
    out.insert("numerics".into(), serde_json::json!(e.numerics().name()));
    std::fs::write(env("SYSONE_G4_DUMP_OUT"), serde_json::to_vec(&out).unwrap()).unwrap();
}
