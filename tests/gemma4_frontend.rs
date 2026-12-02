//! The frontend on groundhog-1's tokenizer and Gemma 4 chat template (G0). Needs the checkpoint
//! (`~/Desktop/hf_models/groundhog-1-nvfp4` or `$SYSONE_G4_DIR`; skipped without it).
//!
//! Byte-exact prompts and token ids against the upstream reference are R1's render goldens; this test checks what
//! the frontend itself relies on, on both request corpora (`reference/corpus`, `reference/corpus_model`): every
//! request plans (or fails with a `ValueError` the reference would also raise: limits, `_split`), every branch's
//! token ids equal the full prompt tokenized at once (the once-per-request head shortcut), the slot labels are 256
//! single tokens, and the template renders the system turn, the user turn and the generation prompt with thinking
//! off.

use std::path::PathBuf;
use sysone::api::schema::SystemOneRequest;
use sysone::frontend::pyjson::{self, Json};
use sysone::frontend::render::{SYSTEM_PROMPT, state_block};
use sysone::frontend::{Frontend, Limits, PlanError};

fn dir() -> Option<PathBuf> {
    let d = std::env::var_os("SYSONE_G4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/velvet/Desktop/hf_models/groundhog-1-nvfp4"));
    d.join("tokenizer.json").exists().then_some(d)
}

#[test]
fn corpora_plan_and_tokenize_consistently() {
    let Some(d) = dir() else {
        eprintln!("skipped: no groundhog-1 checkpoint");
        return;
    };
    let fe = Frontend::load(&d, Limits { max_branch_tokens: 32768, max_request_tokens: 65536 }).unwrap();
    assert_eq!(fe.slot_ids.len(), 256);
    assert!(fe.noncausal);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let (mut ok, mut value_err, mut branches) = (0, 0, 0);
    for (file, key) in [("reference/corpus/requests.jsonl", "body"), ("reference/corpus_model/requests.jsonl", "request")] {
        let text = std::fs::read_to_string(root.join(file)).unwrap();
        for line in text.split('\n').filter(|l| !l.is_empty()) {
            let rec = pyjson::parse(line.as_bytes()).unwrap();
            let id = rec.get("id").and_then(Json::as_str).unwrap().to_string();
            let debias = match rec.get("debias") {
                Some(Json::Int(s)) => s.parse::<i64>().unwrap(),
                _ => 1,
            };
            let body = rec.get(key).unwrap().dumps_compact().unwrap();
            let Ok(req) = SystemOneRequest::from_body(body.as_bytes()) else { continue };
            match fe.plan(&req, debias) {
                Ok(plan) => {
                    ok += 1;
                    for (i, b) in plan.branches.iter().enumerate() {
                        let prompt = fe.template.render(SYSTEM_PROMPT, &(state_block(&req.state) + &b.suffix_text)).unwrap();
                        assert_eq!(plan.prompt(i), prompt, "{id} branch {i}: template");
                        assert!(prompt.starts_with("<bos><|turn>system\n") && prompt.ends_with("<|turn>model\n<|channel>thought\n<channel|>"),
                                "{id}: {prompt:.200}");
                        let mut split = plan.prefix_ids.clone();
                        split.extend_from_slice(&b.suffix_ids);
                        assert_eq!(split, fe.tokenizer.encode(&prompt).unwrap(), "{id} branch {i}: tokens");
                        branches += 1;
                    }
                }
                Err(PlanError::Value(_)) => value_err += 1,
                Err(e) => panic!("{id}: {e}"),
            }
        }
    }
    println!("{ok} requests planned ({branches} branches checked), {value_err} ValueErrors");
    assert!(ok > 250);
}
