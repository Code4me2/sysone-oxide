//! The Gemma 4 packed-tree forward as a [`StepGraph`] (G0). Per layer (T rows, `G4Op`s in brackets):
//!
//! ```text
//! hn  = [RmsNorm](x, input_norm)
//! q   = hn · Wqᵀ                        [T, Hq·D]   (bf16 GEMM, cuBLAS)
//! kv  = hn · [Wk; Wv]ᵀ  (full: Wk only)  [T, Hk·D·(2|1)]
//! qn  = [HeadNormRope](q, q_norm, rope); kn = [HeadNormRope](k, k_norm, rope); vn = [HeadNormRope](v | k, -, -)
//! a   = [Attn](qn, kn, vn)               sliding window / block-bidirectional (or causal) full attention
//! x   = [AddNorm](x, a · Woᵀ, post_attention_layernorm)                  h, in place
//! gu  = gemm_nvfp4([RmsNormNvfp4](x, pre_ff_norm), [Wg; Wu]); m1 = gemm_nvfp4([GeluMulNvfp4](gu), Wd)
//! rl  = [RouterNorm](x) · Wrᵀ           [T, E] bf16;  (idx, w) = [RouterTopK](rl)
//! m2  = [Moe]([RmsNorm](x, pre_ff_norm_2), idx, w)
//! x   = [FfnOut](x, m1, m2)              post norms, residual add, layer_scalar, in place
//! ```
//! then `logits = [Softcap]([RmsNorm]([GatherAnswers](x), final_norm) · W_slotᵀ)` (f32).

use crate::engine::forward::Taps;
use crate::engine::gemma4::config::Gemma4Config;
use crate::engine::gemma4::ops::G4Op;
use crate::engine::gemma4::weights::Gemma4Weights;
use crate::engine::graph::tensor::GraphDType;
use crate::engine::graph::{Dim, GraphOp, LayerWeight as L, StepGraph, TensorRef, ValueId, WeightRef};
use anyhow::{Result, ensure};

pub struct G4Forward {
    pub graph: StepGraph,
    pub logits: ValueId,
    pub n_slots: usize,
    /// Debug taps, `[T, hidden]` bf16: the residual stream after layer `i` (`layer{i}`), and with `taps.sublayers`
    /// after its attention (`mid{i}`), its dense MLP output (`mlp{i}`) and its MoE output (`moe{i}`); with `taps.norm`
    /// the final norm over every row (`norm`).
    pub taps: Vec<(String, ValueId)>,
}

/// Whether the forward uses the fused norm kernels (`SYSONE_G4_FUSED_NORMS`, default on; `0` runs G1's separate
/// kernels, bit-identical): [`G4Op::PostAttn`] for the four norms after the attention, [`G4Op::FfnOutNorm`] for the
/// layer end with the next layer's input norm.
pub fn fused_norms() -> Result<bool> {
    match std::env::var("SYSONE_G4_FUSED_NORMS").as_deref() {
        Err(_) | Ok("") | Ok("1") => Ok(true),
        Ok("0") => Ok(false),
        Ok(other) => anyhow::bail!("SYSONE_G4_FUSED_NORMS={other:?}: expected 1 or 0"),
    }
}

pub fn build(cfg: &Gemma4Config, w: &Gemma4Weights, n_slots: usize, taps: &Taps) -> Result<G4Forward> {
    build_with(cfg, w, n_slots, taps, fused_norms()?)
}

pub fn build_with(cfg: &Gemma4Config, w: &Gemma4Weights, n_slots: usize, taps: &Taps, fused: bool)
    -> Result<G4Forward> {
    let t = &cfg.text_config;
    let h = t.hidden_size;
    let mut g = StepGraph::new();
    let tok = Dim::Tokens;
    let fx = Dim::Fixed;
    let bf = GraphDType::BF16;
    let mut x = g.value(bf, vec![tok, fx(h)]);
    g.push(GraphOp::G4(G4Op::EmbedScale { scale: cfg.embed_scale(), out: x }));
    let mut out_taps = Vec::new();
    // The next layer's input norm when the previous layer's end computed it (fused).
    let mut next_hn: Option<ValueId> = None;
    let nl = t.num_hidden_layers;
    for i in 0..nl {
        let geo = cfg.layer_geom(i);
        let lw = |s| WeightRef::Layer(i, s);
        let (qc, kc) = (geo.q_cols(), geo.kv_cols());
        let hn = match next_hn.take() {
            Some(hn) => hn,
            None => {
                let hn = g.value(bf, vec![tok, fx(h)]);
                g.push(GraphOp::G4(G4Op::RmsNorm { x: x.into(), w: lw(L::InputNorm), out: hn }));
                hn
            }
        };
        let q = g.value(bf, vec![tok, fx(qc)]);
        g.push(GraphOp::Gemm { x: hn.into(), w: lw(L::AttnQ), out: q });
        let kv_cols = if geo.k_eq_v { kc } else { 2 * kc };
        ensure!(w.layers[i].kv_proj.out_features() == kv_cols, "layer {i}: kv projection has {} rows, expected {kv_cols}",
                w.layers[i].kv_proj.out_features());
        let kv = g.value(bf, vec![tok, fx(kv_cols)]);
        g.push(GraphOp::Gemm { x: hn.into(), w: lw(L::AttnKv), out: kv });
        let qn = g.value(bf, vec![tok, fx(qc)]);
        g.push(GraphOp::G4(G4Op::HeadNormRope { layer: i, x: q.into(), heads: geo.heads, head_dim: geo.head_dim,
                                               norm: Some(lw(L::QNorm)), rope: true, out: qn }));
        let kn = g.value(bf, vec![tok, fx(kc)]);
        g.push(GraphOp::G4(G4Op::HeadNormRope { layer: i, x: TensorRef::Cols { v: kv, start: 0, len: kc },
                                               heads: geo.kv_heads, head_dim: geo.head_dim, norm: Some(lw(L::KNorm)),
                                               rope: true, out: kn }));
        let vn = g.value(bf, vec![tok, fx(kc)]);
        let v_start = if geo.k_eq_v { 0 } else { kc };
        g.push(GraphOp::G4(G4Op::HeadNormRope { layer: i, x: TensorRef::Cols { v: kv, start: v_start, len: kc },
                                               heads: geo.kv_heads, head_dim: geo.head_dim, norm: None, rope: false,
                                               out: vn }));
        let a = g.value(bf, vec![tok, fx(qc)]);
        g.push(GraphOp::G4(G4Op::Attn { layer: i, q: qn, k: kn, v: vn, out: a }));
        let o = g.value(bf, vec![tok, fx(h)]);
        g.push(GraphOp::Gemm { x: a.into(), w: lw(L::AttnO), out: o });
        let hres = g.value(bf, vec![tok, fx(h)]);
        let gu_n = w.layers[i].mlp.gate_up.out_features();
        let (q1, s1) = (g.value(GraphDType::U8, vec![tok, fx(h / 2)]), g.value(GraphDType::F8E4M3, vec![tok, fx(h / 16)]));
        let rn = g.value(bf, vec![tok, fx(h)]);
        let xe = g.value(bf, vec![tok, fx(h)]);
        if fused {
            g.push(GraphOp::G4(G4Op::PostAttn { layer: i, residual: x, x: o, w: lw(L::PostNorm), norm_ff: lw(L::PreFfNorm),
                                                w_mlp: lw(L::MlpGateUp), root: cfg.router_root_scale(),
                                                norm_ff2: lw(L::PreFfNorm2), q: q1, s: s1, rn, xe, residual_out: hres }));
        } else {
            g.push(GraphOp::G4(G4Op::AddNorm { residual: x, x: o, w: lw(L::PostNorm), residual_out: hres }));
        }
        let sub = taps.sublayers && taps.layers.contains(&i);
        let mut tap = |g: &mut StepGraph, name: String, src: ValueId| {
            let c = g.value(bf, g.spec(src).shape.clone());
            g.push(GraphOp::Copy { src: src.into(), out: c });
            g.outputs.push(c);
            out_taps.push((name, c));
        };
        if sub {
            tap(&mut g, format!("mid{i}"), hres);
        }
        // Dense MLP.
        if !fused {
            g.push(GraphOp::G4(G4Op::RmsNormNvfp4 { x: hres, norm: lw(L::PreFfNorm), w: lw(L::MlpGateUp), q: q1, s: s1 }));
        }
        let gu = g.value(bf, vec![tok, fx(gu_n)]);
        g.push(GraphOp::GemmNvfp4 { q: q1.into(), s: s1.into(), w: lw(L::MlpGateUp), out: gu });
        if sub {
            tap(&mut g, format!("gu{i}"), gu);
        }
        let inter = gu_n / 2;
        let (q2, s2) = (g.value(GraphDType::U8, vec![tok, fx(inter / 2)]),
                        g.value(GraphDType::F8E4M3, vec![tok, fx(inter / 16)]));
        g.push(GraphOp::G4(G4Op::GeluMulNvfp4 { gu, w: lw(L::MlpDown), q: q2, s: s2 }));
        let m1 = g.value(bf, vec![tok, fx(h)]);
        g.push(GraphOp::GemmNvfp4 { q: q2.into(), s: s2.into(), w: lw(L::MlpDown), out: m1 });
        // Router and experts.
        if !fused {
            g.push(GraphOp::G4(G4Op::RouterNorm { layer: i, x: hres, root: cfg.router_root_scale(), out: rn }));
        }
        let rl = g.value(bf, vec![tok, fx(t.num_experts)]);
        g.push(GraphOp::Gemm { x: rn.into(), w: lw(L::RouterProj), out: rl });
        let k = t.top_k_experts;
        let (idx, rw) = (g.value(GraphDType::I32, vec![tok, fx(k)]), g.value(GraphDType::F32, vec![tok, fx(k)]));
        g.push(GraphOp::G4(G4Op::RouterTopK { layer: i, logits: rl, idx, w: rw }));
        if !fused {
            g.push(GraphOp::G4(G4Op::RmsNorm { x: hres.into(), w: lw(L::PreFfNorm2), out: xe }));
        }
        let m2 = g.value(bf, vec![tok, fx(h)]);
        g.push(GraphOp::G4(G4Op::Moe { layer: i, x: xe, idx, w: rw, out: m2 }));
        if sub {
            tap(&mut g, format!("mlp{i}"), m1);
            tap(&mut g, format!("moe{i}"), m2);
        }
        let xn = g.value(bf, vec![tok, fx(h)]);
        if fused && i + 1 < nl {
            let hn2 = g.value(bf, vec![tok, fx(h)]);
            g.push(GraphOp::G4(G4Op::FfnOutNorm { layer: i, residual: hres, mlp: m1, moe: m2,
                                                  layer_scalar: w.layers[i].layer_scalar,
                                                  w_next: WeightRef::Layer(i + 1, L::InputNorm), hn: hn2,
                                                  residual_out: xn }));
            next_hn = Some(hn2);
        } else {
            g.push(GraphOp::G4(G4Op::FfnOut { layer: i, residual: hres, mlp: m1, moe: m2,
                                              layer_scalar: w.layers[i].layer_scalar, residual_out: xn }));
        }
        x = xn;
        if taps.layers.contains(&i) {
            tap(&mut g, format!("layer{i}"), x);
        }
    }
    if taps.norm {
        // The final norm over every row (debug only; the readout norms the answer rows alone).
        let nt = g.value(bf, vec![tok, fx(h)]);
        g.push(GraphOp::G4(G4Op::RmsNorm { x: x.into(), w: WeightRef::FinalNorm, out: nt }));
        g.outputs.push(nt);
        out_taps.push(("norm".to_string(), nt));
    }
    let ans = Dim::Answers;
    let xa = g.value(bf, vec![ans, fx(h)]);
    g.push(GraphOp::G4(G4Op::GatherAnswers { src: x, out: xa }));
    let hs = g.value(bf, vec![ans, fx(h)]);
    g.push(GraphOp::G4(G4Op::RmsNorm { x: xa.into(), w: WeightRef::FinalNorm, out: hs }));
    let raw = g.value(GraphDType::F32, vec![ans, fx(n_slots)]);
    g.push(GraphOp::Gemm { x: hs.into(), w: WeightRef::SlotHead, out: raw });
    let logits = g.value(GraphDType::F32, vec![ans, fx(n_slots)]);
    g.push(GraphOp::G4(G4Op::Softcap { x: raw, cap: cfg.softcap(), out: logits }));
    g.outputs.push(logits);
    g.validate()?;
    Ok(G4Forward { graph: g, logits, n_slots, taps: out_taps })
}
