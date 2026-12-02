//! Device weights of a Gemma 4 checkpoint (G0, docs/GROUNDHOG.md §1).
//!
//! - bf16: the tied embedding (`[vocab, hidden]`; the slot head is its slot rows), norms, attention projections
//!   (`[k; v]` fused on sliding layers; full layers with `attention_k_eq_v` have k only), the router.
//! - NVFP4 (compressed-tensors, unchanged layout): the dense MLP (`[gate; up]` fused) and, per layer, every expert's
//!   `[gate; up]` and `down`. A fused gate/up needs one activation scale: the loader refuses gate and up whose
//!   `input_global_scale` differ (`Builder::linear`), and checks it for every expert. Each layer's experts live in
//!   two buffers (all gate/up rows, all down rows) so a grouped kernel can address them by expert later.
//! - `layer_scalar` is read to the host (it is one bf16 value).

use crate::engine::gemma4::config::Gemma4Config;
use crate::engine::graph::tensor::{DevTensor, GraphDType};
use crate::engine::graph::{LayerWeight, WeightRef, WeightStore};
use crate::engine::loader::{Checkpoint, StreamOptions};
use crate::engine::weights::{Builder, Linear, LinearPart, LoadReport, Mlp, SlotHead};
use anyhow::{Context as _, Result, bail, ensure};
use cuda_core::Stream;
use std::sync::Arc;

const LM: &str = "model.language_model";

/// The routed experts of one layer.
pub struct MoeWeights {
    /// Per expert: `gate_up` `[2·I, H]` (gate rows then up rows) and `down` `[H, I]`, NVFP4.
    pub experts: Vec<Mlp>,
    /// Per expert: the shared `input_global_scale` of gate and up, and that of down.
    pub gate_up_igs: Vec<f32>,
    pub down_igs: Vec<f32>,
}

pub struct G4Layer {
    pub input_norm: DevTensor,
    pub post_attn_norm: DevTensor,
    pub pre_ff_norm: DevTensor,
    pub post_ff_norm: DevTensor,
    pub post_ff_norm_1: DevTensor,
    pub post_ff_norm_2: DevTensor,
    pub pre_ff_norm_2: DevTensor,
    pub layer_scalar: f32,
    pub q_proj: Linear,
    /// Sliding: `[k; v]`; full with `k_eq_v`: `k` only.
    pub kv_proj: Linear,
    pub o_proj: Linear,
    pub q_norm: DevTensor,
    pub k_norm: DevTensor,
    pub router_proj: Linear,
    pub router_scale: DevTensor,
    pub per_expert_scale: DevTensor,
    pub mlp: Mlp,
    pub moe: MoeWeights,
}

pub struct Gemma4Weights {
    pub embed: DevTensor,
    pub final_norm: DevTensor,
    pub layers: Vec<G4Layer>,
    pub slot_head: SlotHead,
}

impl Gemma4Weights {
    pub fn bytes(&self) -> usize {
        let mut b = self.embed.bytes() + self.final_norm.bytes() + self.slot_head.w.bytes();
        for l in &self.layers {
            b += [&l.input_norm, &l.post_attn_norm, &l.pre_ff_norm, &l.post_ff_norm, &l.post_ff_norm_1,
                  &l.post_ff_norm_2, &l.pre_ff_norm_2, &l.q_norm, &l.k_norm, &l.router_scale, &l.per_expert_scale]
                .iter()
                .map(|t| t.bytes())
                .sum::<usize>();
            b += l.q_proj.bytes() + l.kv_proj.bytes() + l.o_proj.bytes() + l.router_proj.bytes();
            b += l.mlp.gate_up.bytes() + l.mlp.down.bytes();
            b += l.moe.experts.iter().map(|e| e.gate_up.bytes() + e.down.bytes()).sum::<usize>();
        }
        b
    }

    pub fn nvfp4_projections(&self) -> usize {
        self.layers.iter().map(|l| 3 + 3 * l.moe.experts.len()).sum()
    }

    /// Load the text decoder of `ckpt`; `slot_ids` are the readout rows of the tied embedding.
    pub fn load(cfg: &Gemma4Config, ckpt: &Checkpoint, stream: &Arc<Stream>, slot_ids: &[u32], sopts: &StreamOptions)
        -> Result<(Self, LoadReport)> {
        let t = &cfg.text_config;
        let h = t.hidden_size;
        let bf = GraphDType::BF16;
        let mut b = Builder::new(ckpt, stream);
        let embed_name = format!("{LM}.embed_tokens.weight");
        let embed = b.tensor(&embed_name, bf, &[t.vocab_size, h])?;
        let final_norm = b.tensor(&format!("{LM}.norm.weight"), bf, &[h])?;
        ensure!(!ckpt.contains("lm_head.weight"), "an untied lm_head in a tied-embedding checkpoint");
        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for i in 0..t.num_hidden_layers {
            let p = format!("{LM}.layers.{i}");
            let g = cfg.layer_geom(i);
            let sa = format!("{p}.self_attn");
            let norm = |b: &mut Builder, n: &str| b.tensor(&format!("{p}.{n}.weight"), bf, &[h]);
            let kv_proj = if g.k_eq_v {
                ensure!(!ckpt.contains(&format!("{sa}.v_proj.weight")), "{sa}: v_proj in an attention_k_eq_v layer");
                b.linear(&[format!("{sa}.k_proj")], &[g.kv_cols()], h)?
            } else {
                b.linear(&[format!("{sa}.k_proj"), format!("{sa}.v_proj")], &[g.kv_cols(), g.kv_cols()], h)?
            };
            let ls = ckpt.read_small(&format!("{p}.layer_scalar"))?;
            ensure!(ls.len() == 2, "{p}.layer_scalar: {} bytes, expected one bf16", ls.len());
            let layer_scalar = half::bf16::from_bits(u16::from_le_bytes([ls[0], ls[1]])).to_f32();
            let mlp = Mlp {
                gate_up: b.linear(&[format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")],
                                  &[t.intermediate_size, t.intermediate_size], h)?,
                down: b.linear(&[format!("{p}.mlp.down_proj")], &[h], t.intermediate_size)?,
            };
            ensure!(mlp.gate_up.is_nvfp4() && mlp.down.is_nvfp4(), "{p}.mlp is not NVFP4 (G0 serves the NVFP4 checkpoint)");
            let layer = G4Layer {
                input_norm: norm(&mut b, "input_layernorm")?,
                post_attn_norm: norm(&mut b, "post_attention_layernorm")?,
                pre_ff_norm: norm(&mut b, "pre_feedforward_layernorm")?,
                post_ff_norm: norm(&mut b, "post_feedforward_layernorm")?,
                post_ff_norm_1: norm(&mut b, "post_feedforward_layernorm_1")?,
                post_ff_norm_2: norm(&mut b, "post_feedforward_layernorm_2")?,
                pre_ff_norm_2: norm(&mut b, "pre_feedforward_layernorm_2")?,
                layer_scalar,
                q_proj: b.linear(&[format!("{sa}.q_proj")], &[g.q_cols()], h)?,
                kv_proj,
                o_proj: b.linear(&[format!("{sa}.o_proj")], &[h], g.q_cols())?,
                q_norm: b.tensor(&format!("{sa}.q_norm.weight"), bf, &[g.head_dim])?,
                k_norm: b.tensor(&format!("{sa}.k_norm.weight"), bf, &[g.head_dim])?,
                router_proj: b.linear(&[format!("{p}.router.proj")], &[t.num_experts], h)?,
                router_scale: b.tensor(&format!("{p}.router.scale"), bf, &[h])?,
                per_expert_scale: b.tensor(&format!("{p}.router.per_expert_scale"), bf, &[t.num_experts])?,
                mlp,
                moe: load_experts(&mut b, &p, t.num_experts, h, t.moe_intermediate_size)?,
            };
            for (name, lin) in [("q", &layer.q_proj), ("kv", &layer.kv_proj), ("o", &layer.o_proj),
                                ("router", &layer.router_proj)] {
                ensure!(!lin.is_nvfp4(), "{p}: {name} projection is NVFP4; only the MLP and experts may be");
            }
            layers.push(layer);
        }
        ensure!(!slot_ids.is_empty(), "empty slot token id list");
        let w = DevTensor::alloc(stream.context(), bf, &[slot_ids.len(), h])?;
        b.up.rows(&embed_name, slot_ids, &w).context("gathering the slot rows of the tied embedding")?;
        let slot_head = SlotHead { token_ids: slot_ids.to_vec(), w };
        let stats = b.up.run(stream, sopts)?;
        let w = Self { embed, final_norm, layers, slot_head };
        let report = LoadReport { stream: stats, device_bytes: w.bytes(), nvfp4_projections: w.nvfp4_projections() };
        Ok((w, report))
    }
}

/// One layer's experts into two buffers: `[E·2I, H/2]` + scales for gate/up, `[E·H, I/2]` + scales for down.
fn load_experts(b: &mut Builder, p: &str, e: usize, h: usize, inter: usize) -> Result<MoeWeights> {
    ensure!(h % 16 == 0 && inter % 16 == 0, "hidden {h} / moe_intermediate {inter} not multiples of 16");
    let ctx = b.stream.context();
    let gu_packed = DevTensor::alloc(ctx, GraphDType::U8, &[e * 2 * inter, h / 2])?;
    let gu_scales = DevTensor::alloc(ctx, GraphDType::F8E4M3, &[e * 2 * inter, h / 16])?;
    let dn_packed = DevTensor::alloc(ctx, GraphDType::U8, &[e * h, inter / 2])?;
    let dn_scales = DevTensor::alloc(ctx, GraphDType::F8E4M3, &[e * h, inter / 16])?;
    let mut experts = Vec::with_capacity(e);
    let (mut gate_up_igs, mut down_igs) = (Vec::with_capacity(e), Vec::with_capacity(e));
    for x in 0..e {
        let ep = format!("{p}.experts.{x}");
        let (gu, gs) = nvfp4_into(b, &[format!("{ep}.gate_proj"), format!("{ep}.up_proj")], &[inter, inter], h,
                                  gu_packed.rows_view(x * 2 * inter, 2 * inter)?,
                                  gu_scales.rows_view(x * 2 * inter, 2 * inter)?)?;
        let (dn, ds) = nvfp4_into(b, &[format!("{ep}.down_proj")], &[h], inter, dn_packed.rows_view(x * h, h)?,
                                  dn_scales.rows_view(x * h, h)?)?;
        gate_up_igs.push(gs);
        down_igs.push(ds);
        experts.push(Mlp { gate_up: gu, down: dn });
    }
    Ok(MoeWeights { experts, gate_up_igs, down_igs })
}

/// An NVFP4 projection (parts fused by rows) uploaded into the given device views. Returns it and its activation
/// global scale (bit-equal across parts, else the checkpoint is refused).
fn nvfp4_into(b: &mut Builder, prefixes: &[String], rows: &[usize], k: usize, packed: DevTensor, scales: DevTensor)
    -> Result<(Linear, f32)> {
    let mut parts = Vec::new();
    let mut a_gs: Option<f32> = None;
    let mut row0 = 0;
    for (p, &r) in prefixes.iter().zip(rows) {
        let pk = b.ckpt.get(&format!("{p}.weight_packed"))?;
        ensure!(pk.dtype == GraphDType::U8 && pk.shape == [r, k / 2], "{p}.weight_packed: {:?} {:?}", pk.dtype, pk.shape);
        let sc = b.ckpt.get(&format!("{p}.weight_scale"))?;
        ensure!(sc.dtype == GraphDType::F8E4M3 && sc.shape == [r, k / 16], "{p}.weight_scale: {:?} {:?}", sc.dtype,
                sc.shape);
        let w_gs = b.ckpt.read_f32_scalar(&format!("{p}.weight_global_scale"))?;
        let gs = b.ckpt.read_f32_scalar(&format!("{p}.input_global_scale"))?;
        ensure!(w_gs.is_finite() && w_gs > 0.0 && gs.is_finite() && gs > 0.0, "{p}: global scales {w_gs} {gs}");
        match a_gs {
            None => a_gs = Some(gs),
            Some(a) if a.to_bits() == gs.to_bits() => {}
            Some(a) => bail!("{p}.input_global_scale {gs} differs from {a} of the projection it is fused with"),
        }
        b.up.tensor(&format!("{p}.weight_packed"), &packed.rows_view(row0, r)?)?;
        b.up.tensor(&format!("{p}.weight_scale"), &scales.rows_view(row0, r)?)?;
        parts.push(LinearPart { name: p.clone(), row0, rows: r, w_gs: Some(w_gs) });
        row0 += r;
        b.nvfp4 += 1;
    }
    let a = a_gs.context("no parts")?;
    Ok((Linear::Nvfp4 { packed, scales, parts, a_gs: a, in_features: k, gate_up_block: None, lt_scales: None }, a))
}

impl WeightStore for Gemma4Weights {
    fn tensor(&self, w: WeightRef) -> Result<&DevTensor> {
        use LayerWeight as L;
        Ok(match w {
            WeightRef::Embed => &self.embed,
            WeightRef::FinalNorm => &self.final_norm,
            WeightRef::SlotHead => &self.slot_head.w,
            WeightRef::LmHead => bail!("gemma4: the full LM head is not loaded"),
            WeightRef::Layer(i, s) => {
                let l = self.layers.get(i).with_context(|| format!("layer {i}"))?;
                match s {
                    L::InputNorm => &l.input_norm,
                    L::PostNorm => &l.post_attn_norm,
                    L::PreFfNorm => &l.pre_ff_norm,
                    L::PostFfNorm => &l.post_ff_norm,
                    L::PostFfNorm1 => &l.post_ff_norm_1,
                    L::PostFfNorm2 => &l.post_ff_norm_2,
                    L::PreFfNorm2 => &l.pre_ff_norm_2,
                    L::QNorm => &l.q_norm,
                    L::KNorm => &l.k_norm,
                    L::RouterScale => &l.router_scale,
                    L::PerExpertScale => &l.per_expert_scale,
                    _ => bail!("{w:?} is not a plain tensor of gemma4 layer {i}"),
                }
            }
        })
    }

    fn linear(&self, w: WeightRef) -> Result<&Linear> {
        use LayerWeight as L;
        let WeightRef::Layer(i, s) = w else { bail!("{w:?} is not a projection") };
        let l = self.layers.get(i).with_context(|| format!("layer {i}"))?;
        Ok(match s {
            L::AttnQ => &l.q_proj,
            L::AttnKv => &l.kv_proj,
            L::AttnO => &l.o_proj,
            L::RouterProj => &l.router_proj,
            L::MlpGateUp => &l.mlp.gate_up,
            L::MlpDown => &l.mlp.down,
            _ => bail!("{w:?} is not a projection of gemma4 layer {i}"),
        })
    }

    fn moe(&self, layer: usize) -> Result<&MoeWeights> {
        Ok(&self.layers.get(layer).with_context(|| format!("layer {layer}"))?.moe)
    }
}
