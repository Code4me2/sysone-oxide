//! The Gemma 4 ops of the StepGraph IR ([`GraphOp::G4`](crate::engine::graph::GraphOp::G4)), run by
//! [`Kernels::g4`](crate::engine::graph::Kernels::g4). Shapes use T = tokens, Q = answers, H = hidden, E = experts,
//! K = top-k. Kernels and rounding points: `crate::kernels::gemma4`.

use crate::engine::graph::{TensorRef, ValueId, WeightRef};

#[derive(Clone, Debug, PartialEq)]
pub enum G4Op {
    /// The scaled word embedding `out [T, H] = bf16(embed[token_ids] · scale)`.
    EmbedScale { scale: f32, out: ValueId },
    /// [`AddNorm`](Self::AddNorm), then from the new residual `h` the [`RmsNormNvfp4`](Self::RmsNormNvfp4) of
    /// `norm_ff` under `w_mlp`'s input scale (`q`, `s`), the [`RouterNorm`](Self::RouterNorm) (`rn`) and the
    /// [`RmsNorm`](Self::RmsNorm) of `norm_ff2` (`xe`), in one kernel (G2; bit-identical to the four).
    PostAttn { layer: usize, residual: ValueId, x: ValueId, w: WeightRef, norm_ff: WeightRef, w_mlp: WeightRef,
               root: f32, norm_ff2: WeightRef, q: ValueId, s: ValueId, rn: ValueId, xe: ValueId,
               residual_out: ValueId },
    /// [`FfnOut`](Self::FfnOut) followed by the next layer's input [`RmsNorm`](Self::RmsNorm) of the new residual
    /// with `w_next` into `hn` (G2; bit-identical to the two).
    FfnOutNorm { layer: usize, residual: ValueId, mlp: ValueId, moe: ValueId, layer_scalar: f32, w_next: WeightRef,
                 hn: ValueId, residual_out: ValueId },
    /// `out = bf16(x · scale)`.
    ScaleRows { x: ValueId, scale: f32, out: ValueId },
    /// `out = rms_norm(x) · w` (`Gemma4RMSNorm`, `x · w`, not `1 + w`).
    RmsNorm { x: TensorRef, w: WeightRef, out: ValueId },
    /// `residual_out = bf16(residual + bf16(rms_norm(x) · w))`, in place (`residual_out` is `residual`'s storage).
    AddNorm { residual: ValueId, x: ValueId, w: WeightRef, residual_out: ValueId },
    /// `rms_norm(x) · norm` quantized to NVFP4 under `w`'s input scale: `q [T, H/2]`, `s [T, H/16]`.
    RmsNormNvfp4 { x: ValueId, norm: WeightRef, w: WeightRef, q: ValueId, s: ValueId },
    /// `bf16(bf16(gelu_tanh(g)) · u)` of `gu [T, 2I]`, quantized to NVFP4 under `w`'s input scale.
    GeluMulNvfp4 { gu: ValueId, w: WeightRef, q: ValueId, s: ValueId },
    /// Per-head norm (`norm` weight, or none for `v_norm`) and, with `rope`, RoPE of layer `layer`'s kind, of
    /// `x [T, heads · head_dim]` (a column range of a projection output); `out` contiguous.
    HeadNormRope { layer: usize, x: TensorRef, heads: usize, head_dim: usize, norm: Option<WeightRef>, rope: bool,
                   out: ValueId },
    /// Masked segment attention of layer `layer` (sliding or full, from the config): `q [T, Hq·D]`,
    /// `k`, `v [T, Hk·D]`, `out [T, Hq·D]`.
    Attn { layer: usize, q: ValueId, k: ValueId, v: ValueId, out: ValueId },
    /// The router input `bf16(bf16(bf16(rms_norm(x)) · scale) · H^-0.5)`.
    RouterNorm { layer: usize, x: ValueId, root: f32, out: ValueId },
    /// Top-k routing from the bf16 router logits `[T, E]`: `idx [T, K]` i32, `w [T, K]` f32.
    RouterTopK { layer: usize, logits: ValueId, idx: ValueId, w: ValueId },
    /// The routed experts: `out [T, H] = Σ_k w[t,k] · expert_{idx[t,k]}(x[t])` (NVFP4 gate/up, GELU-tanh·mul, NVFP4
    /// down; each expert quantizes its input with its own scales). Synchronizes with the host (routing → per-expert
    /// GEMM row counts), so a forward with this op runs eagerly, never as a captured graph.
    Moe { layer: usize, x: ValueId, idx: ValueId, w: ValueId, out: ValueId },
    /// The layer end, in place: `m = bf16(bf16(norm(mlp)·w1) + bf16(norm(moe)·w2))`,
    /// `residual_out = bf16(bf16(residual + bf16(norm(m)·w)) · layer_scalar)`.
    FfnOut { layer: usize, residual: ValueId, mlp: ValueId, moe: ValueId, layer_scalar: f32, residual_out: ValueId },
    /// `out [Q, H] = src[answer_rows]`.
    GatherAnswers { src: ValueId, out: ValueId },
    /// `out = tanh(x / cap) · cap` (f32).
    Softcap { x: ValueId, cap: f32, out: ValueId },
}

impl G4Op {
    pub fn outputs(&self) -> Vec<ValueId> {
        use G4Op::*;
        match self {
            EmbedScale { out, .. } | ScaleRows { out, .. } | RmsNorm { out, .. } | HeadNormRope { out, .. } | Attn { out, .. }
            | RouterNorm { out, .. } | Moe { out, .. } | GatherAnswers { out, .. } | Softcap { out, .. } => vec![*out],
            AddNorm { residual_out, .. } | FfnOut { residual_out, .. } => vec![*residual_out],
            PostAttn { residual_out, q, s, rn, xe, .. } => vec![*residual_out, *q, *s, *rn, *xe],
            FfnOutNorm { residual_out, hn, .. } => vec![*residual_out, *hn],
            RmsNormNvfp4 { q, s, .. } | GeluMulNvfp4 { q, s, .. } => vec![*q, *s],
            RouterTopK { idx, w, .. } => vec![*idx, *w],
        }
    }

    pub fn inputs(&self) -> Vec<ValueId> {
        use G4Op::*;
        match self {
            ScaleRows { x, .. } | RmsNormNvfp4 { x, .. } | RouterNorm { x, .. } | Softcap { x, .. } => vec![*x],
            RmsNorm { x, .. } | HeadNormRope { x, .. } => vec![x.value()],
            AddNorm { residual, x, .. } | PostAttn { residual, x, .. } => vec![*residual, *x],
            FfnOutNorm { residual, mlp, moe, .. } => vec![*residual, *mlp, *moe],
            GeluMulNvfp4 { gu, .. } => vec![*gu],
            Attn { q, k, v, .. } => vec![*q, *k, *v],
            RouterTopK { logits, .. } => vec![*logits],
            Moe { x, idx, w, .. } => vec![*x, *idx, *w],
            FfnOut { residual, mlp, moe, .. } => vec![*residual, *mlp, *moe],
            GatherAnswers { src, .. } => vec![*src],
            EmbedScale { .. } => vec![],
        }
    }

    pub fn in_place(&self) -> Option<(ValueId, ValueId)> {
        match self {
            G4Op::AddNorm { residual, residual_out, .. } | G4Op::FfnOut { residual, residual_out, .. }
            | G4Op::PostAttn { residual, residual_out, .. } | G4Op::FfnOutNorm { residual, residual_out, .. } => {
                Some((*residual, *residual_out))
            }
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        use G4Op::*;
        match self {
            EmbedScale { .. } => "g4_embed_scale",
            ScaleRows { .. } => "g4_scale_rows",
            RmsNorm { .. } => "g4_rms_norm",
            AddNorm { .. } => "g4_add_norm",
            RmsNormNvfp4 { .. } => "g4_rms_norm_nvfp4",
            GeluMulNvfp4 { .. } => "g4_gelu_mul_nvfp4",
            HeadNormRope { .. } => "g4_head_norm_rope",
            Attn { .. } => "g4_attn",
            RouterNorm { .. } => "g4_router_norm",
            RouterTopK { .. } => "g4_router_topk",
            Moe { .. } => "g4_moe",
            FfnOut { .. } => "g4_ffn_out",
            PostAttn { .. } => "g4_post_attn",
            FfnOutNorm { .. } => "g4_ffn_out_norm",
            GatherAnswers { .. } => "g4_gather_answers",
            Softcap { .. } => "g4_softcap",
        }
    }

    pub fn profile_label(&self) -> String {
        use G4Op::*;
        match self {
            EmbedScale { .. } => "embedding".into(),
            ScaleRows { .. } => "pointwise.scale".into(),
            RmsNorm { .. } | AddNorm { .. } | FfnOut { .. } | FfnOutNorm { .. } => "norm.g4".into(),
            PostAttn { .. } => "norm.g4_post_attn".into(),
            RmsNormNvfp4 { .. } | GeluMulNvfp4 { .. } => format!("nvfp4.{}", self.name()),
            HeadNormRope { .. } => "attn.head_norm_rope".into(),
            Attn { .. } => "attn.g4_attn".into(),
            RouterNorm { .. } | RouterTopK { .. } => "moe.router".into(),
            Moe { .. } => "moe.experts".into(),
            GatherAnswers { .. } => "readout.gather".into(),
            Softcap { .. } => "readout.softcap".into(),
        }
    }
}
