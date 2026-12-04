//! `config.json` of a Gemma 4 decision checkpoint (`model_type: gemma4`, docs/GROUNDHOG.md §1), served text-only.
//!
//! Only what G0 implements is accepted: the Gemma 4 text decoder with interleaved sliding-window and full attention
//! layers, a dense GELU-tanh MLP plus a routed MoE block in every layer, tied embeddings, the `slot_lm` readout with
//! a final logit softcap, and NVFP4 (compressed-tensors `nvfp4-pack-quantized`) MLP and expert projections.
//! Anything else (per-layer input embeddings, KV sharing, double-wide MLPs, bidirectional sliding layers, an
//! attention mask other than the declared ones, bf16 experts) is refused at load instead of served differently.
//!
//! Head geometry follows transformers 5.17 `Gemma4TextConfig.__post_init__`: sliding layers use `head_dim` and
//! `num_key_value_heads`; full layers use `global_head_dim` (default 512) and, when `attention_k_eq_v`,
//! `num_global_key_value_heads` (default: `num_key_value_heads`). With `attention_k_eq_v` a full layer has no
//! `v_proj`: v is the k projection's output (before `k_norm` and RoPE).

use crate::engine::config::{CheckpointProfile, QEV_MAX_BRANCH_TOKENS, QEV_MAX_REQUEST_TOKENS, WeightFormat};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::path::Path;

/// Longest branch (state + one question) of the long-context profile: groundhog-1's training length per complete
/// question branch (model card).
pub const G4_LONG_BRANCH_TOKENS: usize = 131_072;
/// Longest request of the long-context profile: twice the branch limit, as qev's defaults (32,768 / 65,536), so a
/// maximal branch can carry more questions; the engine's largest bucket is then 262,144 tokens (docs/G2.md: memory
/// and step time at that bucket, and why not more). The L1 long set needs 163,849 (`mix-128k`: a 97,689-token state
/// with two 33,080-token questions); its gates ran in packed steps of up to 261,567 tokens in this bucket.
pub const G4_LONG_REQUEST_TOKENS: usize = 262_144;
/// Whether the long-context profile is the default. **On** since the G2 evaluation (docs/G2.md, "Evaluation against
/// `[groundhog_long]`"), for the numerics whose long-context gates pass: the default native-FP4 numerics (`fp4`)
/// pass every `[groundhog_long]` gate that binds for them. The `qdq` numerics fail one binding gate (the per-row
/// maximum at layers 4 and 5 on 1 of 7,913 sampled rows, a MoE routing near-tie amplified by the reference's own FFN),
/// so `qdq` keeps qev's limits unless `SYSONE_G4_PROFILE=long` selects the profile explicitly.
pub const G4_LONG_CONTEXT_DEFAULT: bool = true;

/// The engine buckets of the long-context profile up to `max` tokens: powers of two to 32,768, then 1.5× steps
/// (49,152, 65,536, 98,304, 131,072, 196,608, 262,144): one long request is never split, and above 32k a
/// power-of-two ladder would pad a 132k-token request to 262,144 rows of projections and norms (docs/G2.md).
pub fn long_buckets_up_to(max: usize) -> Vec<usize> {
    let mut b = vec![256usize];
    while *b.last().unwrap() < max {
        let t = *b.last().unwrap();
        let next = if t >= 32768 && t.is_power_of_two() { t + t / 2 } else if t.is_power_of_two() { 2 * t } else { t / 3 * 4 };
        b.push(next);
    }
    b
}

/// The long-context profile is selected: `$SYSONE_G4_PROFILE` = `long` (or `default`: qev's limits), else
/// [`G4_LONG_CONTEXT_DEFAULT`] for the engine's NVFP4 numerics (`$SYSONE_G4_FP4_GEMM`, see [`long_context_with`]).
pub fn long_context() -> Result<bool> {
    let numerics = crate::engine::gemma4::kernels::Nvfp4Numerics::from_env()?;
    long_context_with(std::env::var("SYSONE_G4_PROFILE").ok().as_deref(), numerics)
}

/// [`long_context`] for a `SYSONE_G4_PROFILE` value and the NVFP4 numerics: unset or empty selects the long-context
/// profile by default only for the validated `fp4` numerics.
pub fn long_context_with(profile: Option<&str>, numerics: crate::engine::gemma4::kernels::Nvfp4Numerics) -> Result<bool> {
    use crate::engine::gemma4::kernels::Nvfp4Numerics;
    match profile {
        None | Some("") => Ok(G4_LONG_CONTEXT_DEFAULT && numerics == Nvfp4Numerics::Fp4),
        Some("long") => Ok(true),
        Some("default") => Ok(false),
        Some(other) => bail!("SYSONE_G4_PROFILE={other:?}: expected long or default"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum G4LayerType {
    SlidingAttention,
    FullAttention,
}

#[derive(Clone, Debug, Deserialize)]
pub struct G4Rope {
    pub rope_theta: f64,
    pub rope_type: String,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    /// transformers' `inv_freq /= factor` (proportional RoPE; linear scaling for `default`). Only 1 is implemented.
    #[serde(default)]
    pub factor: Option<f64>,
}

/// One compressed-tensors quantization argument set (`weights`, `input_activations`).
#[derive(Clone, Debug, Deserialize)]
pub struct G4QuantArgs {
    pub num_bits: u32,
    #[serde(rename = "type")]
    pub kind: String,
    pub strategy: String,
    #[serde(default)]
    pub group_size: Option<u32>,
    pub symmetric: bool,
    /// `false`, `true` or `"local"` (compressed-tensors `DynamicType`).
    #[serde(default)]
    pub dynamic: serde_json::Value,
    #[serde(default)]
    pub scale_dtype: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct G4QuantGroup {
    #[serde(default)]
    pub format: Option<String>,
    pub weights: G4QuantArgs,
    #[serde(default)]
    pub input_activations: Option<G4QuantArgs>,
    #[serde(default)]
    pub output_activations: Option<serde_json::Value>,
}

/// `quantization_config` (compressed-tensors). The engine implements exactly the NVFP4 W4A4 scheme of
/// docs/DESIGN.md §3.1: weights FP4 e2m1, groups of 16 along K, fp8 e4m3 group scales, static; activations the
/// same with dynamic local (per-call) group scales. Any other scheme is refused at load.
#[derive(Clone, Debug, Deserialize)]
pub struct G4QuantizationConfig {
    pub format: String,
    #[serde(default)]
    pub config_groups: std::collections::BTreeMap<String, G4QuantGroup>,
}

impl G4QuantizationConfig {
    fn check(&self) -> Result<()> {
        if self.format != "nvfp4-pack-quantized" {
            return Ok(()); // refused by `Gemma4Config::profile`
        }
        ensure!(!self.config_groups.is_empty(), "quantization_config declares no config_groups");
        let nvfp4 = |what: &str, a: &G4QuantArgs, dynamic: serde_json::Value| -> Result<()> {
            ensure!(a.num_bits == 4 && a.kind == "float" && a.strategy == "tensor_group" && a.group_size == Some(16)
                        && a.symmetric && a.dynamic == dynamic
                        && a.scale_dtype.as_deref().is_none_or(|d| d == "torch.float8_e4m3fn"),
                    "{what} quantization {a:?} is not NVFP4 (4-bit float, tensor_group 16, symmetric, dynamic \
                     {dynamic}, fp8 e4m3 scales)");
            Ok(())
        };
        for (name, g) in &self.config_groups {
            ensure!(g.format.as_deref().is_none_or(|f| f == self.format), "{name}: format {:?}", g.format);
            nvfp4(&format!("{name}.weights"), &g.weights, false.into())?;
            let Some(a) = &g.input_activations else { bail!("{name}: no input_activations (W4A16 is not supported)") };
            nvfp4(&format!("{name}.input_activations"), a, "local".into())?;
            ensure!(g.output_activations.as_ref().is_none_or(|o| o.is_null()), "{name}: output activations quantized");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct G4RopeParameters {
    pub sliding_attention: G4Rope,
    pub full_attention: G4Rope,
}

#[derive(Clone, Debug, Deserialize)]
pub struct G4TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<G4LayerType>,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub hidden_activation: String,
    pub tie_word_embeddings: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub global_head_dim: Option<usize>,
    #[serde(default)]
    pub num_global_key_value_heads: Option<usize>,
    pub attention_k_eq_v: bool,
    pub attention_bias: bool,
    pub final_logit_softcapping: Option<f64>,
    pub sliding_window: usize,
    pub rope_parameters: G4RopeParameters,
    pub enable_moe_block: bool,
    pub num_experts: usize,
    pub top_k_experts: usize,
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    #[serde(default)]
    pub use_bidirectional_attention: Option<String>,
    /// transformers ≥ 5.19 writes the resolved per-layer geometry; G0 derives it from the fields above and refuses
    /// a config that carries its own.
    #[serde(default)]
    pub per_layer_config: Option<serde_json::Value>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct G4AttentionOverrides {
    pub full_attention: String,
    #[serde(default)]
    pub sliding_attention: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct G4Overrides {
    pub attention: G4AttentionOverrides,
    pub readout: String,
    pub n_slots: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Gemma4Config {
    pub model_type: String,
    pub text_config: G4TextConfig,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub modeling_overrides: Option<G4Overrides>,
    /// The key the groundhog checkpoints carry (Baseten's name for `modeling_overrides`), used when
    /// `modeling_overrides` is absent. See [`Gemma4Config::overrides`].
    #[serde(default)]
    pub baseten_modeling_overrides: Option<G4Overrides>,
    #[serde(default)]
    pub quantization_config: Option<G4QuantizationConfig>,
    /// Multimodal placeholder ids (`<|image|>`, `<|audio|>`, `<|video|>`). Served text-only, `Gemma4Model.forward`
    /// replaces them with `text_config.pad_token_id` before the embedding (docs/R1.md).
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub audio_token_id: Option<u32>,
    #[serde(default)]
    pub video_token_id: Option<u32>,
}

/// Geometry of one attention layer (resolved from the config).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnGeom {
    pub sliding: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// v is the k projection's output (`attention_k_eq_v` on a full layer): no `v_proj`.
    pub k_eq_v: bool,
}

impl AttnGeom {
    pub fn q_cols(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn kv_cols(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

impl Gemma4Config {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text).with_context(|| format!("parsing {} as gemma4", path.display()))?;
        cfg.check()?;
        Ok(cfg)
    }

    /// The readout and attention overrides: `modeling_overrides` (the key qev's serve.patch reads), else
    /// `baseten_modeling_overrides` (the key groundhog-1's config.json carries; both declare the same fields).
    pub fn overrides(&self) -> Option<&G4Overrides> {
        self.modeling_overrides.as_ref().or(self.baseten_modeling_overrides.as_ref())
    }

    /// Full attention layers are block-bidirectional (prefix block, suffix block) rather than causal.
    pub fn block_bidirectional(&self) -> bool {
        self.overrides().is_some_and(|o| o.attention.full_attention == "block_bidirectional")
    }

    pub fn check(&self) -> Result<()> {
        let t = &self.text_config;
        ensure!(self.model_type == "gemma4", "model_type {:?} is not gemma4", self.model_type);
        ensure!(t.layer_types.len() == t.num_hidden_layers, "layer_types does not match num_hidden_layers");
        ensure!(t.hidden_activation == "gelu_pytorch_tanh", "hidden_activation {:?} unsupported", t.hidden_activation);
        ensure!(t.tie_word_embeddings && self.tie_word_embeddings != Some(false), "untied embeddings unsupported");
        ensure!(!t.attention_bias, "attention bias unsupported");
        ensure!(t.enable_moe_block, "Gemma 4 without the MoE block is not supported");
        ensure!(t.hidden_size_per_layer_input == 0, "per-layer input embeddings unsupported");
        ensure!(t.num_kv_shared_layers == 0, "KV-shared layers unsupported");
        ensure!(!t.use_double_wide_mlp, "double-wide MLP unsupported");
        ensure!(t.use_bidirectional_attention.as_deref() != Some("all"),
                "use_bidirectional_attention \"all\" (non-causal sliding layers) unsupported");
        ensure!(t.per_layer_config.is_none(), "a config with an explicit per_layer_config is not supported");
        ensure!(t.final_logit_softcapping.is_some_and(|c| c > 0.0), "final_logit_softcapping must be set");
        ensure!(t.top_k_experts >= 1 && t.top_k_experts <= t.num_experts, "top_k_experts {} of {}", t.top_k_experts,
                t.num_experts);
        ensure!(t.sliding_window >= 1, "sliding_window must be >= 1");
        ensure!(t.layer_types.last() == Some(&G4LayerType::FullAttention), "the last layer must be full attention");
        let s = &t.rope_parameters.sliding_attention;
        ensure!(s.rope_type == "default" && s.partial_rotary_factor.unwrap_or(1.0) == 1.0,
                "sliding rope {:?} unsupported", s);
        let f = &t.rope_parameters.full_attention;
        ensure!(f.rope_type == "proportional" || f.rope_type == "default", "full rope_type {:?} unsupported", f.rope_type);
        for r in [s, f] {
            ensure!(r.factor.unwrap_or(1.0) == 1.0, "rope factor {:?} unsupported (inv_freq would be divided by it)",
                    r.factor);
        }
        // The kernels' tile shapes (kernels::gemma4): power-of-two expert count, top-k, head counts, head dims and
        // query heads per kv head. Refused here rather than at the first launch.
        ensure!(t.num_experts.is_power_of_two() && t.top_k_experts.is_power_of_two(),
                "num_experts {} and top_k_experts {} must be powers of two", t.num_experts, t.top_k_experts);
        ensure!(t.num_attention_heads.is_power_of_two(), "num_attention_heads {} must be a power of two",
                t.num_attention_heads);
        for l in [self.geom(G4LayerType::SlidingAttention), self.geom(G4LayerType::FullAttention)] {
            ensure!(l.kv_heads >= 1 && t.num_attention_heads % l.kv_heads == 0, "{} heads not divisible by {} kv heads",
                    t.num_attention_heads, l.kv_heads);
            ensure!(l.head_dim % 2 == 0, "odd head_dim {}", l.head_dim);
            ensure!(l.kv_heads.is_power_of_two() && l.head_dim.is_power_of_two(),
                    "kv heads {} and head_dim {} must be powers of two", l.kv_heads, l.head_dim);
        }
        if let Some(q) = &self.quantization_config {
            q.check()?;
        }
        let Some(o) = self.overrides() else { bail!("config.json declares no modeling_overrides (attention, readout)") };
        ensure!(matches!(o.attention.full_attention.as_str(), "block_bidirectional" | "causal"),
                "full_attention mask {:?} unsupported", o.attention.full_attention);
        ensure!(o.attention.sliding_attention.as_deref().unwrap_or("causal") == "causal",
                "sliding_attention mask {:?} unsupported", o.attention.sliding_attention);
        ensure!(o.readout == "slot_lm", "readout {:?} unsupported", o.readout);
        Ok(())
    }

    /// The checkpoint profile: G0 serves the NVFP4 (W4A4 on the dense MLP and the experts) checkpoint only. With the
    /// long-context profile ([`long_context`]: the default for the `fp4` numerics) the limits are
    /// [`G4_LONG_BRANCH_TOKENS`] (the 131,072 tokens per question branch groundhog-1 was trained for) and
    /// [`G4_LONG_REQUEST_TOKENS`], validated against L1's `[groundhog_long]` gates (docs/G2.md); otherwise qev's
    /// defaults (the card itself exercises only 93–624-token branches).
    pub fn profile(&self) -> Result<CheckpointProfile> {
        self.profile_with(long_context()?)
    }

    /// [`Self::profile`] with the long-context limits on or off.
    pub fn profile_with(&self, long: bool) -> Result<CheckpointProfile> {
        match self.quantization_config.as_ref().map(|q| q.format.as_str()) {
            Some("nvfp4-pack-quantized") if long => Ok(CheckpointProfile {
                weights: WeightFormat::Nvfp4,
                max_branch_tokens: G4_LONG_BRANCH_TOKENS,
                max_request_tokens: G4_LONG_REQUEST_TOKENS,
                limits_source: "gemma4 long-context profile (131,072 tokens per branch, as groundhog-1 was trained; \
                                docs/G2.md)",
            }),
            Some("nvfp4-pack-quantized") => Ok(CheckpointProfile {
                weights: WeightFormat::Nvfp4,
                max_branch_tokens: QEV_MAX_BRANCH_TOKENS,
                max_request_tokens: QEV_MAX_REQUEST_TOKENS,
                limits_source: "qev defaults (gemma4 NVFP4 checkpoint; validated upstream only on 93-624-token branches)",
            }),
            None => bail!("bf16 gemma4 checkpoints are not supported yet (G0 serves the NVFP4 checkpoint)"),
            Some(f) => bail!("quantization format {f:?} is not supported (nvfp4-pack-quantized)"),
        }
    }

    /// The attention geometry of a layer type.
    pub fn geom(&self, ty: G4LayerType) -> AttnGeom {
        let t = &self.text_config;
        match ty {
            G4LayerType::SlidingAttention => AttnGeom {
                sliding: true,
                heads: t.num_attention_heads,
                kv_heads: t.num_key_value_heads,
                head_dim: t.head_dim,
                k_eq_v: false,
            },
            G4LayerType::FullAttention => AttnGeom {
                sliding: false,
                heads: t.num_attention_heads,
                kv_heads: if t.attention_k_eq_v {
                    t.num_global_key_value_heads.unwrap_or(t.num_key_value_heads)
                } else {
                    t.num_key_value_heads
                },
                head_dim: t.global_head_dim.unwrap_or(512),
                k_eq_v: t.attention_k_eq_v,
            },
        }
    }

    pub fn layer_geom(&self, layer: usize) -> AttnGeom {
        self.geom(self.text_config.layer_types[layer])
    }

    /// The most tokens one engine step (bucket) may hold. The attention kernels (`g4_attn`, `g4_attn1`) address the
    /// query and output rows with 32-bit offsets `row · heads · head_dim (+ column)`, so every element index of a
    /// `[tokens, heads · head_dim]` buffer must fit in an i32: `tokens · q_cols <= 2^31`. groundhog-1's full layers
    /// (16 heads × 512) give 262,144, the long-context profile's largest bucket. The MoE runs in chunks
    /// (`SYSONE_G4_MOE_CHUNK`) and the other per-token buffers are narrower, so attention is the binding bound.
    pub fn max_step_tokens(&self) -> usize {
        let widest = [G4LayerType::SlidingAttention, G4LayerType::FullAttention]
            .into_iter()
            .map(|ty| { let g = self.geom(ty); g.q_cols().max(g.kv_cols()) })
            .chain([2 * self.text_config.intermediate_size, self.text_config.hidden_size])
            .max()
            .unwrap_or(1)
            .max(1);
        (1usize << 31) / widest
    }

    /// `inv_freq` (`[head_dim / 2]`, f32) of a layer type's RoPE, as transformers computes it: `default` is
    /// `1 / θ^(2i/d)` over every pair; `proportional` keeps `int(factor · d / 2)` such frequencies (still with
    /// `2i/d` exponents) and zeros for the rest, so those dims pass through unrotated (cos = 1, sin = 0).
    pub fn inv_freq(&self, ty: G4LayerType) -> Vec<f32> {
        let g = self.geom(ty);
        let d = g.head_dim;
        let (rope, prop) = match ty {
            G4LayerType::SlidingAttention => (&self.text_config.rope_parameters.sliding_attention, false),
            G4LayerType::FullAttention => {
                let f = &self.text_config.rope_parameters.full_attention;
                (f, f.rope_type == "proportional")
            }
        };
        let rotated = if prop { (rope.partial_rotary_factor.unwrap_or(1.0) * d as f64 / 2.0) as usize } else { d / 2 };
        rope_inv_freq(rope.rope_theta, d, rotated)
    }

    /// The embedding scale `bf16(sqrt(hidden))` (`Gemma4TextScaledWordEmbedding`: a float32 buffer cast to the
    /// weight dtype before the product).
    pub fn embed_scale(&self) -> f32 {
        let s = (self.text_config.hidden_size as f64).sqrt() as f32;
        half::bf16::from_f32(s).to_f32()
    }

    /// The token ids the text decoder embeds: every multimodal placeholder id (`image_token_id`, `audio_token_id`,
    /// `video_token_id`) replaced by `text_config.pad_token_id` (default 0), as `Gemma4Model.forward` does for
    /// text-only input. `None` when `ids` contains no placeholder (the common case: no copy).
    pub fn text_only_ids(&self, ids: &[u32]) -> Option<Vec<u32>> {
        let ph = [self.image_token_id, self.audio_token_id, self.video_token_id];
        let is_ph = |t: &u32| ph.iter().any(|p| *p == Some(*t));
        if !ids.iter().any(is_ph) {
            return None;
        }
        let pad = self.text_config.pad_token_id.unwrap_or(0);
        Some(ids.iter().map(|t| if is_ph(t) { pad } else { *t }).collect())
    }

    /// The router's `hidden_size ** -0.5` (a Python float; multiplied in f32).
    pub fn router_root_scale(&self) -> f32 {
        (self.text_config.hidden_size as f64).powf(-0.5) as f32
    }

    pub fn softcap(&self) -> f32 {
        self.text_config.final_logit_softcapping.unwrap_or(0.0) as f32
    }
}

/// `inv_freq[i] = 1 / θ^(2i/d)` for `i < rotated` (torch fp32: the exponent `arange(0, 2r, 2) / d` in f32, then
/// `θ ** e` and `1 / ·` in f32), zeros for `rotated <= i < d/2`.
pub fn rope_inv_freq(theta: f64, d: usize, rotated: usize) -> Vec<f32> {
    (0..d / 2)
        .map(|i| {
            if i < rotated {
                let e = (2 * i) as f32 / d as f32;
                1.0f32 / (theta as f32).powf(e)
            } else {
                0.0
            }
        })
        .collect()
}

/// groundhog-1's `quantization_config` without `targets` and `ignore` (the tiny test checkpoint's, and the tests').
pub fn nvfp4_quantization_json() -> serde_json::Value {
    let args = |dynamic: serde_json::Value| serde_json::json!({
        "actorder": null, "block_structure": null, "dynamic": dynamic, "group_size": 16, "num_bits": 4,
        "observer": "static_minmax", "observer_kwargs": {}, "scale_dtype": "torch.float8_e4m3fn",
        "strategy": "tensor_group", "symmetric": true, "type": "float", "zp_dtype": null
    });
    serde_json::json!({
        "format": "nvfp4-pack-quantized", "quant_method": "compressed-tensors", "quantization_status": "compressed",
        "config_groups": {"group_0": {"format": "nvfp4-pack-quantized", "input_activations": args("local".into()),
                                      "output_activations": null, "weights": args(false.into())}}
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// groundhog-1's `config.json` fields (the real values).
    pub(crate) fn groundhog_json() -> serde_json::Value {
        let layer_types: Vec<&str> =
            (0..30).map(|i| if i % 6 == 5 { "full_attention" } else { "sliding_attention" }).collect();
        serde_json::json!({
            "model_type": "gemma4",
            "tie_word_embeddings": true,
            "baseten_modeling_overrides": {
                "attention": {"full_attention": "block_bidirectional", "sliding_attention": "causal"},
                "head_dim": 256, "n_slots": 256, "readout": "slot_lm"
            },
            "quantization_config": nvfp4_quantization_json(),
            "image_token_id": 258880, "audio_token_id": 258881, "video_token_id": 258884,
            "text_config": {
                "pad_token_id": 0,
                "attention_bias": false, "attention_k_eq_v": true, "enable_moe_block": true,
                "final_logit_softcapping": 30.0, "global_head_dim": 512, "head_dim": 256,
                "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 2816, "hidden_size_per_layer_input": 0,
                "intermediate_size": 2112, "layer_types": layer_types, "moe_intermediate_size": 704,
                "num_attention_heads": 16, "num_experts": 128, "num_global_key_value_heads": 2,
                "num_hidden_layers": 30, "num_key_value_heads": 8, "num_kv_shared_layers": 0, "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
                },
                "sliding_window": 1024, "tie_word_embeddings": true, "top_k_experts": 8,
                "use_bidirectional_attention": "vision", "use_double_wide_mlp": false, "vocab_size": 262144
            }
        })
    }

    #[test]
    fn groundhog_is_accepted_with_its_geometry() {
        let c: Gemma4Config = serde_json::from_value(groundhog_json()).unwrap();
        c.check().unwrap();
        assert!(c.block_bidirectional());
        let s = c.layer_geom(0);
        assert_eq!((s.sliding, s.heads, s.kv_heads, s.head_dim, s.k_eq_v), (true, 16, 8, 256, false));
        let f = c.layer_geom(5);
        assert_eq!((f.sliding, f.heads, f.kv_heads, f.head_dim, f.k_eq_v), (false, 16, 2, 512, true));
        assert_eq!(c.embed_scale(), 53.0);
        let inv = c.inv_freq(G4LayerType::FullAttention);
        assert_eq!(inv.len(), 256);
        assert_eq!(inv.iter().filter(|&&x| x != 0.0).count(), 64);
        assert_eq!(c.inv_freq(G4LayerType::SlidingAttention).len(), 128);
        assert_eq!(c.profile().unwrap().weights, WeightFormat::Nvfp4);
    }

    /// The step limit from the attention kernels' 32-bit offsets: full layers are 16 × 512 wide, so 262,144 tokens,
    /// exactly the long-context profile's largest bucket; a larger ladder (e.g. `--token-budget 300000`, whose next
    /// rung is 393,216) is refused by the engine at load instead of wrapping offsets.
    #[test]
    fn step_limit_covers_the_long_profile_and_no_more() {
        let c: Gemma4Config = serde_json::from_value(groundhog_json()).unwrap();
        assert_eq!(c.max_step_tokens(), 262_144);
        let max = c.max_step_tokens();
        assert!(max * c.layer_geom(5).q_cols() <= 1 << 31 && (max + 1) * c.layer_geom(5).q_cols() > 1 << 31);
        assert_eq!(long_buckets_up_to(G4_LONG_REQUEST_TOKENS).last(), Some(&max));
        assert!(*long_buckets_up_to(300_000).last().unwrap() > max, "a larger budget builds a bucket the engine refuses");
    }

    /// The long-context profile (131,072 per branch, 262,144 per request) is the default for the default `fp4`
    /// numerics, which pass every binding `[groundhog_long]` gate (docs/G2.md); `qdq` keeps qev's limits unless
    /// `SYSONE_G4_PROFILE=long`; `SYSONE_G4_PROFILE=default` restores qev's limits for both.
    #[test]
    fn long_context_profile_is_the_default_for_fp4() {
        use crate::engine::gemma4::kernels::Nvfp4Numerics::{Fp4, Qdq};
        let c: Gemma4Config = serde_json::from_value(groundhog_json()).unwrap();
        let d = c.profile_with(false).unwrap();
        assert_eq!((d.max_branch_tokens, d.max_request_tokens), (32768, 65536));
        let l = c.profile_with(true).unwrap();
        assert_eq!((l.max_branch_tokens, l.max_request_tokens), (131_072, 262_144));
        assert!(G4_LONG_CONTEXT_DEFAULT, "on since the G2 evaluation against [groundhog_long]");
        assert!(l.max_branch_tokens >= 130_769 && l.max_request_tokens >= 163_849, "the L1 long set fits");
        assert!(long_context_with(None, Fp4).unwrap() && long_context_with(Some(""), Fp4).unwrap());
        assert!(!long_context_with(None, Qdq).unwrap(), "qdq fails a binding [groundhog_long] gate: opt-in only");
        assert!(long_context_with(Some("long"), Qdq).unwrap() && long_context_with(Some("long"), Fp4).unwrap());
        assert!(!long_context_with(Some("default"), Fp4).unwrap() && !long_context_with(Some("default"), Qdq).unwrap());
        assert!(long_context_with(Some("huge"), Fp4).is_err());
        assert_eq!(long_buckets_up_to(262_144)[7..], [32768, 49152, 65536, 98304, 131072, 196608, 262144]);
        assert_eq!(long_buckets_up_to(65536).last(), Some(&65536));
    }

    /// Bit patterns of torch 2.13's (CPU, fp32) `inv_freq` for both layer kinds (`compute_default_rope_parameters`,
    /// `_compute_proportional_rope_parameters`).
    #[test]
    fn inv_freq_matches_torch_bits() {
        let c: Gemma4Config = serde_json::from_value(groundhog_json()).unwrap();
        let s = c.inv_freq(G4LayerType::SlidingAttention);
        let bits = |v: &[f32], i: &[usize]| i.iter().map(|&j| v[j].to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&s, &[0, 1, 5, 37, 127]), [0x3f800000, 0x3f6e39f8, 0x3f32a506, 0x3d8eea6b, 0x38e15c91]);
        let f = c.inv_freq(G4LayerType::FullAttention);
        assert_eq!(bits(&f, &[0, 1, 5, 37, 63]), [0x3f800000, 0x3f728cf8, 0x3f437523, 0x3e0b0801, 0x3d08b588]);
        assert!(f[64..].iter().all(|&x| x == 0.0));
    }

    /// `<|image|>`, `<|audio|>`, `<|video|>` embed as `<pad>`; `<|image>` (255999) and `<|audio>` (256000) do not.
    #[test]
    fn placeholders_embed_as_pad() {
        let c: Gemma4Config = serde_json::from_value(groundhog_json()).unwrap();
        assert_eq!(c.text_only_ids(&[2, 255999, 256000, 105]), None);
        assert_eq!(c.text_only_ids(&[2, 258880, 7, 258881, 258884, 258882]).unwrap(), [2, 0, 7, 0, 0, 258882]);
    }

    #[test]
    fn unsupported_variants_are_refused() {
        let mutate = |f: &dyn Fn(&mut serde_json::Value)| {
            let mut j = groundhog_json();
            f(&mut j);
            serde_json::from_value::<Gemma4Config>(j).map_err(anyhow::Error::from).and_then(|c| c.check())
        };
        assert!(mutate(&|_| {}).is_ok());
        assert!(mutate(&|j| j["text_config"]["hidden_size_per_layer_input"] = 256.into()).is_err());
        assert!(mutate(&|j| j["text_config"]["use_bidirectional_attention"] = "all".into()).is_err());
        assert!(mutate(&|j| j["text_config"]["hidden_activation"] = "silu".into()).is_err());
        assert!(mutate(&|j| j["baseten_modeling_overrides"]["readout"] = "head".into()).is_err());
        assert!(mutate(&|j| j["baseten_modeling_overrides"]["attention"]["sliding_attention"] = "block_bidirectional".into())
            .is_err());
        assert!(mutate(&|j| { j.as_object_mut().unwrap().remove("baseten_modeling_overrides"); }).is_err());
        // RoPE scaling and kernel shape constraints are refused at load, not at the first launch
        assert!(mutate(&|j| j["text_config"]["rope_parameters"]["full_attention"]["factor"] = 8.0.into()).is_err());
        assert!(mutate(&|j| j["text_config"]["rope_parameters"]["sliding_attention"]["factor"] = 2.0.into()).is_err());
        assert!(mutate(&|j| j["text_config"]["rope_parameters"]["full_attention"]["factor"] = 1.0.into()).is_ok());
        assert!(mutate(&|j| j["text_config"]["num_experts"] = 96.into()).is_err());
        assert!(mutate(&|j| j["text_config"]["top_k_experts"] = 6.into()).is_err());
        assert!(mutate(&|j| j["text_config"]["num_attention_heads"] = 24.into()).is_err());
        assert!(mutate(&|j| j["text_config"]["global_head_dim"] = 384.into()).is_err());
        // the activation scheme is NVFP4 W4A4 with dynamic local scales
        let qa = |k: &'static str, v: serde_json::Value| move |j: &mut serde_json::Value| {
            j["quantization_config"]["config_groups"]["group_0"]["input_activations"][k] = v.clone();
        };
        assert!(mutate(&qa("dynamic", true.into())).is_err());
        assert!(mutate(&qa("group_size", 32.into())).is_err());
        assert!(mutate(&qa("strategy", "tensor".into())).is_err());
        assert!(mutate(&qa("scale_dtype", "torch.bfloat16".into())).is_err());
        assert!(mutate(&|j| j["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] = 8.into())
            .is_err());
        assert!(mutate(&|j| j["quantization_config"]["config_groups"]["group_0"]["input_activations"] =
            serde_json::Value::Null).is_err());
        assert!(mutate(&|j| { j["quantization_config"].as_object_mut().unwrap().remove("config_groups"); }).is_err());
        let mut j = groundhog_json();
        j.as_object_mut().unwrap().remove("quantization_config");
        let c: Gemma4Config = serde_json::from_value(j).unwrap();
        assert!(c.profile().is_err());
    }
}
