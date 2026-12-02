//! A tiny random Gemma 4 checkpoint (config.json + model.safetensors) with the groundhog-1 layout: NVFP4 dense MLP and
//! experts (compressed-tensors `nvfp4-pack-quantized`, weights RTN-quantized from random floats), bf16 attention,
//! router, norms and layer scalars, tied embeddings. For the CPU-vs-GPU tests of the engine and the loader.

use anyhow::{Context as _, Result};
use half::bf16;
use std::path::Path;

use crate::engine::gemma4::config::nvfp4_quantization_json;
use crate::engine::gemma4::cpu_ref::{E2M1, e4m3_to_f32, f32_to_e4m3};

#[derive(Clone, Debug)]
pub struct TinySpec {
    pub hidden: usize,
    pub inter: usize,
    pub moe_inter: usize,
    pub experts: usize,
    pub top_k: usize,
    /// `true` = full attention.
    pub full: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub global_kv_heads: usize,
    pub vocab: usize,
    pub window: usize,
    pub block_bidirectional: bool,
}

impl Default for TinySpec {
    /// Head geometry as groundhog-1 (the attention kernels' real shapes), everything else small.
    fn default() -> Self {
        TinySpec {
            hidden: 256,
            inter: 192,
            moe_inter: 64,
            experts: 16,
            top_k: 4,
            full: vec![false, false, true, false, true],
            heads: 4,
            kv_heads: 2,
            head_dim: 256,
            global_head_dim: 512,
            global_kv_heads: 1,
            vocab: 640,
            window: 24,
            block_bidirectional: true,
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        let (u, v) = (self.unit().max(1e-300), self.unit());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit() as f32
    }
}

enum Data {
    Bf16(Vec<f32>),
    F32(Vec<f32>),
    U8(Vec<u8>),
    F8(Vec<u8>),
}

struct Writer {
    tensors: Vec<(String, Vec<usize>, Data)>,
}

impl Writer {
    fn bf16(&mut self, name: String, shape: &[usize], v: Vec<f32>) {
        assert_eq!(shape.iter().product::<usize>(), v.len(), "{name}");
        self.tensors.push((name, shape.to_vec(), Data::Bf16(v)));
    }

    /// RTN NVFP4 weight `[n, k]` (compressed-tensors' scheme: `wgs = 448·6 / amax`, group scales `amax_g / 6 · wgs`
    /// in e4m3, values to the nearest e2m1) with input global scale `igs`.
    fn nvfp4(&mut self, p: &str, n: usize, k: usize, rng: &mut Rng, std: f32, igs: f32) {
        let w: Vec<f32> = (0..n * k).map(|_| rng.normal() * std).collect();
        let amax = w.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-12);
        let wgs = 448.0 * 6.0 / amax;
        let mut packed = vec![0u8; n * k / 2];
        let mut scales = vec![0u8; n * k / 16];
        for r in 0..n {
            for g in 0..k / 16 {
                let grp = &w[r * k + g * 16..r * k + g * 16 + 16];
                let ga = grp.iter().fold(0f32, |a, &b| a.max(b.abs()));
                let s8 = f32_to_e4m3((ga / 6.0 * wgs).min(448.0));
                scales[r * k / 16 + g] = s8;
                let eff = e4m3_to_f32(s8) / wgs;
                for (i, &v) in grp.iter().enumerate() {
                    let y = if eff > 0.0 { (v / eff).clamp(-6.0, 6.0) } else { 0.0 };
                    let mut best = 0u8;
                    for (m, &e) in E2M1.iter().enumerate() {
                        if (e - y.abs()).abs() < (E2M1[best as usize] - y.abs()).abs() {
                            best = m as u8;
                        }
                    }
                    let nib = if y < 0.0 && best != 0 { best | 8 } else { best };
                    let c = g * 16 + i;
                    packed[r * k / 2 + c / 2] |= if c % 2 == 0 { nib } else { nib << 4 };
                }
            }
        }
        self.tensors.push((format!("{p}.weight_packed"), vec![n, k / 2], Data::U8(packed)));
        self.tensors.push((format!("{p}.weight_scale"), vec![n, k / 16], Data::F8(scales)));
        self.tensors.push((format!("{p}.weight_global_scale"), vec![1], Data::F32(vec![wgs])));
        self.tensors.push((format!("{p}.input_global_scale"), vec![1], Data::F32(vec![igs])));
    }

    fn write(self, path: &Path) -> Result<()> {
        let mut header = serde_json::Map::new();
        let mut body: Vec<u8> = Vec::new();
        for (name, shape, data) in self.tensors {
            let (dt, bytes): (&str, Vec<u8>) = match data {
                Data::Bf16(v) => ("BF16", v.iter().flat_map(|x| bf16::from_f32(*x).to_bits().to_le_bytes()).collect()),
                Data::F32(v) => ("F32", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
                Data::U8(v) => ("U8", v),
                Data::F8(v) => ("F8_E4M3", v),
            };
            let start = body.len();
            body.extend_from_slice(&bytes);
            header.insert(name, serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [start, body.len()]}));
        }
        let mut h = serde_json::to_vec(&serde_json::Value::Object(header))?;
        while h.len() % 8 != 0 {
            h.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + h.len() + body.len());
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        out.extend_from_slice(&body);
        std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
    }
}

/// Write a tiny random checkpoint into `dir` (created if needed).
pub fn write(dir: &Path, s: &TinySpec, seed: u64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut rng = Rng(seed | 1);
    let lm = "model.language_model";
    let h = s.hidden;
    let mut w = Writer { tensors: Vec::new() };
    let vec = |rng: &mut Rng, n: usize, lo: f32, hi: f32| (0..n).map(|_| rng.range(lo, hi)).collect::<Vec<f32>>();
    let normal = |rng: &mut Rng, n: usize, std: f32| (0..n).map(|_| rng.normal() * std).collect::<Vec<f32>>();
    w.bf16(format!("{lm}.embed_tokens.weight"), &[s.vocab, h], normal(&mut rng, s.vocab * h, 1.0 / (h as f32).sqrt()));
    w.bf16(format!("{lm}.norm.weight"), &[h], vec(&mut rng, h, 0.8, 1.2));
    for (i, &full) in s.full.iter().enumerate() {
        let p = format!("{lm}.layers.{i}");
        let (hd, kvh) = if full { (s.global_head_dim, s.global_kv_heads) } else { (s.head_dim, s.kv_heads) };
        for n in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
                  "post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "pre_feedforward_layernorm_2"] {
            let v = vec(&mut rng, h, 0.6, 1.4);
            w.bf16(format!("{p}.{n}.weight"), &[h], v);
        }
        let ls = rng.range(0.4, 0.9);
        w.bf16(format!("{p}.layer_scalar"), &[1], vec![ls]);
        let sa = format!("{p}.self_attn");
        w.bf16(format!("{sa}.q_proj.weight"), &[s.heads * hd, h], normal(&mut rng, s.heads * hd * h, 1.0 / (h as f32).sqrt()));
        w.bf16(format!("{sa}.k_proj.weight"), &[kvh * hd, h], normal(&mut rng, kvh * hd * h, 1.0 / (h as f32).sqrt()));
        if !full {
            w.bf16(format!("{sa}.v_proj.weight"), &[kvh * hd, h], normal(&mut rng, kvh * hd * h, 1.0 / (h as f32).sqrt()));
        }
        let qn = vec(&mut rng, hd, 0.5, 1.5);
        w.bf16(format!("{sa}.q_norm.weight"), &[hd], qn);
        let kn = vec(&mut rng, hd, 0.05, 0.3);
        w.bf16(format!("{sa}.k_norm.weight"), &[hd], kn);
        let ow = normal(&mut rng, h * s.heads * hd, 1.0 / ((s.heads * hd) as f32).sqrt());
        w.bf16(format!("{sa}.o_proj.weight"), &[h, s.heads * hd], ow);
        let rp = normal(&mut rng, s.experts * h, 2.0 / (h as f32).sqrt());
        w.bf16(format!("{p}.router.proj.weight"), &[s.experts, h], rp);
        let rs = vec(&mut rng, h, 0.5, 2.0);
        w.bf16(format!("{p}.router.scale"), &[h], rs);
        let pes = vec(&mut rng, s.experts, 0.9, 1.1);
        w.bf16(format!("{p}.router.per_expert_scale"), &[s.experts], pes);
        let gu_igs = rng.range(300.0, 900.0);
        let kstd = 1.0 / (h as f32).sqrt();
        w.nvfp4(&format!("{p}.mlp.gate_proj"), s.inter, h, &mut rng, kstd, gu_igs);
        w.nvfp4(&format!("{p}.mlp.up_proj"), s.inter, h, &mut rng, kstd, gu_igs);
        let d_igs = rng.range(300.0, 3000.0);
        w.nvfp4(&format!("{p}.mlp.down_proj"), h, s.inter, &mut rng, 1.0 / (s.inter as f32).sqrt(), d_igs);
        let e_igs = rng.range(300.0, 900.0);
        for e in 0..s.experts {
            let ep = format!("{p}.experts.{e}");
            w.nvfp4(&format!("{ep}.gate_proj"), s.moe_inter, h, &mut rng, kstd, e_igs);
            w.nvfp4(&format!("{ep}.up_proj"), s.moe_inter, h, &mut rng, kstd, e_igs);
            let de = rng.range(300.0, 3000.0);
            w.nvfp4(&format!("{ep}.down_proj"), h, s.moe_inter, &mut rng, 1.0 / (s.moe_inter as f32).sqrt(), de);
        }
    }
    w.write(&dir.join("model.safetensors"))?;
    let layer_types: Vec<&str> = s.full.iter().map(|&f| if f { "full_attention" } else { "sliding_attention" }).collect();
    let cfg = serde_json::json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "tie_word_embeddings": true,
        "baseten_modeling_overrides": {
            "attention": {"full_attention": if s.block_bidirectional { "block_bidirectional" } else { "causal" },
                          "sliding_attention": "causal"},
            "head_dim": 256, "n_slots": 256, "readout": "slot_lm"
        },
        "quantization_config": nvfp4_quantization_json(),
        "text_config": {
            "attention_bias": false, "attention_k_eq_v": true, "enable_moe_block": true,
            "final_logit_softcapping": 30.0, "global_head_dim": s.global_head_dim, "head_dim": s.head_dim,
            "hidden_activation": "gelu_pytorch_tanh", "hidden_size": h, "hidden_size_per_layer_input": 0,
            "intermediate_size": s.inter, "layer_types": layer_types, "moe_intermediate_size": s.moe_inter,
            "num_attention_heads": s.heads, "num_experts": s.experts, "num_global_key_value_heads": s.global_kv_heads,
            "num_hidden_layers": s.full.len(), "num_key_value_heads": s.kv_heads, "num_kv_shared_layers": 0,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": s.window, "tie_word_embeddings": true, "top_k_experts": s.top_k,
            "use_bidirectional_attention": "vision", "use_double_wide_mlp": false, "vocab_size": s.vocab
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    Ok(())
}
