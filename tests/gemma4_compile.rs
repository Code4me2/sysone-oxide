//! Compile-only check of the Gemma 4 kernels (G0; no GPU needed): every kernel of `sysone::kernels::gemma4` goes
//! through the cuTile compiler (`cutile::compile_api::KernelCompiler`) to Tile IR for sm_121, with the generics the
//! engine launches for groundhog-1 and for the tiny test model. A compiler error or panic names the kernel.
//!
//! Run: `cargo test --release --test gemma4_compile -- --nocapture`

use cutile::compile_api::KernelCompiler;
use sysone::kernels::gemma4::{attn_kernels, head_kernels, kernels};

type AstFn = fn() -> cutile::cutile_compiler::ast::Module;

fn compile(ast: AstFn, module: &str, f: &str, generics: &[usize], strides: &[(&str, &[i32])]) -> Result<(), String> {
    let g: Vec<String> = generics.iter().map(|x| x.to_string()).collect();
    let (module, f) = (module.to_string(), f.to_string());
    let strides: Vec<(String, Vec<i32>)> = strides.iter().map(|(n, s)| (n.to_string(), s.to_vec())).collect();
    let h = std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            let st: Vec<(&str, &[i32])> = strides.iter().map(|(n, s)| (n.as_str(), s.as_slice())).collect();
            KernelCompiler::new(ast, &module, &f).generics(g).strides(&st).target("sm_121").compile().map(|_| ())
                .map_err(|e| format!("{e:?}"))
        })
        .unwrap();
    h.join().map_err(|e| {
        e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default().chars().take(400).collect::<String>()
    })?
}

#[test]
fn every_gemma4_kernel_compiles_for_sm121() {
    let k: AstFn = kernels::__module_ast_self;
    let hk: AstFn = head_kernels::__module_ast_self;
    let ak: AstFn = attn_kernels::__module_ast_self;
    let m2: &[i32] = &[-1, 1];
    let v1: &[i32] = &[1];
    let cases: Vec<(&str, AstFn, &str, &str, Vec<usize>, Vec<(&str, &[i32])>)> = vec![
        ("rms_norm w", k, "kernels", "g4_rms_norm", vec![4096, 1], vec![("out", m2), ("x", m2), ("w", v1)]),
        ("rms_norm", k, "kernels", "g4_rms_norm", vec![4096, 0], vec![("out", m2), ("x", m2), ("w", v1)]),
        ("add_norm", k, "kernels", "g4_add_norm", vec![4096], vec![("r", m2), ("x", m2), ("w", v1)]),
        ("ffn_out", k, "kernels", "g4_ffn_out", vec![4096],
         vec![("r", m2), ("a", m2), ("b", m2), ("w1", v1), ("w2", v1), ("w", v1)]),
        ("router_norm", k, "kernels", "g4_router_norm", vec![4096], vec![("out", m2), ("x", m2), ("scale", v1)]),
        ("post_attn", k, "kernels", "g4_post_attn", vec![4096, 2048, 256],
         vec![("r", m2), ("o", m2), ("w_post", v1), ("q", m2), ("s", m2), ("w_ff", v1), ("rn", m2), ("rscale", v1),
              ("xe", m2), ("w_ff2", v1)]),
        ("ffn_out_norm", k, "kernels", "g4_ffn_out_norm", vec![4096],
         vec![("r", m2), ("a", m2), ("b", m2), ("w1", v1), ("w2", v1), ("w", v1), ("hn", m2), ("w_next", v1)]),
        ("router_topk", k, "kernels", "g4_router_topk", vec![128, 8],
         vec![("idx", m2), ("wout", m2), ("logits", m2), ("pes", v1)]),
        ("router_topk tiny", k, "kernels", "g4_router_topk", vec![16, 4],
         vec![("idx", m2), ("wout", m2), ("logits", m2), ("pes", v1)]),
        ("rms_norm_nvfp4", k, "kernels", "g4_rms_norm_nvfp4", vec![4096, 2048, 256],
         vec![("q", m2), ("s", m2), ("x", m2), ("w", v1)]),
        ("gelu_mul_nvfp4", k, "kernels", "g4_gelu_mul_nvfp4", vec![64, 32, 4, 1],
         vec![("q", m2), ("s", m2), ("gu", m2), ("igs_row", v1)]),
        ("gather_quant", k, "kernels", "g4_gather_quant", vec![4096, 2048, 256],
         vec![("q", m2), ("s", m2), ("x", m2), ("perm", v1), ("igs_row", v1)]),
        ("moe_combine", k, "kernels", "g4_moe_combine", vec![4096, 8], vec![("out", m2), ("y", m2), ("inv", v1), ("w", v1)]),
        ("gather_rows", k, "kernels", "g4_gather_rows", vec![4096], vec![("out", m2), ("src", m2), ("idx", v1)]),
        ("scale_rows", k, "kernels", "g4_scale_rows", vec![4096], vec![("out", m2), ("x", m2)]),
        ("embed_scale", k, "kernels", "g4_embed_scale", vec![4096], vec![("out", m2), ("table", m2), ("ids", v1)]),
        ("softcap", k, "kernels", "g4_softcap", vec![256], vec![("out", m2), ("x", m2)]),
        ("head_norm_rope q", hk, "head_kernels", "g4_head_norm_rope", vec![16, 512, 256, 1, 1],
         vec![("w", v1), ("pos", v1), ("inv_freq", v1)]),
        ("head_norm v", hk, "head_kernels", "g4_head_norm_rope", vec![2, 512, 256, 0, 0],
         vec![("w", v1), ("pos", v1), ("inv_freq", v1)]),
        ("attn sliding", ak, "attn_kernels", "g4_attn", vec![16, 32, 256, 2, 32, 16, 8, 2, 1, 256], vec![]),
        ("attn full", ak, "attn_kernels", "g4_attn", vec![4, 32, 512, 8, 32, 16, 2, 2, 1, 256], vec![]),
        ("attn1 sliding 64", ak, "attn_kernels", "g4_attn1", vec![32, 64, 256, 2, 64, 16, 8, 2, 256], vec![]),
        ("attn1 sliding 128", ak, "attn_kernels", "g4_attn1", vec![32, 128, 256, 2, 64, 16, 8, 2, 256], vec![]),
        ("attn1 full", ak, "attn_kernels", "g4_attn1", vec![8, 128, 512, 8, 64, 16, 2, 2, 256], vec![]),
        ("attn1 tiny", ak, "attn_kernels", "g4_attn1", vec![16, 128, 512, 4, 64, 4, 1, 2, 256], vec![]),
    ];
    let mut failed = Vec::new();
    for (name, ast, module, f, g, st) in cases {
        match compile(ast, module, f, &g, &st) {
            Ok(()) => println!("{name}: ok"),
            Err(e) => {
                println!("{name}: FAILED: {e}");
                failed.push(name);
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// G1's grouped MoE kernels (`sysone::kernels::gemma4::moe`) at groundhog-1's shapes (128 experts, top-8, H 2816,
/// I 704, grouped tiles of 128 rows) and the tiny test model's (16 experts, top-4).
#[test]
fn every_moe_kernel_compiles_for_sm121() {
    use sysone::kernels::gemma4::moe::moe_kernels;
    let m: AstFn = moe_kernels::__module_ast_self;
    let m2: &[i32] = &[-1, 1];
    let v1: &[i32] = &[1];
    let cases: Vec<(&str, &str, Vec<usize>, Vec<(&str, &[i32])>)> = vec![
        ("fill_i32", "g4_fill_i32", vec![1024], vec![("out", v1)]),
        ("rank", "g4_moe_rank", vec![1024], vec![("rank", v1), ("idx", v1), ("counts", v1), ("header", v1)]),
        ("chunk_header", "g4_moe_chunk_header", vec![], vec![("out", v1), ("header", v1)]),
        ("offsets", "g4_moe_offsets", vec![128, 128],
         vec![("off", v1), ("cnt", v1), ("ntiles", v1), ("tile_expert", v1), ("counts", v1)]),
        ("offsets tiny", "g4_moe_offsets", vec![16, 128],
         vec![("off", v1), ("cnt", v1), ("ntiles", v1), ("tile_expert", v1), ("counts", v1)]),
        ("scatter", "g4_moe_scatter", vec![1024],
         vec![("inv", v1), ("perm", v1), ("idx", v1), ("rank", v1), ("off", v1), ("header", v1)]),
        ("gather_quant", "g4_moe_gather_quant", vec![4096, 2048, 256, 128],
         vec![("q", m2), ("s", m2), ("x", m2), ("perm", v1), ("tile_expert", v1), ("off", v1), ("cnt", v1), ("igs", v1), ("ntiles", v1)]),
        ("gemm_fp4 gate/up", "g4_moe_gemm_fp4", vec![128, 64, 128, 64, 8],
         vec![("z", m2), ("x", m2), ("w", m2), ("x_scales", m2), ("w_scales", m2), ("tile_expert", v1), ("ntiles", v1),
              ("alpha_lo", v1), ("alpha_hi", v1)]),
        ("gemm_fp4 down", "g4_moe_gemm_fp4", vec![128, 128, 64, 32, 4],
         vec![("z", m2), ("x", m2), ("w", m2), ("x_scales", m2), ("w_scales", m2), ("tile_expert", v1), ("ntiles", v1),
              ("alpha_lo", v1), ("alpha_hi", v1)]),
        ("gemm_bf16 gather", "g4_moe_gemm_bf16", vec![128, 128, 64, 1],
         vec![("z", m2), ("x", m2), ("w", m2), ("perm", v1), ("off", v1), ("cnt", v1), ("tile_expert", v1), ("ntiles", v1)]),
        ("gemm_bf16 grouped", "g4_moe_gemm_bf16", vec![128, 128, 64, 0],
         vec![("z", m2), ("x", m2), ("w", m2), ("perm", v1), ("off", v1), ("cnt", v1), ("tile_expert", v1), ("ntiles", v1)]),
        ("gather_q", "g4_moe_gather_q", vec![2048, 256, 128],
         vec![("q", m2), ("s", m2), ("tq", m2), ("ts", m2), ("perm", v1), ("tile_expert", v1), ("off", v1), ("cnt", v1),
              ("ntiles", v1)]),
        ("gemm_qdq gate/up", "g4_moe_gemm_qdq", vec![128, 64, 128, 64, 8],
         vec![("z", m2), ("x", m2), ("w", m2), ("x_scales", m2), ("w_scales", m2), ("tile_expert", v1), ("ntiles", v1),
              ("x_gs", v1), ("w_gs_lo", v1), ("w_gs_hi", v1)]),
        ("gemm_qdq down", "g4_moe_gemm_qdq", vec![128, 128, 64, 32, 4],
         vec![("z", m2), ("x", m2), ("w", m2), ("x_scales", m2), ("w_scales", m2), ("tile_expert", v1), ("ntiles", v1),
              ("x_gs", v1), ("w_gs_lo", v1), ("w_gs_hi", v1)]),
        ("gelu_quant", "g4_moe_gelu_quant", vec![16, 64, 32, 4, 128, 0],
         vec![("q", m2), ("s", m2), ("dq", m2), ("gu", m2), ("tile_expert", v1), ("igs", v1), ("ntiles", v1)]),
        ("gelu_quant dq", "g4_moe_gelu_quant", vec![16, 64, 32, 4, 128, 1],
         vec![("q", m2), ("s", m2), ("dq", m2), ("gu", m2), ("tile_expert", v1), ("igs", v1), ("ntiles", v1)]),
        ("quant_rows", "g4_quant_rows", vec![16, 256, 128, 16, 0], vec![("q", m2), ("s", m2), ("dq", m2), ("x", m2)]),
        ("quant_rows dq", "g4_quant_rows", vec![16, 256, 128, 16, 1], vec![("q", m2), ("s", m2), ("dq", m2), ("x", m2)]),
        ("gather_bf16", "g4_moe_gather_bf16", vec![4096, 128],
         vec![("out", m2), ("x", m2), ("perm", v1), ("tile_expert", v1), ("off", v1), ("cnt", v1), ("ntiles", v1)]),
        ("gelu_quant_rows", "g4_gelu_quant_rows", vec![16, 64, 32, 4], vec![("q", m2), ("s", m2), ("gu", m2)]),
        ("combine", "g4_moe_combine", vec![4096, 8], vec![("out", m2), ("y", m2), ("inv", v1), ("w", v1), ("header", v1)]),
    ];
    let mut failed = Vec::new();
    for (name, f, g, st) in cases {
        match compile(m, "moe_kernels", f, &g, &st) {
            Ok(()) => println!("{name}: ok"),
            Err(e) => {
                println!("{name}: FAILED: {e}");
                failed.push(name);
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
