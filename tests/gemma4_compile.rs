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
        ("attn sliding", ak, "attn_kernels", "g4_attn", vec![16, 32, 256, 2, 32, 16, 8, 2, 3, 256], vec![]),
        ("attn full", ak, "attn_kernels", "g4_attn", vec![4, 32, 512, 8, 32, 16, 2, 2, 3, 256], vec![]),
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
