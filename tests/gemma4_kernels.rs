//! GPU tests of the Gemma 4 kernels (G0, `sysone::kernels::gemma4`) against the CPU reference ops of
//! `sysone::engine::gemma4::cpu_ref` (written from transformers 5.17 `modeling_gemma4.py` and compressed-tensors, not
//! from the kernels).
//!
//! Elementwise kernels must agree within one bf16 ulp on every output (the only expected differences are the order
//! of the fp32 sum of squares and `rsqrt` vs the reference's `pow(·, -0.5)`, which move a few roundings by one ulp);
//! the fraction of outputs off by one ulp is printed and bounded. NVFP4 outputs are compared byte for byte where the
//! bf16 input row of the quantizer agrees. Attention is compared against the CPU reference (SDPA block numerics) with the masks built from
//! the packed tree directly (not from the work list).
//!
//! Run: `scripts/gpu.sh cargo test --release --test gemma4_kernels -- --nocapture --test-threads 1`

use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::half::bf16;
use cutile::prelude::*;
use sysone::contract::DecisionBatch;
use sysone::engine::gemma4::config::rope_inv_freq;
use sysone::engine::gemma4::cpu_ref::{self as cr, HostLinear, Layout, Mask, bf};
use sysone::kernels::gemma4::{self as gk, G4Attn1Tiles, G4AttnArgs, G4AttnPlan, G4AttnTiles, G4Mask};
use sysone::kernels::nvfp4::{self, RawAlpha};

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
    /// bf16 values, rows with scales 2^-4 .. 2^4.
    fn rows(&mut self, t: usize, n: usize, std: f32) -> Vec<f32> {
        (0..t * n).map(|i| bf(self.normal() * std * 2f32.powi(((i / n) % 9) as i32 - 4))).collect()
    }
    fn vals(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| bf(lo + (hi - lo) * self.unit() as f32)).collect()
    }
}

fn stream() -> Arc<cuda_core::Stream> {
    static STREAM: std::sync::OnceLock<Arc<cuda_core::Stream>> = std::sync::OnceLock::new();
    STREAM.get_or_init(|| Context::new(0).unwrap().new_stream().unwrap()).clone()
}

type T<E> = Arc<Tensor<E>>;

fn up_bf(v: &[f32], shape: &[usize]) -> T<bf16> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    Arc::new(api::copy_host_vec_to_device(&Arc::new(b)).reshape(shape).sync_on(&stream()).unwrap())
}
fn up<E: DType>(v: Vec<E>, shape: &[usize]) -> T<E> {
    Arc::new(api::copy_host_vec_to_device(&Arc::new(v)).reshape(shape).sync_on(&stream()).unwrap())
}
fn zeros<E: DType + cuda_core::DeviceCopy>(shape: &[usize]) -> T<E> {
    Arc::new(api::zeros::<E>(shape).sync_on(&stream()).unwrap())
}
fn host_bf(t: &T<bf16>) -> Vec<f32> {
    t.to_host_vec().sync_on(&stream()).unwrap().iter().map(|x| x.to_f32()).collect()
}
fn host<E: DType + Copy>(t: &T<E>) -> Vec<E> {
    t.to_host_vec().sync_on(&stream()).unwrap().to_vec()
}

/// Distance in bf16 ulps (as ordered integers).
fn ulps(a: f32, b: f32) -> u32 {
    let o = |x: f32| {
        let u = bf16::from_f32(x).to_bits() as i32;
        if u & 0x8000 != 0 { -(u & 0x7fff) } else { u }
    };
    (o(a) - o(b)).unsigned_abs()
}

/// `(max ulps, fraction of outputs off by >= 1 ulp)`.
fn compare(name: &str, got: &[f32], want: &[f32]) -> (u32, f64) {
    assert_eq!(got.len(), want.len(), "{name}");
    let mut mx = 0;
    let mut off = 0usize;
    for (a, b) in got.iter().zip(want) {
        assert!(a.is_finite(), "{name}: non-finite output");
        let u = ulps(*a, *b);
        mx = mx.max(u);
        off += (u > 0) as usize;
    }
    let frac = off as f64 / got.len() as f64;
    println!("{name}: {} outputs, max {mx} bf16 ulp, {:.4}% differ", got.len(), 100.0 * frac);
    (mx, frac)
}

const EPS: f32 = 1e-6;

/// Outputs off by more than one bf16 ulp plus `floor` times the largest |reference| of their row (`row` outputs per
/// row): an absolute floor for outputs that are small by cancellation (attention, GEMMs).
fn violations(name: &str, got: &[f32], want: &[f32], row: usize, floor: f32) -> usize {
    let mut bad = 0;
    let mut worst = (0f32, 0f32, 0f32);
    for (g, w) in got.chunks(row).zip(want.chunks(row)) {
        let m = w.iter().fold(0f32, |a, b| a.max(b.abs()));
        for (a, b) in g.iter().zip(w) {
            let ulp = (bf16::from_f32(b.abs()).to_f32() * 2f32.powi(-7)).max(f32::MIN_POSITIVE);
            let err = (a - b).abs();
            if !(err <= ulp + floor * m) {
                bad += 1;
            }
            if err / m.max(1e-30) > worst.0 {
                worst = (err / m.max(1e-30), *a, *b);
            }
        }
    }
    println!("{name}: {bad} outputs over 1 ulp + {floor:e}·rowmax; worst error / rowmax {:.2e} (got {}, want {})",
             worst.0, worst.1, worst.2);
    bad
}

#[test]
fn norms_scale_gather_softcap_match_cpu() {
    let s = stream();
    let mut rng = Rng(7);
    for &(t, n) in &[(37usize, 2816usize), (5, 256)] {
        let x = rng.rows(t, n, 1.0);
        let r0 = rng.rows(t, n, 4.0);
        let w = rng.vals(n, 0.2, 3.0);
        let (xd, wd) = (up_bf(&x, &[t, n]), up_bf(&w, &[n]));
        // rms_norm weighted / unweighted.
        for weighted in [true, false] {
            let o = zeros::<bf16>(&[t, n]);
            gk::rms_norm(&o, &xd, &wd, weighted, t, EPS).unwrap().sync_on(&s).unwrap();
            let want = cr::rms_norm(&x, n, weighted.then_some(&w[..]), EPS);
            let (mx, f) = compare(&format!("rms_norm[{n}] w={weighted}"), &host_bf(&o), &want);
            assert!(mx <= 1 && f < 0.01);
        }
        // add_norm.
        let r = up_bf(&r0, &[t, n]);
        gk::add_norm(&r, &xd, &wd, t, EPS).unwrap().sync_on(&s).unwrap();
        let nx = cr::rms_norm(&x, n, Some(&w), EPS);
        let want: Vec<f32> = r0.iter().zip(&nx).map(|(a, b)| bf(a + b)).collect();
        let (mx, f) = compare(&format!("add_norm[{n}]"), &host_bf(&r), &want);
        assert!(mx <= 1 && f < 0.01);
        // ffn_out.
        let (a, b) = (rng.rows(t, n, 2.0), rng.rows(t, n, 0.5));
        let (w1, w2) = (rng.vals(n, 0.2, 2.0), rng.vals(n, 0.2, 2.0));
        let ls = bf(0.6953125);
        let r = up_bf(&r0, &[t, n]);
        gk::ffn_out(&r, &up_bf(&a, &[t, n]), &up_bf(&b, &[t, n]), &up_bf(&w1, &[n]), &up_bf(&w2, &[n]), &wd, ls, t, EPS)
            .unwrap()
            .sync_on(&s)
            .unwrap();
        let mut want = vec![0f32; t * n];
        for row in 0..t {
            let h1 = cr::rms_norm_row(&a[row * n..(row + 1) * n], Some(&w1), EPS);
            let h2 = cr::rms_norm_row(&b[row * n..(row + 1) * n], Some(&w2), EPS);
            let m: Vec<f32> = h1.iter().zip(&h2).map(|(p, q)| bf(p + q)).collect();
            let y = cr::rms_norm_row(&m, Some(&w), EPS);
            for c in 0..n {
                want[row * n + c] = bf(bf(r0[row * n + c] + y[c]) * ls);
            }
        }
        let (mx, f) = compare(&format!("ffn_out[{n}]"), &host_bf(&r), &want);
        assert!(mx <= 2 && f < 0.02);
        // router_norm.
        let sc = rng.vals(n, 20.0, 40.0);
        let root = (n as f64).powf(-0.5) as f32;
        let o = zeros::<bf16>(&[t, n]);
        gk::router_norm(&o, &xd, &up_bf(&sc, &[n]), root, t, EPS).unwrap().sync_on(&s).unwrap();
        let mut want = Vec::new();
        for row in 0..t {
            let nr = cr::rms_norm_row(&x[row * n..(row + 1) * n], None, EPS);
            want.extend(nr.iter().zip(&sc).map(|(a, b)| bf(bf(a * b) * root)));
        }
        let (mx, f) = compare(&format!("router_norm[{n}]"), &host_bf(&o), &want);
        assert!(mx <= 1 && f < 0.01);
        // scale_rows (exact).
        let o = zeros::<bf16>(&[t, n]);
        gk::scale_rows(&o, &xd, 53.0, t).unwrap().sync_on(&s).unwrap();
        let want: Vec<f32> = x.iter().map(|v| bf(v * 53.0)).collect();
        assert_eq!(compare(&format!("scale_rows[{n}]"), &host_bf(&o), &want).0, 0);
        // gather_rows (exact).
        let idx: Vec<i32> = vec![3, 0, (t - 1) as i32, 1];
        let o = zeros::<bf16>(&[idx.len(), n]);
        gk::gather_rows(&o, &xd, &up(idx.clone(), &[idx.len()]), idx.len()).unwrap().sync_on(&s).unwrap();
        let want: Vec<f32> = idx.iter().flat_map(|&i| x[i as usize * n..(i as usize + 1) * n].to_vec()).collect();
        assert_eq!(host_bf(&o), want);
    }
    // softcap (f32).
    let (q, n) = (9usize, 200usize);
    let x: Vec<f32> = (0..q * n).map(|_| rng.normal() * 40.0).collect();
    let o = zeros::<f32>(&[q, n]);
    gk::softcap(&o, &up(x.clone(), &[q, n]), 30.0, q).unwrap().sync_on(&s).unwrap();
    let got = host(&o);
    let mx = got.iter().zip(&x).map(|(g, v)| ((g - (v / 30.0).tanh() * 30.0) / 30.0).abs()).fold(0f32, f32::max);
    println!("softcap: max |err| / 30 = {mx:e}");
    assert!(mx < 4e-7);
}

/// The fused norm kernels (G2) against the separate ones they replace: bit-identical outputs (G1's numerics are
/// kept exactly, so the default mode's results do not move).
#[test]
fn fused_norms_equal_separate_kernels() {
    let s = stream();
    let mut rng = Rng(43);
    for &(t, n) in &[(300usize, 2816usize), (37, 256)] {
        let o_in = rng.rows(t, n, 3.0);
        let r0 = rng.rows(t, n, 4.0);
        let (wp, wf, wf2, sc) = (rng.vals(n, 0.2, 3.0), rng.vals(n, 0.2, 3.0), rng.vals(n, 0.2, 3.0), rng.vals(n, 20.0, 40.0));
        let (igs, root) = (63.0f32, (n as f64).powf(-0.5) as f32);
        let (od, wpd, wfd, wf2d, scd) = (up_bf(&o_in, &[t, n]), up_bf(&wp, &[n]), up_bf(&wf, &[n]), up_bf(&wf2, &[n]),
                                         up_bf(&sc, &[n]));
        // Separate: add_norm, rms_norm_nvfp4, router_norm, rms_norm.
        let r_a = up_bf(&r0, &[t, n]);
        gk::add_norm(&r_a, &od, &wpd, t, EPS).unwrap().sync_on(&s).unwrap();
        let (q_a, s_a) = (zeros::<f4e2m1fnx2>(&[t, n / 2]), zeros::<f8e4m3fn>(&[t, n / 16]));
        gk::rms_norm_nvfp4(&q_a, &s_a, &r_a, &wfd, igs, t, EPS).unwrap().sync_on(&s).unwrap();
        let rn_a = zeros::<bf16>(&[t, n]);
        gk::router_norm(&rn_a, &r_a, &scd, root, t, EPS).unwrap().sync_on(&s).unwrap();
        let xe_a = zeros::<bf16>(&[t, n]);
        gk::rms_norm(&xe_a, &r_a, &wf2d, true, t, EPS).unwrap().sync_on(&s).unwrap();
        // Fused.
        let r_b = up_bf(&r0, &[t, n]);
        let (q_b, s_b) = (zeros::<f4e2m1fnx2>(&[t, n / 2]), zeros::<f8e4m3fn>(&[t, n / 16]));
        let (rn_b, xe_b) = (zeros::<bf16>(&[t, n]), zeros::<bf16>(&[t, n]));
        gk::post_attn(&r_b, &od, &wpd, &q_b, &s_b, &wfd, igs, &rn_b, &scd, root, &xe_b, &wf2d, t, EPS)
            .unwrap()
            .sync_on(&s)
            .unwrap();
        let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(host_bf(&r_a)), bits(host_bf(&r_b)), "post_attn residual [{n}]");
        let raw = |q: &T<f4e2m1fnx2>| -> Vec<u8> {
            let v = host(q);
            // SAFETY: f4e2m1fnx2 is one byte.
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()).to_vec() }
        };
        let raw8 = |q: &T<f8e4m3fn>| -> Vec<u8> {
            let v = host(q);
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()).to_vec() }
        };
        assert_eq!(raw(&q_a), raw(&q_b), "post_attn NVFP4 values [{n}]");
        assert_eq!(raw8(&s_a), raw8(&s_b), "post_attn NVFP4 scales [{n}]");
        assert_eq!(bits(host_bf(&rn_a)), bits(host_bf(&rn_b)), "post_attn router input [{n}]");
        assert_eq!(bits(host_bf(&xe_a)), bits(host_bf(&xe_b)), "post_attn experts' input [{n}]");
        // ffn_out + rms_norm vs ffn_out_norm.
        let (a, b) = (rng.rows(t, n, 2.0), rng.rows(t, n, 0.5));
        let (w1, w2, wn) = (rng.vals(n, 0.2, 2.0), rng.vals(n, 0.2, 2.0), rng.vals(n, 0.2, 2.0));
        let (ad, bd, w1d, w2d, wnd) = (up_bf(&a, &[t, n]), up_bf(&b, &[t, n]), up_bf(&w1, &[n]), up_bf(&w2, &[n]),
                                       up_bf(&wn, &[n]));
        let ls = bf(0.6953125);
        let r_a = up_bf(&r0, &[t, n]);
        gk::ffn_out(&r_a, &ad, &bd, &w1d, &w2d, &wpd, ls, t, EPS).unwrap().sync_on(&s).unwrap();
        let hn_a = zeros::<bf16>(&[t, n]);
        gk::rms_norm(&hn_a, &r_a, &wnd, true, t, EPS).unwrap().sync_on(&s).unwrap();
        let r_b = up_bf(&r0, &[t, n]);
        let hn_b = zeros::<bf16>(&[t, n]);
        gk::ffn_out_norm(&r_b, &ad, &bd, &w1d, &w2d, &wpd, ls, &hn_b, &wnd, t, EPS).unwrap().sync_on(&s).unwrap();
        assert_eq!(bits(host_bf(&r_a)), bits(host_bf(&r_b)), "ffn_out_norm residual [{n}]");
        assert_eq!(bits(host_bf(&hn_a)), bits(host_bf(&hn_b)), "ffn_out_norm next input norm [{n}]");
        println!("fused norms [{t} x {n}]: bit-identical to the separate kernels");
    }
}

/// Unpack NVFP4 bytes into nibbles.
fn nibbles(p: &[u8]) -> Vec<u8> {
    p.iter().flat_map(|b| [b & 0xf, b >> 4]).collect()
}

#[test]
fn quantizing_kernels_match_cpu() {
    let s = stream();
    let mut rng = Rng(11);
    // rms_norm_nvfp4 (N = 2816: the padded tile quantizes zero groups that are never stored).
    for &(t, n) in &[(23usize, 2816usize), (4, 256)] {
        let x = rng.rows(t, n, 1.0);
        let w = rng.vals(n, 0.5, 4.0);
        let igs = 376.0f32;
        let (q, sc) = (zeros::<f4e2m1fnx2>(&[t, n / 2]), zeros::<f8e4m3fn>(&[t, n / 16]));
        gk::rms_norm_nvfp4(&q, &sc, &up_bf(&x, &[t, n]), &up_bf(&w, &[n]), igs, t, EPS).unwrap().sync_on(&s).unwrap();
        let (gq, gs): (Vec<u8>, Vec<u8>) = (host(&q).iter().map(|b| b.to_bits()).collect(), host(&sc).iter().map(|b| b.0).collect());
        let (mut rows_eq, mut bad) = (0, 0);
        for r in 0..t {
            let y = cr::rms_norm_row(&x[r * n..(r + 1) * n], Some(&w), EPS);
            let (p, sb, _) = cr::quantize_row(&y, igs);
            if gq[r * n / 2..(r + 1) * n / 2] == p[..] && gs[r * n / 16..(r + 1) * n / 16] == sb[..] {
                rows_eq += 1;
            } else {
                // Allowed only where the normed bf16 row itself differs (1-ulp norm differences).
                let gn = nibbles(&gq[r * n / 2..(r + 1) * n / 2]);
                bad += gn.iter().zip(nibbles(&p)).filter(|(a, b)| **a != *b).count();
            }
        }
        println!("rms_norm_nvfp4[{n}]: {rows_eq}/{t} rows byte-identical, {bad} differing values elsewhere");
        assert!(rows_eq * 10 >= t * 8 && bad <= t * n / 500);
    }
    // gelu_mul_nvfp4 with one scale and with a scale per row.
    for &(t, i) in &[(19usize, 2112usize), (33, 704)] {
        let gu = rng.rows(t, 2 * i, 1.5);
        let igs_row: Vec<f32> = (0..t).map(|r| 100.0 + 37.0 * r as f32).collect();
        for per_row in [false, true] {
            let (q, sc) = (zeros::<f4e2m1fnx2>(&[t, i / 2]), zeros::<f8e4m3fn>(&[t, i / 16]));
            gk::gelu_mul_nvfp4(&q, &sc, &up_bf(&gu, &[t, 2 * i]), &up(igs_row.clone(), &[t]), per_row, 812.0, t)
                .unwrap()
                .sync_on(&s)
                .unwrap();
            let act = cr::gelu_mul(&gu, i);
            let (gq, gs): (Vec<u8>, Vec<u8>) =
                (host(&q).iter().map(|b| b.to_bits()).collect(), host(&sc).iter().map(|b| b.0).collect());
            let mut diff = 0;
            for r in 0..t {
                let igs = if per_row { igs_row[r] } else { 812.0 };
                let (p, sb, _) = cr::quantize_row(&act[r * i..(r + 1) * i], igs);
                diff += nibbles(&gq[r * i / 2..(r + 1) * i / 2]).iter().zip(nibbles(&p)).filter(|(a, b)| **a != *b).count();
                diff += gs[r * i / 16..(r + 1) * i / 16].iter().zip(&sb).filter(|(a, b)| a != b).count();
            }
            println!("gelu_mul_nvfp4[{i}] per_row={per_row}: {diff} of {} values/scales differ", t * i + t * i / 16);
            // tanh in the kernel vs Rust's libm tanh: rare 1-ulp differences of the bf16 gelu.
            assert!(diff * 2000 <= t * i, "{diff}");
        }
    }
    // gather_quant: rows gathered by a permutation, each with its own scale.
    let (t, n, rows) = (11usize, 2816usize, 29usize);
    let x = rng.rows(t, n, 1.0);
    let perm: Vec<i32> = (0..rows).map(|r| ((r * 7) % t) as i32).collect();
    let igs: Vec<f32> = (0..rows).map(|r| 50.0 + 13.0 * r as f32).collect();
    let (q, sc) = (zeros::<f4e2m1fnx2>(&[rows, n / 2]), zeros::<f8e4m3fn>(&[rows, n / 16]));
    gk::gather_quant(&q, &sc, &up_bf(&x, &[t, n]), &up(perm.clone(), &[rows]), &up(igs.clone(), &[rows]), rows)
        .unwrap()
        .sync_on(&s)
        .unwrap();
    let (gq, gs): (Vec<u8>, Vec<u8>) = (host(&q).iter().map(|b| b.to_bits()).collect(), host(&sc).iter().map(|b| b.0).collect());
    for r in 0..rows {
        let src = perm[r] as usize;
        let (p, sb, _) = cr::quantize_row(&x[src * n..(src + 1) * n], igs[r]);
        assert_eq!(gq[r * n / 2..(r + 1) * n / 2], p[..], "gather_quant row {r}");
        assert_eq!(gs[r * n / 16..(r + 1) * n / 16], sb[..], "gather_quant scales row {r}");
    }
    println!("gather_quant: {rows} rows byte-identical to the CPU port");
}

#[test]
fn router_topk_and_moe_combine_match_cpu() {
    let s = stream();
    let mut rng = Rng(5);
    let (t, e, k) = (300usize, 128usize, 8usize);
    // bf16 logits with many exact ties (coarse values) to exercise the tie rule.
    let logits: Vec<f32> = (0..t * e).map(|i| if i % 3 == 0 { bf((rng.normal() * 2.0 * 4.0).round() / 4.0) } else { bf(rng.normal() * 2.0) }).collect();
    let pes = rng.vals(e, 0.9, 1.1);
    let (idx, w) = (zeros::<i32>(&[t, k]), zeros::<f32>(&[t, k]));
    gk::router_topk(&idx, &w, &up_bf(&logits, &[t, e]), &up_bf(&pes, &[e]), k, t).unwrap().sync_on(&s).unwrap();
    let (gi, gw) = (host(&idx), host(&w));
    let mut idx_diff = 0;
    let mut wmax = 0f32;
    for r in 0..t {
        let (ci, cw) = cr::route(&logits[r * e..(r + 1) * e], k, &pes);
        for j in 0..k {
            if gi[r * k + j] as usize != ci[j] {
                idx_diff += 1;
            }
            wmax = wmax.max((gw[r * k + j] - cw[j]).abs() / cw[j].abs().max(1e-6));
        }
    }
    println!("router_topk: {idx_diff} of {} indices differ, max relative weight difference {wmax:e}", t * k);
    assert_eq!(idx_diff, 0);
    assert!(wmax < 1e-5);
    // moe_combine.
    let (n, rows) = (2816usize, t * k);
    let y = rng.rows(rows, n, 1.0);
    let inv: Vec<i32> = (0..rows).map(|i| ((i * 17) % rows) as i32).collect();
    let o = zeros::<bf16>(&[t, n]);
    gk::moe_combine(&o, &up_bf(&y, &[rows, n]), &up(inv.clone(), &[rows]), &up(gw.clone(), &[rows]), k, t)
        .unwrap()
        .sync_on(&s)
        .unwrap();
    let mut want = vec![0f32; t * n];
    for r in 0..t {
        for c in 0..n {
            let mut acc = 0f32;
            for j in 0..k {
                acc += y[inv[r * k + j] as usize * n + c] * gw[r * k + j];
            }
            want[r * n + c] = bf(acc);
        }
    }
    let (mx, _) = compare("moe_combine", &host_bf(&o), &want);
    assert!(mx <= 1);
}

#[test]
fn head_norm_rope_matches_cpu() {
    let s = stream();
    let mut rng = Rng(3);
    let t = 13usize;
    let pos: Vec<i32> = (0..t as i32).map(|i| i * 97 + 3).collect();
    // (heads, head_dim, theta, rotated pairs, weighted, rope, row stride extra)
    for &(h, d, theta, rot, weighted, rope, extra) in &[
        (16usize, 256usize, 1e4f64, 128usize, true, true, 0usize),
        (8, 256, 1e4, 128, true, true, 2048),
        (8, 256, 1e4, 128, false, false, 2048),
        (16, 512, 1e6, 64, true, true, 0),
        (2, 512, 1e6, 64, false, false, 0),
    ] {
        let c = h * d;
        let stride = c + extra;
        let x = rng.rows(t, stride, 1.0);
        let w = rng.vals(d, 0.05, 1.5);
        let inv = rope_inv_freq(theta, d, rot);
        let o = zeros::<bf16>(&[t, c]);
        let xd = up_bf(&x, &[t, stride]);
        let (wd, pd, id) = (up_bf(&w, &[d]), up(pos.clone(), &[t]), up(inv.clone(), &[d / 2]));
        unsafe {
            gk::g4_head_norm_rope(o.device_pointer(), xd.device_pointer(), stride, t, h, d, &wd, weighted, rope, &pd, &id, EPS)
                .unwrap()
                .sync_on(&s)
                .unwrap()
        };
        let mut want = Vec::new();
        for r in 0..t {
            want.extend(cr::head_norm_rope(&x[r * stride..r * stride + c], h, d, weighted.then_some(&w[..]),
                                           rope.then_some((&inv[..], pos[r] as u32)), EPS));
        }
        let (mx, f) = compare(&format!("head_norm_rope h={h} d={d} w={weighted} rope={rope}"), &host_bf(&o), &want);
        assert!(mx <= 1 && f < 0.02);
    }
}

/// RoPE at long-context positions (G2): angles `pos · inv_freq` up to ~262k radians need an accurate range
/// reduction in `cos`/`sin` (the reference's fp32 `cosf`/`sinf`); the bf16-rounded cos/sin must match the CPU's.
#[test]
fn head_norm_rope_at_long_positions() {
    let s = stream();
    let mut rng = Rng(5);
    let pos: Vec<i32> = [0i32, 1, 1023, 1024, 4095, 32767, 65535, 65536, 100_003, 131_071, 131_072, 200_000, 262_143]
        .iter()
        .copied()
        .chain((0..51).map(|i| 1000 + i * 5113))
        .collect();
    let t = pos.len();
    for &(h, d, theta, rot) in &[(16usize, 256usize, 1e4f64, 128usize), (16, 512, 1e6, 64)] {
        let c = h * d;
        let x = rng.rows(t, c, 1.0);
        let w = rng.vals(d, 0.05, 1.5);
        let inv = rope_inv_freq(theta, d, rot);
        let o = zeros::<bf16>(&[t, c]);
        let xd = up_bf(&x, &[t, c]);
        let (wd, pd, id) = (up_bf(&w, &[d]), up(pos.clone(), &[t]), up(inv.clone(), &[d / 2]));
        unsafe {
            gk::g4_head_norm_rope(o.device_pointer(), xd.device_pointer(), c, t, h, d, &wd, true, true, &pd, &id, EPS)
                .unwrap()
                .sync_on(&s)
                .unwrap()
        };
        let mut want = Vec::new();
        for r in 0..t {
            want.extend(cr::head_norm_rope(&x[r * c..(r + 1) * c], h, d, Some(&w[..]), Some((&inv[..], pos[r] as u32)), EPS));
        }
        let got = host_bf(&o);
        let (mx, f) = compare(&format!("head_norm_rope long positions h={h} d={d}"), &got, &want);
        // Per position: the worst ulp distance (a wrong range reduction shows at the large positions first).
        for r in 0..t {
            let w = (0..c).map(|j| ulps(got[r * c + j], want[r * c + j])).max().unwrap();
            if w > 1 {
                println!("  position {}: {w} ulp", pos[r]);
            }
        }
        // Measured: one output of 262,144 at 2 ulp (position 67,469; a bf16 cos/sin rounding tie), the rest <= 1; a
        // range-reduction error at large angles would move whole rows by many ulps.
        assert!(mx <= 2 && f < 1e-3, "max {mx} ulp, {f}");
    }
}

/// A packed tree with long prefixes (several sliding windows) and short suffixes.
fn tree() -> DecisionBatch {
    let mut b = DecisionBatch::default();
    b.push_request(&[1; 150], &[(&[2; 7], 2), (&[3; 40], 2), (&[4; 1], 2)]).unwrap();
    b.push_request(&[5; 9], &[(&[6; 33], 2)]).unwrap();
    b.push_request(&[7; 70], &[(&[8; 2], 2), (&[9; 5], 2)]).unwrap();
    b
}

#[test]
fn attention_matches_cpu_reference_for_every_mask() {
    let s = stream();
    let mut rng = Rng(19);
    let b = tree();
    let t = b.num_tokens();
    let lay = Layout::new(&b);
    for &(hq, hk, d, mask) in &[
        (16usize, 8usize, 256usize, G4Mask::Sliding(32)),
        (16, 8, 256, G4Mask::Sliding(1)),
        (16, 8, 256, G4Mask::Sliding(160)),
        // prefix 150 == W (masked, 128-key blocks; suffix keys from position 1) and prefix 70 == W - 1 (FlashAttention
        // blocks; the 150-token prefix's suffixes start at position 80)
        (16, 8, 256, G4Mask::Sliding(150)),
        (16, 8, 256, G4Mask::Sliding(71)),
        (16, 2, 512, G4Mask::BlockBidirectional),
        (16, 2, 512, G4Mask::Causal),
        (4, 2, 256, G4Mask::Sliding(24)),
        (4, 1, 512, G4Mask::BlockBidirectional),
    ] {
        // q, k normed-scale magnitudes (scale 1.0 attention on RMS-normed heads).
        let q: Vec<f32> = (0..t * hq * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let k: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let v: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal())).collect();
        let tiles = G4AttnTiles::for_head_dim(d, hq / hk);
        let mut plan = G4AttnPlan::new(&b.segments, tiles.bm, mask);
        let items = G4AttnPlan::max_items(t, b.segments.len(), tiles.bm);
        plan.pad_to(items);
        let (qd, kd, vd) = (up_bf(&q, &[t, hq * d]), up_bf(&k, &[t, hk * d]), up_bf(&v, &[t, hk * d]));
        let o = zeros::<bf16>(&[t, hq * d]);
        let work = up(plan.work.clone(), &[plan.work.len()]);
        let args = G4AttnArgs {
            out: o.device_pointer(),
            q: qd.device_pointer(),
            k: kd.device_pointer(),
            v: vd.device_pointer(),
            work: work.device_pointer(),
            num_items: items,
            heads: hq,
            kv_heads: hk,
            head_dim: d,
            scale: 1.0,
            causal: mask.causal(),
            window: mask.window(),
        };
        unsafe { gk::g4_attn(args, tiles).unwrap().sync_on(&s).unwrap() };
        let m = match mask {
            G4Mask::Sliding(w) => Mask::Sliding(w),
            G4Mask::BlockBidirectional => Mask::BlockBidirectional,
            G4Mask::Causal => Mask::Causal,
        };
        let want = cr::attention(&q, &k, &v, t, hq, hk, d, 1.0, &lay, m);
        let name = format!("g4_attn hq={hq} hk={hk} d={d} {mask:?}");
        let got = host_bf(&o);
        let (_, f) = compare(&name, &got, &want);
        assert!(f < 0.01, "{mask:?}");
        // P enters the P·V MMA rounded to bf16 (the reference's SDPA numerics): where the GPU's f32 score differs from
        // the CPU's in the last bit, one p can round to the neighbouring bf16 value (2^-8 of p). Such outputs are
        // rare (at most 1e-4 of them) and stay within 2^-6 of the row maximum; every other output is within one
        // bf16 ulp + 2^-12 of the row maximum.
        let tight = violations(&name, &got, &want, d, 2f32.powi(-12));
        assert!(tight as f64 <= 1e-4 * got.len() as f64, "{mask:?}: {tight} outputs over the tight bound");
        assert_eq!(violations(&name, &got, &want, d, 2f32.powi(-6)), 0, "{mask:?}");
        // Independently of the block emulation: exact (f64) softmax attention over the mask's definition. bf16 P
        // and per-block rescaling keep the outputs within 2^-6 of the row maximum of it; a wrong mask, window edge
        // or key range would not.
        let exact = exact_attention(&q, &k, &v, t, hq, hk, d, &lay, m);
        assert_eq!(violations(&format!("{name} vs f64"), &got, &exact, d, 2f32.powi(-6)), 0, "{mask:?} vs f64");
    }
}

/// Run the single-pass `g4_attn1` over `b` (one launch per key block size), output `[T, hq·d]`.
#[allow(clippy::too_many_arguments)]
fn run_attn1(b: &DecisionBatch, q: &T<bf16>, k: &T<bf16>, v: &T<bf16>, hq: usize, hk: usize, d: usize, mask: G4Mask,
             tiles: G4Attn1Tiles, extra_items: usize) -> T<bf16> {
    let s = stream();
    let t = b.num_tokens();
    let o = zeros::<bf16>(&[t, hq * d]);
    let plan = G4AttnPlan::new(&b.segments, tiles.bm, mask);
    for sb in [gk::SDPA_FLASH_BLOCK, gk::SDPA_EFFICIENT_BLOCK] {
        let mut p = plan.with_block(sb);
        if p.num_items() == 0 {
            continue;
        }
        let items = p.num_items() + extra_items;
        p.pad_to(items);
        let work = up(p.work.clone(), &[p.work.len()]);
        let args = G4AttnArgs { out: o.device_pointer(), q: q.device_pointer(), k: k.device_pointer(),
                                v: v.device_pointer(), work: work.device_pointer(), num_items: items, heads: hq,
                                kv_heads: hk, head_dim: d, scale: 1.0, causal: mask.causal(), window: mask.window() };
        unsafe { gk::g4_attn1(args, tiles, sb).unwrap().sync_on(&s).unwrap() };
    }
    o
}

/// The single-pass kernel with its own key block `bn` for every item (the fast numerics: online softmax per `bn`
/// keys aligned to the key index, whatever the reference's block), one launch.
#[allow(clippy::too_many_arguments)]
fn run_attn1_fast(b: &DecisionBatch, q: &T<bf16>, k: &T<bf16>, v: &T<bf16>, hq: usize, hk: usize, d: usize,
                  mask: G4Mask, tiles: G4Attn1Tiles, bn: usize) -> T<bf16> {
    let s = stream();
    let t = b.num_tokens();
    let o = zeros::<bf16>(&[t, hq * d]);
    let p = G4AttnPlan::new(&b.segments, tiles.bm, mask);
    let items = p.num_items();
    let work = up(p.work.clone(), &[p.work.len()]);
    let args = G4AttnArgs { out: o.device_pointer(), q: q.device_pointer(), k: k.device_pointer(),
                            v: v.device_pointer(), work: work.device_pointer(), num_items: items, heads: hq,
                            kv_heads: hk, head_dim: d, scale: 1.0, causal: mask.causal(), window: mask.window() };
    unsafe { gk::g4_attn1(args, tiles, bn).unwrap().sync_on(&s).unwrap() };
    o
}

/// The single-pass kernel (G2) against the same CPU reference and the independent f64 softmax as `g4_attn`, at
/// the engine's tiles and at other tile shapes.
#[test]
fn attention1_matches_cpu_reference_for_every_mask() {
    let mut rng = Rng(31);
    let b = tree();
    let t = b.num_tokens();
    let lay = Layout::new(&b);
    for &(hq, hk, d, mask) in &[
        (16usize, 8usize, 256usize, G4Mask::Sliding(32)),
        (16, 8, 256, G4Mask::Sliding(1)),
        (16, 8, 256, G4Mask::Sliding(160)),
        (16, 8, 256, G4Mask::Sliding(150)),
        (16, 8, 256, G4Mask::Sliding(71)),
        (16, 2, 512, G4Mask::BlockBidirectional),
        (16, 2, 512, G4Mask::Causal),
        (4, 2, 256, G4Mask::Sliding(24)),
        (4, 1, 512, G4Mask::BlockBidirectional),
    ] {
        let q: Vec<f32> = (0..t * hq * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let k: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let v: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal())).collect();
        let (qd, kd, vd) = (up_bf(&q, &[t, hq * d]), up_bf(&k, &[t, hk * d]), up_bf(&v, &[t, hk * d]));
        let m = match mask {
            G4Mask::Sliding(w) => Mask::Sliding(w),
            G4Mask::BlockBidirectional => Mask::BlockBidirectional,
            G4Mask::Causal => Mask::Causal,
        };
        let want = cr::attention(&q, &k, &v, t, hq, hk, d, 1.0, &lay, m);
        let exact = exact_attention(&q, &k, &v, t, hq, hk, d, &lay, m);
        let g = hq / hk;
        let base = G4Attn1Tiles::for_head_dim(d, g);
        let mut variants = vec![base, G4Attn1Tiles { bm: 16usize.div_ceil(g), ..base }];
        if d >= 512 {
            variants.push(G4Attn1Tiles { d_split: 1, ..base });
        }
        let mut first: Option<Vec<f32>> = None;
        for tiles in variants {
            let got = host_bf(&run_attn1(&b, &qd, &kd, &vd, hq, hk, d, mask, tiles, 3));
            let name = format!("g4_attn1 hq={hq} hk={hk} d={d} {mask:?} {tiles:?}");
            let (_, f) = compare(&name, &got, &want);
            assert!(f < 0.01, "{name}");
            let tight = violations(&name, &got, &want, d, 2f32.powi(-12));
            assert!(tight as f64 <= 1e-4 * got.len() as f64, "{name}: {tight} outputs over the tight bound");
            assert_eq!(violations(&name, &got, &want, d, 2f32.powi(-6)), 0, "{name}");
            assert_eq!(violations(&format!("{name} vs f64"), &got, &exact, d, 2f32.powi(-6)), 0, "{name} vs f64");
            match &first {
                None => first = Some(got),
                Some(f) => {
                    let same = f.iter().zip(&got).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                    println!("{name}: {same} of {} outputs bit-equal to the first tile shape", got.len());
                }
            }
        }
    }
}

/// The fast attention (G2, `AttnKernel::Fast`: online softmax per `bn` keys, bf16 P) against the exact f64 softmax
/// over the mask's definition, for every mask and both head geometries, and alone vs packed (bit-identical).
#[test]
fn attention_fast_matches_exact_softmax_and_is_batch_invariant() {
    let mut rng = Rng(47);
    let b = tree();
    let t = b.num_tokens();
    let lay = Layout::new(&b);
    let mut alone = DecisionBatch::default();
    alone.push_request(&[5; 9], &[(&[6; 33], 2)]).unwrap();
    let off = 150 + 7 + 40 + 1;
    for &(hq, hk, d, mask) in &[
        (16usize, 8usize, 256usize, G4Mask::Sliding(32)),
        (16, 8, 256, G4Mask::Sliding(1)),
        (16, 8, 256, G4Mask::Sliding(150)),
        (16, 8, 256, G4Mask::Sliding(1024)),
        (16, 2, 512, G4Mask::BlockBidirectional),
        (16, 2, 512, G4Mask::Causal),
        (4, 2, 256, G4Mask::Sliding(24)),
        (4, 1, 512, G4Mask::BlockBidirectional),
    ] {
        let q: Vec<f32> = (0..t * hq * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let k: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let v: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal())).collect();
        let (qd, kd, vd) = (up_bf(&q, &[t, hq * d]), up_bf(&k, &[t, hk * d]), up_bf(&v, &[t, hk * d]));
        let m = match mask {
            G4Mask::Sliding(w) => Mask::Sliding(w),
            G4Mask::BlockBidirectional => Mask::BlockBidirectional,
            G4Mask::Causal => Mask::Causal,
        };
        let exact = exact_attention(&q, &k, &v, t, hq, hk, d, &lay, m);
        let tiles = G4Attn1Tiles::for_head_dim(d, hq / hk);
        for bn in [32usize, 64] {
            let got = host_bf(&run_attn1_fast(&b, &qd, &kd, &vd, hq, hk, d, mask, tiles, bn));
            let name = format!("g4_attn1 fast bn={bn} hq={hq} hk={hk} d={d} {mask:?}");
            assert_eq!(violations(&format!("{name} vs f64"), &got, &exact, d, 2f32.powi(-6)), 0, "{name} vs f64");
            // The request alone (its rows of q, k, v only).
            let n = alone.num_tokens();
            let sl = |x: &Vec<f32>, c: usize| x[off * c..(off + n) * c].to_vec();
            let (q1, k1, v1) = (up_bf(&sl(&q, hq * d), &[n, hq * d]), up_bf(&sl(&k, hk * d), &[n, hk * d]),
                                up_bf(&sl(&v, hk * d), &[n, hk * d]));
            let one = host_bf(&run_attn1_fast(&alone, &q1, &k1, &v1, hq, hk, d, mask, tiles, bn));
            assert_eq!(got[off * hq * d..(off + n) * hq * d], one[..], "{name}: packed != alone");
        }
    }
}

#[test]
fn attention1_branch_alone_is_bit_identical() {
    let mut rng = Rng(37);
    let full = tree();
    let mut alone = DecisionBatch::default();
    alone.push_request(&[5; 9], &[(&[6; 33], 2)]).unwrap();
    let off = 150 + 7 + 40 + 1;
    for &(hq, hk, d, mask) in &[(16usize, 8usize, 256usize, G4Mask::Sliding(16)), (16, 8, 256, G4Mask::Sliding(1024)),
                                (16, 2, 512, G4Mask::BlockBidirectional)] {
        let t = full.num_tokens();
        let q: Vec<f32> = (0..t * hq * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let k: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let v: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal())).collect();
        let tiles = G4Attn1Tiles::for_head_dim(d, hq / hk);
        let run = |b: &DecisionBatch, r0: usize, extra: usize| -> Vec<f32> {
            let n = b.num_tokens();
            let sl = |x: &Vec<f32>, c: usize| x[r0 * c..(r0 + n) * c].to_vec();
            let (qd, kd, vd) = (up_bf(&sl(&q, hq * d), &[n, hq * d]), up_bf(&sl(&k, hk * d), &[n, hk * d]),
                                up_bf(&sl(&v, hk * d), &[n, hk * d]));
            host_bf(&run_attn1(b, &qd, &kd, &vd, hq, hk, d, mask, tiles, extra))
        };
        let packed = run(&full, 0, 0);
        let one = run(&alone, off, 5);
        let n = alone.num_tokens();
        assert_eq!(packed[off * hq * d..(off + n) * hq * d], one[..], "{mask:?}: packed != alone");
        println!("g4_attn1 {mask:?}: the request alone equals its rows packed, bit for bit");
    }
}

/// Timing of the attention kernels on bench_g4-like packed batches and long prefixes (`--ignored`, idle GPU):
/// `scripts/gpu.sh cargo test --release --test gemma4_kernels bench_attention -- --ignored --nocapture`.
/// `SYSONE_BENCH_ATTN=16k,32k,...` picks the shapes (`Nk`: one request of an N·1024 − 192-token state and 3
/// 64-token questions); `SYSONE_BENCH_ATTN_ONLY=rows,d_split,warps` one tile shape.
#[test]
#[ignore]
fn bench_attention() {
    let s = stream();
    let mut rng = Rng(41);
    let which = std::env::var("SYSONE_BENCH_ATTN").unwrap_or_else(|_| "16k".into());
    for shape in which.split(',') {
        let mut b = DecisionBatch::default();
        if shape == "16k" {
            // 26 requests of a 560-token state and 3 short questions (about bench_g4's 15,796-token mix).
            for _ in 0..26 {
                b.push_request(&[1; 560], &[(&[2; 15], 2), (&[3; 25], 2), (&[4; 20], 2)]).unwrap();
            }
        } else {
            let n: usize = shape.trim_end_matches('k').parse::<usize>().unwrap() * 1024;
            b.push_request(&vec![1; n - 192], &[(&[2; 64], 2), (&[3; 64], 2), (&[4; 64], 2)]).unwrap();
        }
        let t = b.num_tokens();
        for &(hq, hk, d, mask, layers) in &[(16usize, 8usize, 256usize, G4Mask::Sliding(1024), 25usize),
                                            (16, 2, 512, G4Mask::BlockBidirectional, 5)] {
            let q: Vec<f32> = (0..t * hq * d).map(|_| bf(rng.normal() * 0.25)).collect();
            let k: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal() * 0.25)).collect();
            let v: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal())).collect();
            let (qd, kd, vd) = (up_bf(&q, &[t, hq * d]), up_bf(&k, &[t, hk * d]), up_bf(&v, &[t, hk * d]));
            let g = hq / hk;
            let iters = if t > 40000 { 1 } else { 5 };
            let time = |f: &dyn Fn()| -> f64 {
                f();
                s.synchronize().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    f();
                }
                s.synchronize().unwrap();
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let mut two: Vec<G4AttnTiles> = vec![G4AttnTiles::for_head_dim(d, g)];
            if std::env::var("SYSONE_BENCH_ATTN_FULL_ONLY").is_ok() && d < 512 {
                continue;
            }
            if let Ok(list) = std::env::var("SYSONE_BENCH_ATTN_TWOPASS_LIST") {
                // `rows,bn,d_split,warps;...`
                two = list.split(';').map(|c| {
                    let f: Vec<usize> = c.split(',').map(|x| x.parse().unwrap()).collect();
                    G4AttnTiles { bm: f[0] / g, bn: f[1], latency: 2, p_split: 1, d_split: f[2], warps: f[3] }
                }).collect();
            } else if std::env::var("SYSONE_BENCH_ATTN_TWOPASS").is_ok() {
                two.clear();
                for rows in [32usize, 64] {
                    for bn in [16usize, 32, 64] {
                        for ds in [1usize, 2] {
                            for w in [4usize, 8] {
                                if d / ds < 128 || (d < 512 && ds > 1 && rows > 32) {
                                    continue;
                                }
                                two.push(G4AttnTiles { bm: rows / g, bn, latency: 2, p_split: 1, d_split: ds, warps: w });
                            }
                        }
                    }
                }
            }
            for tiles in two.into_iter().filter(|_| t <= 40000 || std::env::var("SYSONE_BENCH_ATTN_OLD").is_ok()) {
                let mut plan = G4AttnPlan::new(&b.segments, tiles.bm, mask);
                let items = plan.num_items();
                plan.pad_to(items);
                let work = up(plan.work.clone(), &[plan.work.len()]);
                let o = zeros::<bf16>(&[t, hq * d]);
                let ms = time(&|| {
                    let args = G4AttnArgs { out: o.device_pointer(), q: qd.device_pointer(), k: kd.device_pointer(),
                                            v: vd.device_pointer(), work: work.device_pointer(), num_items: items,
                                            heads: hq, kv_heads: hk, head_dim: d, scale: 1.0, causal: mask.causal(),
                                            window: mask.window() };
                    unsafe { gk::g4_attn(args, tiles).unwrap().sync_on(&s).unwrap() };
                });
                println!("{shape} T={t} {mask:?} d={d}: two-pass {tiles:?}: {ms:.2} ms/layer, {:.1} ms for {layers} layers",
                         ms * layers as f64);
            }
            if std::env::var("SYSONE_BENCH_ATTN_TWOPASS").is_ok() {
                continue;
            }
            let mut cands = vec![];
            let rows_set: Vec<usize> = std::env::var("SYSONE_BENCH_ATTN_ROWS").ok()
                .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![32, 64, 128]);
            for &rows in &rows_set {
                for ds in [1usize, 2, 4] {
                    for w in [4usize, 8] {
                        if d / ds < 128 || (d < 512 && ds > 2) {
                            continue;
                        }
                        cands.push(G4Attn1Tiles { bm: rows / g, latency: 2, d_split: ds, warps: w });
                    }
                }
            }
            if let Ok(only) = std::env::var("SYSONE_BENCH_ATTN_ONLY") {
                // `rows,d_split,warps;...`
                cands = only.split(';').map(|c| {
                    let f: Vec<usize> = c.split(',').map(|x| x.parse().unwrap()).collect();
                    G4Attn1Tiles { bm: f[0] / g, d_split: f[1], warps: f[2], latency: 2 }
                }).collect();
            }
            let fast_bn: usize = std::env::var("SYSONE_BENCH_ATTN_BN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            for tiles in cands {
                let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    time(&|| {
                        if fast_bn > 0 {
                            run_attn1_fast(&b, &qd, &kd, &vd, hq, hk, d, mask, tiles, fast_bn);
                        } else {
                            run_attn1(&b, &qd, &kd, &vd, hq, hk, d, mask, tiles, 0);
                        }
                    })
                }));
                match ok {
                    Ok(ms) => println!("{shape} T={t} {mask:?} d={d}: single-pass rows {} {tiles:?}: {ms:.2} ms/layer, \
                                        {:.1} ms for {layers} layers", tiles.bm * g, ms * layers as f64),
                    Err(_) => println!("{shape} {mask:?} d={d}: {tiles:?} failed"),
                }
            }
        }
    }
}

/// Softmax attention in f64 over [`Layout::visible`] (scale 1.0), no blocks and no intermediate rounding.
#[allow(clippy::too_many_arguments)]
fn exact_attention(q: &[f32], k: &[f32], v: &[f32], t: usize, hq: usize, hk: usize, d: usize, lay: &Layout, m: Mask)
    -> Vec<f32> {
    let mut out = vec![0f32; t * hq * d];
    for r in 0..t {
        let keys: Vec<usize> = (0..t).filter(|&kr| lay.visible(r, kr, m)).collect();
        for h in 0..hq {
            let kh = h / (hq / hk);
            let qv = &q[(r * hq + h) * d..(r * hq + h + 1) * d];
            let sc: Vec<f64> = keys
                .iter()
                .map(|&kr| qv.iter().zip(&k[(kr * hk + kh) * d..]).map(|(a, b)| *a as f64 * *b as f64).sum())
                .collect();
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
            let l: f64 = p.iter().sum();
            for j in 0..d {
                let o: f64 = p.iter().zip(&keys).map(|(pp, &kr)| pp * v[(kr * hk + kh) * d + j] as f64).sum();
                out[(r * hq + h) * d + j] = (o / l) as f32;
            }
        }
    }
    out
}

#[test]
fn attention_branch_alone_is_bit_identical() {
    let s = stream();
    let mut rng = Rng(23);
    let full = tree();
    // The second request alone.
    let mut alone = DecisionBatch::default();
    alone.push_request(&[5; 9], &[(&[6; 33], 2)]).unwrap();
    let off = 150 + 7 + 40 + 1; // its first row in the packed batch
    for &(hq, hk, d, mask) in &[(16usize, 8usize, 256usize, G4Mask::Sliding(16)), (16, 2, 512, G4Mask::BlockBidirectional)] {
        let t = full.num_tokens();
        let q: Vec<f32> = (0..t * hq * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let k: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal() * 0.25)).collect();
        let v: Vec<f32> = (0..t * hk * d).map(|_| bf(rng.normal())).collect();
        let tiles = G4AttnTiles::for_head_dim(d, hq / hk);
        let run = |b: &DecisionBatch, r0: usize| -> Vec<f32> {
            let n = b.num_tokens();
            let mut plan = G4AttnPlan::new(&b.segments, tiles.bm, mask);
            let items = plan.num_items();
            plan.pad_to(items);
            let sl = |x: &Vec<f32>, c: usize| x[r0 * c..(r0 + n) * c].to_vec();
            let (qd, kd, vd) = (up_bf(&sl(&q, hq * d), &[n, hq * d]), up_bf(&sl(&k, hk * d), &[n, hk * d]),
                                up_bf(&sl(&v, hk * d), &[n, hk * d]));
            let o = zeros::<bf16>(&[n, hq * d]);
            let work = up(plan.work.clone(), &[plan.work.len()]);
            let args = G4AttnArgs { out: o.device_pointer(), q: qd.device_pointer(), k: kd.device_pointer(),
                                    v: vd.device_pointer(), work: work.device_pointer(), num_items: items, heads: hq,
                                    kv_heads: hk, head_dim: d, scale: 1.0, causal: mask.causal(),
                                    window: mask.window() };
            unsafe { gk::g4_attn(args, tiles).unwrap().sync_on(&s).unwrap() };
            host_bf(&o)
        };
        let packed = run(&full, 0);
        let one = run(&alone, off);
        let n = alone.num_tokens();
        assert_eq!(packed[off * hq * d..(off + n) * hq * d], one[..], "{mask:?}: packed != alone");
        println!("g4_attn {mask:?}: the request alone equals its rows packed, bit for bit");
    }
}

/// The sliding-window edge in the kernels themselves, at groundhog-1's window of 1,024 (L1-long: a window of 1,025
/// passes the fp4-mode `[groundhog_long]` gates, so the edge is pinned structurally; the plan side is
/// `kernels::gemma4::tests::sliding_window_edge_is_pinned_at_1024`). With q = 0 every visible key gets the same
/// weight, and v[k] is the one-hot of `position(k) mod 256` over the 256 head dims, so each output row is the
/// histogram of its visible key positions mod 256 divided by their count. transformers' definition (key kept iff
/// `q - 1024 < k <= q`, on the request's own prefix and suffix) gives exactly 4/1024 in every dim once q >= 1023;
/// one key too many (window 1,025) puts 5/1025 in one dim, one too few 3/1023: 25% off, far above bf16 rounding.
/// Checked for `g4_attn` (the engine's kernel) and `g4_attn1` (reference blocks and the fast 32-key blocks), packed,
/// across prefix/suffix boundaries (prefix 2,100 with a 1,100-token suffix, prefixes of W - 1, W and W + 1).
#[test]
fn sliding_window_edge_in_the_kernels() {
    let s = stream();
    let (hq, hk, d, w) = (16usize, 8usize, 256usize, 1024usize);
    let mask = G4Mask::Sliding(w);
    let mut b = DecisionBatch::default();
    b.push_request(&[1; 2100], &[(&[2; 5], 2), (&[3; 1100], 2), (&[4; 1], 2)]).unwrap();
    b.push_request(&[5; 1023], &[(&[6; 40], 2)]).unwrap();
    b.push_request(&[7; 1025], &[(&[8; 2], 2), (&[9; 1030], 2)]).unwrap();
    // P = W: the prefix exactly fills the window; the cache origin starts moving (P - W + 1 = 1) here
    b.push_request(&[10; 1024], &[(&[11; 3], 2), (&[12; 1027], 2)]).unwrap();
    let t = b.num_tokens();
    // positions and the key rows each query row may see (its prefix and its own suffix), transformers' predicate
    let seg_of = |row: usize| b.segments.iter().position(|x| (x.start as usize) <= row && row < x.end() as usize).unwrap();
    let pos: Vec<i64> = (0..t).map(|r| { let x = &b.segments[seg_of(r)]; (x.pos0 + (r as u32 - x.start)) as i64 }).collect();
    let mut want = vec![0f32; t * d];
    for row in 0..t {
        let sq = seg_of(row);
        let q = pos[row];
        let mut hist = vec![0u32; d];
        let mut n = 0u32;
        for krow in 0..t {
            let ks = seg_of(krow);
            let path = ks == sq || (!b.segments[sq].is_prefix() && ks == b.segments[sq].parent as usize);
            let kv = pos[krow];
            if path && kv > q - w as i64 && kv <= q {
                hist[(kv as usize) % d] += 1;
                n += 1;
            }
        }
        assert_eq!(n as i64, (q + 1).min(w as i64), "row {row}");
        for j in 0..d {
            want[row * d + j] = hist[j] as f32 / n as f32;
        }
    }
    let qd = up_bf(&vec![0.0; t * hq * d], &[t, hq * d]);
    let mut rng = Rng(41);
    let kd = up_bf(&(0..t * hk * d).map(|_| bf(rng.normal() * 0.25)).collect::<Vec<_>>(), &[t, hk * d]);
    let v: Vec<f32> = (0..t * hk * d).map(|i| ((i % d) == (pos[i / (hk * d)] as usize) % d) as u32 as f32).collect();
    let vd = up_bf(&v, &[t, hk * d]);
    let check = |name: &str, got: &[f32]| {
        let mut bad = 0usize;
        for row in 0..t {
            for h in 0..hq {
                for j in 0..d {
                    let (g, x) = (got[(row * hq + h) * d + j], want[row * d + j]);
                    if (g - x).abs() > x * 2f32.powi(-8) + 1e-7 {
                        if bad < 5 {
                            println!("{name}: row {row} (position {}) head {h} dim {j}: {g} vs {x}", pos[row]);
                        }
                        bad += 1;
                    }
                }
            }
        }
        assert_eq!(bad, 0, "{name}: the window edge differs from transformers' (q - 1024 < k <= q)");
        let full = (0..t).filter(|&r| pos[r] >= 1023).count();
        println!("{name}: window edge exact on all {t} rows ({full} with a full 1,024-key window)");
    };
    // g4_attn (the engine's default kernel)
    let tiles = G4AttnTiles::for_head_dim(d, hq / hk);
    let mut plan = G4AttnPlan::new(&b.segments, tiles.bm, mask);
    let items = G4AttnPlan::max_items(t, b.segments.len(), tiles.bm);
    plan.pad_to(items);
    let o = zeros::<bf16>(&[t, hq * d]);
    let work = up(plan.work.clone(), &[plan.work.len()]);
    let args = G4AttnArgs { out: o.device_pointer(), q: qd.device_pointer(), k: kd.device_pointer(), v: vd.device_pointer(),
                            work: work.device_pointer(), num_items: items, heads: hq, kv_heads: hk, head_dim: d,
                            scale: 1.0, causal: mask.causal(), window: mask.window() };
    unsafe { gk::g4_attn(args, tiles).unwrap().sync_on(&s).unwrap() };
    check("g4_attn", &host_bf(&o));
    // g4_attn1: the reference's key blocks, and the fast numerics' 32-key blocks
    let t1 = G4Attn1Tiles::for_head_dim(d, hq / hk);
    check("g4_attn1 (reference blocks)", &host_bf(&run_attn1(&b, &qd, &kd, &vd, hq, hk, d, mask, t1, 0)));
    check("g4_attn1 (fast, 32-key blocks)", &host_bf(&run_attn1_fast(&b, &qd, &kd, &vd, hq, hk, d, mask, t1, 32)));
}

/// The NVFP4 GEMM on the tile shapes the Gemma 4 projections need (BN = 64 for N or split not a multiple of 128,
/// BK = 64 for K = 704 / 2112), against the QDQ product (bf16-rounded dequantized operands, f32 sums). Tolerance:
/// one bf16 ulp plus 2^-8 of Σ|x·w| (the QDQ operands are each within 2^-9 of the exact values the kernel multiplies).
#[test]
fn nvfp4_gemm_tiles_for_gemma4_shapes() {
    let s = stream();
    let sms = Context::new(0).unwrap().multiprocessor_count().unwrap() as usize;
    let mut rng = Rng(29);
    let mut failures = Vec::new();
    // (rows, N, K, split)
    for &(t, n, k, split) in &[(37usize, 256usize, 256usize, 128usize), (37, 1408, 2816, 704), (200, 2816, 704, 2816),
                               (5, 4224, 2816, 2112), (130, 2816, 2112, 2816), (3, 128, 256, 64), (17, 256, 64, 256),
                               (9, 384, 256, 192)] {
        let x: Vec<f32> = rng.rows(t, k, 1.0);
        let igs = 500.0f32;
        let mut xq = Vec::new();
        let mut xs = Vec::new();
        let mut xdq = Vec::new();
        for r in 0..t {
            let (p, sc, dq) = cr::quantize_row(&x[r * k..(r + 1) * k], igs);
            xq.extend(p);
            xs.extend(sc);
            xdq.extend(dq);
        }
        let wp: Vec<u8> = (0..n * k / 2).map(|_| (rng.next() & 0xff) as u8).collect();
        let ws: Vec<u8> = (0..n * k / 16).map(|_| 0x30 + (rng.next() % 16) as u8).collect();
        let (wgs_lo, wgs_hi) = (900.0f32, 1300.0f32);
        let mut w = Vec::new();
        for r in 0..n {
            let wgs = if r < split { wgs_lo } else { wgs_hi };
            w.extend(cr::dequant_weight(&wp[r * k / 2..(r + 1) * k / 2], &ws[r * k / 16..(r + 1) * k / 16], wgs, 1, k));
        }
        let parts: Vec<(usize, f32)> = if split < n { vec![(split, wgs_lo), (n - split, wgs_hi)] } else { vec![(n, wgs_lo)] };
        let alpha = RawAlpha::for_parts(igs, &parts).unwrap();
        let wl = HostLinear { w: w.clone(), n, k, igs: None, exact: None };
        let want = cr::matmul(&xdq, t, &wl, true);
        let mag: Vec<f32> = (0..t * n).map(|i| {
            let (r, c) = (i / n, i % n);
            (0..k).map(|j| (xdq[r * k + j] * w[c * k + j]).abs()).sum()
        }).collect();
        let xq_t = up(xq.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect::<Vec<_>>(), &[t, k / 2]);
        let xs_t = up(xs.iter().map(|&b| f8e4m3fn(b)).collect::<Vec<_>>(), &[t, k / 16]);
        let wp_t = up(wp.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect::<Vec<_>>(), &[n, k / 2]);
        let ws_t = up(ws.iter().map(|&b| f8e4m3fn(b)).collect::<Vec<_>>(), &[n, k / 16]);
        let chosen = sysone::engine::gemma4::kernels::gemm_tiles(n, k, alpha.split_n).unwrap();
        let mut configs = vec![chosen];
        if n % 128 == 0 && alpha.split_n % 128 == 0 && k % 128 == 0 {
            configs.push(nvfp4::GemmTiles::DEFAULT);
        }
        for tiles in configs {
            let z = zeros::<bf16>(&[t, n]);
            nvfp4::gemm_raw_op(&xq_t, &xs_t, &wp_t, &ws_t, alpha, z.clone(), tiles, sms).unwrap().sync_on(&s).unwrap();
            let got = host_bf(&z);
            let mut bad = 0;
            let mut cols_bad = std::collections::BTreeSet::new();
            for i in 0..t * n {
                let ulp = bf16::from_f32(want[i].abs()).to_f32() * 2f32.powi(-7);
                if !((got[i] - want[i]).abs() <= ulp + mag[i] * 2f32.powi(-8)) {
                    bad += 1;
                    cols_bad.insert((i % n) / 64);
                }
            }
            println!("gemm_nvfp4 [{t}x{k}]x[{n}] split {split} tiles bn {} bk {}: {bad} of {} outputs out of tolerance; \
                      64-column blocks with errors {:?}", tiles.bn, tiles.bk, t * n, cols_bad.iter().take(12).collect::<Vec<_>>());
            if bad > 0 {
                failures.push((t, n, k, split, tiles.bn, tiles.bk));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The QDQ GEMM path's dequantization ([`gk::dequant_nvfp4`]) against compressed-tensors' `_dequantize` as ported in
/// the CPU reference: weights (random nibbles and scales, every e4m3 code but NaN) and quantized activations
/// (`quantize_row`'s QDQ values), byte for byte, at the column counts of the Gemma 4 projections.
#[test]
fn dequant_matches_compressed_tensors() {
    let s = stream();
    let mut rng = Rng(31);
    for &(rows, k) in &[(7usize, 2816usize), (5, 704), (3, 2112), (2, 64)] {
        let wp: Vec<u8> = (0..rows * k / 2).map(|_| (rng.next() & 0xff) as u8).collect();
        let ws: Vec<u8> = (0..rows * k / 16).map(|_| { let b = (rng.next() & 0xff) as u8; if b & 0x7f == 0x7f { 0x38 } else { b } }).collect();
        for gs in [1.0f32, 376.0, 5.8125, 652.3] {
            let want = cr::dequant_weight(&wp, &ws, gs, rows, k);
            let o = zeros::<bf16>(&[rows, k]);
            let pt = up(wp.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect::<Vec<_>>(), &[rows, k / 2]);
            let st = up(ws.iter().map(|&b| f8e4m3fn(b)).collect::<Vec<_>>(), &[rows, k / 16]);
            gk::dequant_nvfp4(&o, &pt, &st, gs, rows).unwrap().sync_on(&s).unwrap();
            let got = host_bf(&o);
            let bad = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits() && !(**a == 0.0 && **b == 0.0)).count();
            assert_eq!(bad, 0, "weights [{rows}x{k}] gs {gs}: {bad} values differ");
        }
        let x = rng.rows(rows, k, 1.0);
        let igs = 63.0f32;
        let (mut xq, mut xs, mut xdq) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..rows {
            let (p, sc, dq) = cr::quantize_row(&x[r * k..(r + 1) * k], igs);
            xq.extend(p);
            xs.extend(sc);
            xdq.extend(dq);
        }
        let o = zeros::<bf16>(&[rows, k]);
        let pt = up(xq.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect::<Vec<_>>(), &[rows, k / 2]);
        let st = up(xs.iter().map(|&b| f8e4m3fn(b)).collect::<Vec<_>>(), &[rows, k / 16]);
        gk::dequant_nvfp4(&o, &pt, &st, igs, rows).unwrap().sync_on(&s).unwrap();
        let got = host_bf(&o);
        let bad = got.iter().zip(&xdq).filter(|(a, b)| a != b).count();
        assert_eq!(bad, 0, "activations [{rows}x{k}]: {bad} values differ from the QDQ values");
        println!("dequant_nvfp4 [{rows}x{k}]: weights (4 global scales) and activations byte-identical");
    }
}
