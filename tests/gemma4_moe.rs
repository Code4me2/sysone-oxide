//! GPU tests of the grouped MoE (G1, `sysone::kernels::gemma4::moe`) against the CPU reference ops of
//! `sysone::engine::gemma4::cpu_ref` (compressed-tensors' quantization and dequantization, torch's tanh GELU), in
//! both numerics modes, stage by stage on the GPU's own stage inputs (W4A4 is chaotic: one ulp at a quantizer input
//! can move an e2m1 value by a whole step, so end-to-end comparisons say nothing about a kernel):
//!
//! - routing: every real route lands on a row of its expert, rows are unique, padding tokens are not routed;
//! - gather + quantize and GELU·mul + quantize: byte-identical to `cpu_ref::quantize_row`;
//! - grouped GEMMs: `qdq` within one bf16 ulp + 2^-12·Σ|x·w| of the CPU's bf16-operand product (only the fp32
//!   summation order differs); `fp4` within one ulp + 2^-16·Σ|x·w| of the exact block-scaled product, and
//!   byte-identical to G0's per-expert `Raw` FP4 GEMM on the same rows (grouped vs per-expert equivalence);
//! - combine: byte-identical to the fp32 top-k-ordered sum of the GPU's expert outputs;
//! - batch invariance: a token's output does not depend on the other tokens (a prefix of the batch alone, the batch
//!   reversed): bit for bit.
//!
//! Run: `scripts/gpu.sh cargo test --release --test gemma4_moe -- --nocapture --test-threads 1`

use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::half::bf16;
use cutile::prelude::*;
use rayon::prelude::*;
use std::sync::Arc;
use sysone::engine::gemma4::cpu_ref::{self as cr, bf};
use sysone::engine::graph::StreamOp;
use sysone::kernels::gemma4::moe::{self, MoeExperts, MoeNumerics, MoeScratchTiles, MoeShape};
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
    fn rows(&mut self, t: usize, n: usize, std: f32) -> Vec<f32> {
        (0..t * n).map(|i| bf(self.normal() * std * 2f32.powi(((i / n) % 9) as i32 - 4))).collect()
    }
}

fn stream() -> Arc<cuda_core::Stream> {
    static STREAM: std::sync::OnceLock<Arc<cuda_core::Stream>> = std::sync::OnceLock::new();
    STREAM.get_or_init(|| Context::new(0).unwrap().new_stream().unwrap()).clone()
}

type T<E> = Arc<Tensor<E>>;

fn up<E: DType>(v: Vec<E>, shape: &[usize]) -> T<E> {
    Arc::new(api::copy_host_vec_to_device(&Arc::new(v)).reshape(shape).sync_on(&stream()).unwrap())
}
fn up_bf(v: &[f32], shape: &[usize]) -> T<bf16> {
    up(v.iter().map(|&x| bf16::from_f32(x)).collect(), shape)
}
fn up_u8_fp4(v: &[u8], shape: &[usize]) -> T<f4e2m1fnx2> {
    up(v.iter().map(|&b| f4e2m1fnx2::from_bits(b)).collect(), shape)
}
fn up_u8_e4m3(v: &[u8], shape: &[usize]) -> T<f8e4m3fn> {
    up(v.iter().map(|&b| f8e4m3fn(b)).collect(), shape)
}
fn zeros<E: DType + cuda_core::DeviceCopy>(shape: &[usize]) -> T<E> {
    Arc::new(api::zeros::<E>(shape).sync_on(&stream()).unwrap())
}
fn host<E: DType + Copy>(t: &T<E>) -> Vec<E> {
    t.to_host_vec().sync_on(&stream()).unwrap().to_vec()
}
fn host_bf(t: &T<bf16>) -> Vec<f32> {
    host(t).iter().map(|x| x.to_f32()).collect()
}
fn host_u8_fp4(t: &T<f4e2m1fnx2>) -> Vec<u8> {
    host(t).iter().map(|x| x.to_bits()).collect()
}
fn host_u8_e4m3(t: &T<f8e4m3fn>) -> Vec<u8> {
    host(t).iter().map(|x| x.0).collect()
}

const E: usize = 16;
const K: usize = 8;
const H: usize = 2816;
const I: usize = 704;

/// A random layer of `E` experts in the checkpoint layout, with its scales.
struct Layer {
    gu_p: Vec<u8>,
    gu_s: Vec<u8>,
    dn_p: Vec<u8>,
    dn_s: Vec<u8>,
    igs_gu: Vec<f32>,
    igs_dn: Vec<f32>,
    wgs_g: Vec<f32>,
    wgs_u: Vec<f32>,
    wgs_d: Vec<f32>,
}

impl Layer {
    fn new(rng: &mut Rng) -> Self {
        let bytes = |rng: &mut Rng, n: usize| (0..n).map(|_| (rng.next() & 0xff) as u8).collect::<Vec<u8>>();
        let scales = |rng: &mut Rng, n: usize| (0..n).map(|_| 0x30 + (rng.next() % 16) as u8).collect::<Vec<u8>>();
        let gs = |rng: &mut Rng, lo: f32, hi: f32| (0..E).map(|_| lo + (hi - lo) * rng.unit() as f32).collect::<Vec<f32>>();
        // As in groundhog-1: one gate/up input scale per layer, down input scales per expert; gate and up weight
        // scales differ here (the checkpoint's are equal) so the per-half epilogue is exercised.
        let igs = 376.0f32;
        Layer {
            gu_p: bytes(rng, E * 2 * I * H / 2),
            gu_s: scales(rng, E * 2 * I * H / 16),
            dn_p: bytes(rng, E * H * I / 2),
            dn_s: scales(rng, E * H * I / 16),
            igs_gu: vec![igs; E],
            igs_dn: gs(rng, 5.8, 652.0),
            wgs_g: gs(rng, 800.0, 1400.0),
            wgs_u: gs(rng, 800.0, 1400.0),
            wgs_d: gs(rng, 800.0, 1400.0),
        }
    }

    /// Dequantized `[gate; up]` `[2I, H]` and down `[H, I]` of expert `e` (bf16 values).
    fn dequant(&self, e: usize) -> (Vec<f32>, Vec<f32>) {
        let (rp, rs) = (H / 2, H / 16);
        let g0 = e * 2 * I;
        let mut gu = cr::dequant_weight(&self.gu_p[g0 * rp..(g0 + I) * rp], &self.gu_s[g0 * rs..(g0 + I) * rs],
                                        self.wgs_g[e], I, H);
        gu.extend(cr::dequant_weight(&self.gu_p[(g0 + I) * rp..(g0 + 2 * I) * rp],
                                     &self.gu_s[(g0 + I) * rs..(g0 + 2 * I) * rs], self.wgs_u[e], I, H));
        let (dp, ds) = (I / 2, I / 16);
        let d0 = e * H;
        let dn = cr::dequant_weight(&self.dn_p[d0 * dp..(d0 + H) * dp], &self.dn_s[d0 * ds..(d0 + H) * ds],
                                    self.wgs_d[e], H, I);
        (gu, dn)
    }
}

/// Device copies of a layer, both numerics' scale arrays.
struct DevLayer {
    gu_p: T<f4e2m1fnx2>,
    gu_s: T<f8e4m3fn>,
    dn_p: T<f4e2m1fnx2>,
    dn_s: T<f8e4m3fn>,
    igs_gu: T<f32>,
    igs_dn: T<f32>,
    a_lo: T<f32>,
    a_hi: T<f32>,
    a_dn: T<f32>,
    w_lo: T<f32>,
    w_hi: T<f32>,
    w_dn: T<f32>,
    /// Use the shared gate/up input scale (quantize once per token, gather in the GEMM).
    shared: bool,
    igs_gu0: f32,
    /// Cached dequantized weights (the bf16 numerics).
    bf: Option<(T<bf16>, T<bf16>)>,
}

fn alpha(igs: f32, wgs: f32) -> f32 {
    (1.0f64 / (igs as f64 * wgs as f64)) as f32
}

impl DevLayer {
    fn new(l: &Layer) -> Self {
        let f = |v: Vec<f32>| up(v, &[E]);
        DevLayer {
            gu_p: up_u8_fp4(&l.gu_p, &[E * 2 * I, H / 2]),
            gu_s: up_u8_e4m3(&l.gu_s, &[E * 2 * I, H / 16]),
            dn_p: up_u8_fp4(&l.dn_p, &[E * H, I / 2]),
            dn_s: up_u8_e4m3(&l.dn_s, &[E * H, I / 16]),
            igs_gu: f(l.igs_gu.clone()),
            igs_dn: f(l.igs_dn.clone()),
            a_lo: f((0..E).map(|e| alpha(l.igs_gu[e], l.wgs_g[e])).collect()),
            a_hi: f((0..E).map(|e| alpha(l.igs_gu[e], l.wgs_u[e])).collect()),
            a_dn: f((0..E).map(|e| alpha(l.igs_dn[e], l.wgs_d[e])).collect()),
            w_lo: f(l.wgs_g.clone()),
            w_hi: f(l.wgs_u.clone()),
            w_dn: f(l.wgs_d.clone()),
            shared: false,
            igs_gu0: l.igs_gu[0],
            bf: None,
        }
    }

    fn experts(&self, fp4: bool) -> MoeExperts<'_> {
        MoeExperts {
            gu_packed: &self.gu_p,
            gu_scales: &self.gu_s,
            dn_packed: &self.dn_p,
            dn_scales: &self.dn_s,
            igs_gu: &self.igs_gu,
            igs_dn: &self.igs_dn,
            shared_igs_gu: if self.shared { Some(self.igs_gu0) } else { None },
            gemm: match (fp4, &self.bf) {
                (true, _) => MoeNumerics::Fp4 { gu_lo: &self.a_lo, gu_hi: &self.a_hi, dn: &self.a_dn },
                (false, Some((g, d))) => MoeNumerics::Bf16 { gu: g, dn: d },
                (false, None) => MoeNumerics::Qdq { gu_lo: &self.w_lo, gu_hi: &self.w_hi, dn: &self.w_dn },
            },
        }
    }
}

struct Scratch {
    counts: T<i32>,
    rank: T<i32>,
    inv: T<i32>,
    off: T<i32>,
    cnt: T<i32>,
    ntiles: T<i32>,
    tile_expert: T<i32>,
    perm: T<i32>,
    tdq: T<bf16>,
    adq: T<bf16>,
    tq: T<f4e2m1fnx2>,
    ts: T<f8e4m3fn>,
    xq: T<f4e2m1fnx2>,
    xs: T<f8e4m3fn>,
    gu: T<bf16>,
    aq: T<f4e2m1fnx2>,
    as_: T<f8e4m3fn>,
    y: T<bf16>,
}

impl Scratch {
    fn new(sh: &MoeShape, tokens: usize) -> Self {
        let rows = sh.rows(tokens);
        let (ne, nk, nh, ni) = (sh.experts, sh.top_k, sh.hidden, sh.inter);
        let r = tokens * nk;
        Scratch {
            counts: zeros(&[ne]),
            rank: zeros(&[r]),
            inv: zeros(&[r]),
            off: zeros(&[ne]),
            cnt: zeros(&[ne]),
            ntiles: zeros(&[1]),
            tile_expert: zeros(&[rows / sh.bm]),
            perm: zeros(&[rows]),
            tdq: zeros(&[tokens, nh]),
            adq: zeros(&[rows, ni]),
            tq: zeros(&[tokens, nh / 2]),
            ts: zeros(&[tokens, nh / 16]),
            xq: zeros(&[rows, nh / 2]),
            xs: zeros(&[rows, nh / 16]),
            gu: zeros(&[rows, 2 * ni]),
            aq: zeros(&[rows, ni / 2]),
            as_: zeros(&[rows, ni / 16]),
            y: zeros(&[rows, nh]),
        }
    }

    fn tiles(&self) -> MoeScratchTiles<'_> {
        MoeScratchTiles {
            tq: &self.tq,
            ts: &self.ts,
            counts: &self.counts,
            rank: &self.rank,
            inv: &self.inv,
            off: &self.off,
            cnt: &self.cnt,
            ntiles: &self.ntiles,
            tile_expert: &self.tile_expert,
            perm: &self.perm,
            xq: &self.xq,
            xs: &self.xs,
            gu: &self.gu,
            aq: &self.aq,
            as_: &self.as_,
            y: &self.y,
            tdq: Some(&self.tdq),
            adq: Some(&self.adq),
        }
    }
}

/// Routing of `t` tokens: `K` distinct experts per token in random order (a few tokens share an expert set), and
/// weights summing to about 1.
fn routing(rng: &mut Rng, t: usize) -> (Vec<i32>, Vec<f32>) {
    let mut idx = Vec::with_capacity(t * K);
    let mut w = Vec::with_capacity(t * K);
    for tok in 0..t {
        let mut ex: Vec<i32> = (0..E as i32).collect();
        for i in 0..K {
            let j = i + (rng.next() as usize) % (E - i);
            ex.swap(i, j);
        }
        if tok % 17 == 3 {
            ex[..K].copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
        }
        idx.extend_from_slice(&ex[..K]);
        let raw: Vec<f32> = (0..K).map(|_| 0.05 + rng.unit() as f32).collect();
        let s: f32 = raw.iter().sum();
        w.extend(raw.iter().map(|v| v / s));
    }
    (idx, w)
}

struct Run {
    out: Vec<f32>,
    tq: Vec<u8>,
    ts: Vec<u8>,
    inv: Vec<i32>,
    xq: Vec<u8>,
    xs: Vec<u8>,
    gu: Vec<f32>,
    aq: Vec<u8>,
    as_: Vec<u8>,
    adq: Vec<f32>,
    tdq: Vec<f32>,
    y: Vec<f32>,
    tile_expert: Vec<i32>,
    ntiles: i32,
}

#[allow(clippy::too_many_arguments)]
fn run(sh: &MoeShape, dl: &DevLayer, fp4: bool, x: &[f32], idx: &[i32], w: &[f32], t_real: usize, sc: &Scratch)
    -> Run {
    let t = x.len() / H;
    let (xd, id, wd) = (up_bf(x, &[t, H]), up(idx.to_vec(), &[t * K]), up(w.to_vec(), &[t * K]));
    let header = up(vec![t_real as i32, 0, 0, 0, 0, 0, 0, 0], &[8]);
    // Output rows of padding tokens are left alone: start from a NaN-free marker.
    let out = up_bf(&vec![-7.0; t * H], &[t, H]);
    let ex = dl.experts(fp4);
    let tiles = sc.tiles();
    StreamOp(|cx: &cuda_async::device_operation::ExecutionContext| {
        moe::run_moe(cx, sh, &xd, &id, &wd, &header, &out, &ex, &tiles, &|_| Ok(()))
            .map_err(|e| cuda_async::error::DeviceError::Anyhow(format!("{e:#}")))
    })
    .sync_on(&stream())
    .unwrap();
    Run {
        out: host_bf(&out),
        tq: host_u8_fp4(&sc.tq),
        ts: host_u8_e4m3(&sc.ts),
        inv: host(&sc.inv),
        xq: host_u8_fp4(&sc.xq),
        xs: host_u8_e4m3(&sc.xs),
        gu: host_bf(&sc.gu),
        aq: host_u8_fp4(&sc.aq),
        as_: host_u8_e4m3(&sc.as_),
        adq: host_bf(&sc.adq),
        tdq: host_bf(&sc.tdq),
        y: host_bf(&sc.y),
        tile_expert: host(&sc.tile_expert),
        ntiles: host(&sc.ntiles)[0],
    }
}

fn nib(b: &[u8], c: usize) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let n = if c % 2 == 0 { b[c / 2] & 0xf } else { b[c / 2] >> 4 };
    V[(n & 7) as usize] * if n & 8 != 0 { -1.0 } else { 1.0 }
}

/// Dequantized activation row (bf16 values) of packed `q`, scales `s` under `gs`.
fn dequant_row(q: &[u8], s: &[u8], gs: f32, k: usize) -> Vec<f32> {
    cr::dequant_weight(q, s, gs, 1, k)
}

/// Outputs off by more than one bf16 ulp + `frac` · Σ|x·w|.
fn check_gemm(name: &str, got: &[f32], want: &[f32], mag: &[f32], frac: f32) -> usize {
    let mut bad = 0;
    let mut worst = 0f32;
    for i in 0..got.len() {
        let ulp = bf16::from_f32(want[i].abs()).to_f32() * 2f32.powi(-7);
        let err = (got[i] - want[i]).abs();
        if !(err <= ulp + mag[i] * frac) {
            bad += 1;
        }
        worst = worst.max(err / mag[i].max(1e-30));
    }
    println!("{name}: {} outputs, {bad} out of tolerance, worst error / Σ|x·w| {worst:.2e}", got.len());
    bad
}

fn check_mode(fp4: bool, shared: bool, bf16_cache: bool) {
    let mode = match (fp4, shared, bf16_cache) {
        (true, true, _) => "fp4 shared scales",
        (true, false, _) => "fp4",
        (false, _, true) => "bf16 cache",
        _ => "qdq",
    };
    let mut sh = MoeShape::new(E, K, H, I).unwrap();
    let sms = Context::new(0).unwrap().multiprocessor_count().unwrap() as usize;
    let mut rng = Rng(if fp4 { 7 } else { 11 });
    let mut layer = Layer::new(&mut rng);
    if shared {
        // As in groundhog-1: gate and up also share each expert's weight scale, so the gate/up GEMM takes one
        // epilogue scale per expert and BN 128 (G0's per-expert reference below keeps BN 64).
        layer.wgs_u = layer.wgs_g.clone();
        sh = sh.shared_gate_up_scale();
    }
    let mut dl = DevLayer::new(&layer);
    let layer = layer;
    dl.shared = shared;
    if bf16_cache {
        let (mut g, mut d) = (Vec::new(), Vec::new());
        for e in 0..E {
            let (a, b) = layer.dequant(e);
            g.extend(a);
            d.extend(b);
        }
        dl.bf = Some((up_bf(&g, &[E * 2 * I, H]), up_bf(&d, &[E * H, I])));
    }
    let t = 61;
    let x = rng.rows(t, H, 1.0);
    let (idx, w) = routing(&mut rng, t);
    let sc = Scratch::new(&sh, t);
    let r = run(&sh, &dl, fp4, &x, &idx, &w, t, &sc);

    // Routing: every route on a unique row of a tile of its expert.
    let mut seen = std::collections::HashSet::new();
    for (i, &row) in r.inv.iter().enumerate() {
        let tile = row as usize / sh.bm;
        assert!((tile as i32) < r.ntiles, "route {i}: row {row} past {} tiles", r.ntiles);
        assert_eq!(r.tile_expert[tile], idx[i], "route {i}: row {row} in a tile of expert {}", r.tile_expert[tile]);
        assert!(seen.insert(row), "row {row} used twice");
    }
    let need: usize = (0..E).map(|e| idx.iter().filter(|&&x| x as usize == e).count().div_ceil(sh.bm)).sum();
    assert_eq!(r.ntiles as usize, need, "live tiles");
    println!("[{mode}] routing: {} routes on unique rows of their experts' tiles, {} tiles", r.inv.len(), r.ntiles);

    let (hp, hs, ip, is) = (H / 2, H / 16, I / 2, I / 16);
    let deq: Vec<(Vec<f32>, Vec<f32>)> = (0..E).map(|e| layer.dequant(e)).collect();
    // Exact `e2m1 · s8` weight values (no global scale) for the FP4 products.
    let exact = |p: &[u8], s: &[u8], n: usize, k: usize| -> Vec<f32> {
        (0..n * k).into_par_iter().map(|i| {
            let (r, c) = (i / k, i % k);
            nib(&p[r * k / 2..], c) * cr::e4m3_to_f32(s[r * k / 16 + c / 16])
        }).collect()
    };
    let ex_w: Vec<(Vec<f32>, Vec<f32>)> = if fp4 {
        (0..E).map(|e| {
            let (g0, d0) = (e * 2 * I, e * H);
            (exact(&layer.gu_p[g0 * hp..(g0 + 2 * I) * hp], &layer.gu_s[g0 * hs..(g0 + 2 * I) * hs], 2 * I, H),
             exact(&layer.dn_p[d0 * ip..(d0 + H) * ip], &layer.dn_s[d0 * is..(d0 + H) * is], H, I))
        }).collect()
    } else {
        Vec::new()
    };
    let exact_dot = |x: &[f32], w: &[f32]| -> f32 { x.iter().zip(w).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32 };
    let dot = |x: &[f32], w: &[f32]| -> (f32, f32) {
        let mut acc = [0f32; 8];
        let mut mag = 0f32;
        for (i, (a, b)) in x.iter().zip(w).enumerate() {
            acc[i % 8] += a * b;
            mag += (a * b).abs();
        }
        (acc.iter().sum(), mag)
    };
    let exact_x = |q: &[u8], s: &[u8], k: usize| -> Vec<f32> { (0..k).map(|c| nib(q, c) * cr::e4m3_to_f32(s[c / 16])).collect() };
    struct RouteCheck {
        qbad: bool,
        abad: bool,
        gu: (Vec<f32>, Vec<f32>, Vec<f32>),
        y: (Vec<f32>, Vec<f32>, Vec<f32>),
    }
    // FP4: G0's per-expert gate/up GEMM (one `Raw` GEMM per expert over that expert's rows) on the same quantized
    // rows, for the grouped vs per-expert equivalence below.
    let mut gu_ref = vec![0f32; t * K * 2 * I];
    if fp4 {
        let s = stream();
        for e in 0..E {
            let routes: Vec<usize> = (0..t * K).filter(|&i| idx[i] as usize == e).collect();
            if routes.is_empty() {
                continue;
            }
            let n = routes.len();
            let xq: Vec<u8> = routes.iter().flat_map(|&i| {
                let tok = i / K;
                cr::quantize_row(&x[tok * H..(tok + 1) * H], layer.igs_gu[e]).0
            }).collect();
            let xs: Vec<u8> = routes.iter().flat_map(|&i| {
                let tok = i / K;
                cr::quantize_row(&x[tok * H..(tok + 1) * H], layer.igs_gu[e]).1
            }).collect();
            let g0 = e * 2 * I;
            let wp = up_u8_fp4(&layer.gu_p[g0 * hp..(g0 + 2 * I) * hp], &[2 * I, hp]);
            let ws = up_u8_e4m3(&layer.gu_s[g0 * hs..(g0 + 2 * I) * hs], &[2 * I, hs]);
            let alpha = RawAlpha::for_parts(layer.igs_gu[e], &[(I, layer.wgs_g[e]), (I, layer.wgs_u[e])]).unwrap();
            let tiles = sysone::engine::gemma4::kernels::gemm_tiles(2 * I, H, I).unwrap();
            let z = zeros::<bf16>(&[n, 2 * I]);
            nvfp4::gemm_raw_op(&up_u8_fp4(&xq, &[n, hp]), &up_u8_e4m3(&xs, &[n, hs]), &wp, &ws, alpha, z.clone(), tiles,
                               sms)
                .unwrap()
                .sync_on(&s)
                .unwrap();
            let z = host_bf(&z);
            for (j, &i) in routes.iter().enumerate() {
                gu_ref[i * 2 * I..(i + 1) * 2 * I].copy_from_slice(&z[j * 2 * I..(j + 1) * 2 * I]);
            }
        }
    }
    let checks: Vec<RouteCheck> = (0..r.inv.len()).into_par_iter().map(|i| {
        let row = r.inv[i] as usize;
        let (tok, e) = (i / K, idx[i] as usize);
        // Gather + quantize: byte-identical.
        let (p, s, xdq) = cr::quantize_row(&x[tok * H..(tok + 1) * H], layer.igs_gu[e]);
        let qbad = if bf16_cache {
            r.tdq[tok * H..(tok + 1) * H].iter().zip(&xdq).any(|(a, b)| a.to_bits() != b.to_bits())
        } else if shared {
            r.tq[tok * hp..(tok + 1) * hp] != p[..] || r.ts[tok * hs..(tok + 1) * hs] != s[..]
        } else {
            r.xq[row * hp..(row + 1) * hp] != p[..] || r.xs[row * hs..(row + 1) * hs] != s[..]
        };
        // Gate/up on the quantized row.
        let (wgu, wdn) = &deq[e];
        let got = &r.gu[row * 2 * I..(row + 1) * 2 * I];
        let (mut want, mut mag) = (Vec::with_capacity(2 * I), Vec::with_capacity(2 * I));
        let xe = if fp4 { exact_x(&p, &s, H) } else { Vec::new() };
        for c in 0..2 * I {
            let (d, m) = dot(&xdq, &wgu[c * H..(c + 1) * H]);
            mag.push(m);
            if fp4 {
                let al = if c < I { alpha(layer.igs_gu[e], layer.wgs_g[e]) } else { alpha(layer.igs_gu[e], layer.wgs_u[e]) };
                want.push(bf(exact_dot(&xe, &ex_w[e].0[c * H..(c + 1) * H]) * al));
            } else {
                want.push(bf(d));
            }
        }
        // GELU·mul + quantize of the GPU's gate/up row: byte-identical.
        let (ap, as_, adq_cpu) = cr::quantize_row(&cr::gelu_mul(got, I), layer.igs_dn[e]);
        let aq = &r.aq[row * ip..(row + 1) * ip];
        let asg = &r.as_[row * is..(row + 1) * is];
        let abad = if bf16_cache {
            r.adq[row * I..(row + 1) * I].iter().zip(&adq_cpu).any(|(a, b)| a.to_bits() != b.to_bits())
        } else {
            aq != &ap[..] || asg != &as_[..]
        };
        // Down on the GPU's quantized row.
        let adq = if bf16_cache { r.adq[row * I..(row + 1) * I].to_vec() } else { dequant_row(aq, asg, layer.igs_dn[e], I) };
        let ae = if fp4 { exact_x(aq, asg, I) } else { Vec::new() };
        let (mut ywant, mut ymag) = (Vec::with_capacity(H), Vec::with_capacity(H));
        for c in 0..H {
            let (d, m) = dot(&adq, &wdn[c * I..(c + 1) * I]);
            ymag.push(m);
            if fp4 {
                ywant.push(bf(exact_dot(&ae, &ex_w[e].1[c * I..(c + 1) * I]) * alpha(layer.igs_dn[e], layer.wgs_d[e])));
            } else {
                ywant.push(bf(d));
            }
        }
        RouteCheck { qbad, abad, gu: (got.to_vec(), want, mag), y: (r.y[row * H..(row + 1) * H].to_vec(), ywant, ymag) }
    }).collect();
    let qbad = checks.iter().filter(|c| c.qbad).count();
    let abad = checks.iter().filter(|c| c.abad).count();
    let cat = |f: &dyn Fn(&RouteCheck) -> &Vec<f32>| checks.iter().flat_map(|c| f(c).clone()).collect::<Vec<f32>>();
    let (gu_got, gu_want, gu_mag) = (cat(&|c| &c.gu.0), cat(&|c| &c.gu.1), cat(&|c| &c.gu.2));
    let (y_got, y_want, y_mag) = (cat(&|c| &c.y.0), cat(&|c| &c.y.1), cat(&|c| &c.y.2));
    println!("[{mode}] gather + quantize: {qbad} of {} rows differ from compressed-tensors", r.inv.len());
    println!("[{mode}] GELU·mul + quantize: {abad} of {} rows differ from compressed-tensors", r.inv.len());
    assert_eq!(qbad + abad, 0);
    let frac = if fp4 { 2f32.powi(-16) } else { 2f32.powi(-12) };
    assert_eq!(check_gemm(&format!("[{mode}] gate/up"), &gu_got, &gu_want, &gu_mag, frac), 0);
    if fp4 {
        let mut diff = 0usize;
        for (i, &row) in r.inv.iter().enumerate() {
            let row = row as usize;
            diff += (0..2 * I).filter(|&c| gu_ref[i * 2 * I + c].to_bits() != r.gu[row * 2 * I + c].to_bits()).count();
        }
        println!("[{mode}] grouped vs per-expert Raw FP4 GEMM (gate/up, tiles {:?}): {diff} of {} outputs differ",
                 sh.gate_up, t * K * 2 * I);
        assert_eq!(diff, 0);
    }
    assert_eq!(check_gemm(&format!("[{mode}] down"), &y_got, &y_want, &y_mag, frac), 0);

    // Combine: the fp32 sum in top-k order of the GPU's expert outputs, rounded once.
    let mut cbad = 0;
    for tok in 0..t {
        for c in 0..H {
            let mut acc = 0f32;
            for j in 0..K {
                acc += r.y[r.inv[tok * K + j] as usize * H + c] * w[tok * K + j];
            }
            if bf(acc).to_bits() != r.out[tok * H + c].to_bits() {
                cbad += 1;
            }
        }
    }
    println!("[{mode}] combine: {cbad} of {} outputs differ from the top-k-ordered fp32 sum", t * H);
    assert_eq!(cbad, 0);

    // Batch invariance: a prefix of the batch alone (the other tokens are padding), and the batch reversed.
    let t2 = 23;
    let r2 = run(&sh, &dl, fp4, &x, &idx, &w, t2, &sc);
    let same = (0..t2 * H).all(|i| r2.out[i].to_bits() == r.out[i].to_bits());
    let untouched = r2.out[t2 * H..].iter().all(|&v| v == -7.0);
    println!("[{mode}] first {t2} tokens alone: bit-identical {same}; padding rows untouched {untouched}");
    assert!(same && untouched);
    let rev = |v: &[f32], n: usize| v.chunks(n).rev().flatten().copied().collect::<Vec<f32>>();
    let xr = rev(&x, H);
    let ir: Vec<i32> = idx.chunks(K).rev().flatten().copied().collect();
    let wr = rev(&w, K);
    let r3 = run(&sh, &dl, fp4, &xr, &ir, &wr, t, &sc);
    let same = rev(&r3.out, H).iter().zip(&r.out).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("[{mode}] tokens reversed: bit-identical {same}");
    assert!(same);
}

#[test]
fn grouped_moe_qdq_matches_cpu() {
    check_mode(false, false, false);
}

/// The default QDQ path: cached dequantized bf16 weights, QDQ activations, bf16 grouped GEMMs.
#[test]
fn grouped_moe_bf16_cache_matches_cpu() {
    check_mode(false, true, true);
}

#[test]
fn grouped_moe_fp4_matches_cpu_and_per_expert() {
    check_mode(true, false, false);
}

/// The FP4 path with the real checkpoint's shared scales (one gate/up input scale per layer: one quantization per
/// token, quantized rows copied to the grouped layout; gate and up weight scales equal: BN 128).
#[test]
fn grouped_moe_fp4_shared_scales_matches_cpu_and_per_expert() {
    check_mode(true, true, false);
}

/// The dense MLP's GELU·mul + quantize with several rows per tile block: byte-identical to compressed-tensors' QDQ
/// of the CPU GELU·mul, for a row count that is not a multiple of the row block.
#[test]
fn dense_gelu_quant_rows_matches_cpu() {
    let mut rng = Rng(5);
    for &(t, i) in &[(37usize, 2112usize), (5, 704), (16, 64)] {
        let gu = rng.rows(t, 2 * i, 1.0);
        let igs = 63.0f32;
        let (q, s) = (zeros::<f4e2m1fnx2>(&[t, i / 2]), zeros::<f8e4m3fn>(&[t, i / 16]));
        moe::gelu_quant_rows(&q, &s, &up_bf(&gu, &[t, 2 * i]), igs, t).unwrap().sync_on(&stream()).unwrap();
        let (qh, sh) = (host_u8_fp4(&q), host_u8_e4m3(&s));
        let mut bad = 0;
        for r in 0..t {
            let (p, sc, _) = cr::quantize_row(&cr::gelu_mul(&gu[r * 2 * i..(r + 1) * 2 * i], i), igs);
            bad += (qh[r * i / 2..(r + 1) * i / 2] != p[..] || sh[r * i / 16..(r + 1) * i / 16] != sc[..]) as usize;
        }
        println!("gelu_quant_rows [{t}, {i}]: {bad} of {t} rows differ");
        assert_eq!(bad, 0);
    }
}

/// Timing of the grouped GEMM variants at groundhog-1's shapes (128 experts, top-8, `GEMM_BENCH_TOKENS` tokens,
/// default 16,384, random routing). Not a correctness test. Run on an idle GPU:
/// `scripts/gpu.sh cargo test --release --test gemma4_moe bench_grouped_gemms -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_grouped_gemms() {
    use sysone::kernels::gemma4::moe::MoeGemmTiles;
    let (e, k, h, i) = (128usize, 8usize, 2816usize, 704usize);
    let t: usize = std::env::var("GEMM_BENCH_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(16384);
    let sms = Context::new(0).unwrap().multiprocessor_count().unwrap() as usize;
    let _ = sms;
    let mut sh = MoeShape::new(e, k, h, i).unwrap();
    if let Some(b) = std::env::var("GEMM_BENCH_BLOCKS").ok().and_then(|v| v.parse().ok()) {
        sh.blocks = b;
    }
    if let Some(b) = std::env::var("GEMM_BENCH_BM").ok().and_then(|v| v.parse().ok()) {
        sh.bm = b;
    }
    println!("tile blocks {}, grouped rows padded to {}", sh.blocks, sh.bm);
    let mut rng = Rng(3);
    let s = stream();
    let rows = sh.rows(t);
    let mut idx = Vec::with_capacity(t * k);
    for _ in 0..t {
        let mut ex: Vec<i32> = (0..e as i32).collect();
        for j in 0..k {
            let r = j + (rng.next() as usize) % (e - j);
            ex.swap(j, r);
        }
        idx.extend_from_slice(&ex[..k]);
    }
    let bytes = |n: usize, rng: &mut Rng| (0..n).map(|_| (rng.next() & 0x77) as u8).collect::<Vec<u8>>();
    let sc = |n: usize| vec![0x38u8; n];
    let gu_p = up_u8_fp4(&bytes(e * 2 * i * h / 2, &mut rng), &[e * 2 * i, h / 2]);
    let gu_s = up_u8_e4m3(&sc(e * 2 * i * h / 16), &[e * 2 * i, h / 16]);
    let dn_p = up_u8_fp4(&bytes(e * h * i / 2, &mut rng), &[e * h, i / 2]);
    let dn_s = up_u8_e4m3(&sc(e * h * i / 16), &[e * h, i / 16]);
    let gu_b = up_bf(&vec![0.01; e * 2 * i * h], &[e * 2 * i, h]);
    let dn_b = up_bf(&vec![0.01; e * h * i], &[e * h, i]);
    let ones = up(vec![1.0f32; e], &[e]);
    let scr = Scratch::new(&sh, t);
    // Routing state from one full run (FP4, gathered).
    let mut dl_dummy = (zeros::<f32>(&[e]), ones.clone());
    dl_dummy.0 = up(vec![376.0f32; e], &[e]);
    let x = up_bf(&rng.rows(t, h, 1.0), &[t, h]);
    let idt = up(idx.clone(), &[t * k]);
    let wt = up(vec![0.125f32; t * k], &[t * k]);
    let header = up(vec![t as i32, 0, 0, 0, 0, 0, 0, 0], &[8]);
    let out = zeros::<bf16>(&[t, h]);
    let ex = MoeExperts {
        gu_packed: &gu_p, gu_scales: &gu_s, dn_packed: &dn_p, dn_scales: &dn_s, igs_gu: &dl_dummy.0, igs_dn: &ones,
        shared_igs_gu: Some(376.0), gemm: MoeNumerics::Fp4 { gu_lo: &ones, gu_hi: &ones, dn: &ones },
    };
    let tiles = scr.tiles();
    StreamOp(|cx: &cuda_async::device_operation::ExecutionContext| {
        moe::run_moe(cx, &sh, &x, &idt, &wt, &header, &out, &ex, &tiles, &|_| Ok(()))
            .map_err(|e| cuda_async::error::DeviceError::Anyhow(format!("{e:#}")))
    }).sync_on(&s).unwrap();
    let ntiles = host(&scr.ntiles)[0] as usize;
    let cnt_sum: i32 = host(&scr.cnt).iter().sum();
    println!("cnt sum {cnt_sum}, idx len {}, distinct experts used {}", idx.len(),
             idx.iter().collect::<std::collections::HashSet<_>>().len());
    let flop_gu = 2.0 * (t * k) as f64 * (2 * i) as f64 * h as f64;
    let flop_dn = 2.0 * (t * k) as f64 * h as f64 * i as f64;
    println!("T = {t}: {} routes, {ntiles} live tiles of {} ({} rows incl. padding)", t * k, sh.bm, ntiles * sh.bm);
    let time = |name: &str, flop: f64, f: &dyn Fn()| {
        f();
        s.synchronize().unwrap();
        let n = 5;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            f();
        }
        s.synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        println!("{name:<44} {ms:8.3} ms  {:6.1} TFLOP/s (routed rows)", flop / ms / 1e9);
    };
    let gu_bf = zeros::<bf16>(&[rows, 2 * i]);
    let x_rows_bf = up_bf(&vec![0.25; rows * h], &[rows, h]);
    let a_bf = up_bf(&vec![0.5; rows * i], &[rows, i]);
    let y_bf = zeros::<bf16>(&[rows, h]);
    for (bm, bn, bk) in [(128usize, 128usize, 128usize), (128, 256, 128), (128, 128, 256), (256, 128, 128)] {
        if (2 * i) % bn != 0 || h % bk != 0 { continue; }
        let tl = MoeGemmTiles { bm, bn, bk };
        if bm != sh.bm { continue; }
        time(&format!("fp4 grouped gate/up {bm}x{bn}x{bk}"), flop_gu, &|| {
            moe::moe_gemm_fp4(&scr.gu, &scr.xq, &scr.xs, &gu_p, &gu_s, &scr.tile_expert, &scr.ntiles, &ones, &ones, e,
                              2 * i, tl, sh.blocks).unwrap().sync_on(&s).unwrap();
        });
    }
    time("gather_q", 0.0, &|| {
        moe::moe_gather_q(&scr.xq, &scr.xs, &scr.tq, &scr.ts, &scr.perm, &scr.tile_expert, &scr.off, &scr.cnt, &scr.ntiles,
                          sh.bm)
            .unwrap().sync_on(&s).unwrap();
    });
    for (bm, bn, bk) in [(128usize, 128usize, 64usize), (128, 256, 64), (256, 128, 64), (128, 128, 32)] {
        if bm != sh.bm {
            continue;
        }
        let tl = MoeGemmTiles { bm, bn, bk };
        time(&format!("fp4 grouped down {bm}x{bn}x{bk}"), flop_dn, &|| {
            moe::moe_gemm_fp4(&scr.y, &scr.aq, &scr.as_, &dn_p, &dn_s, &scr.tile_expert, &scr.ntiles, &ones, &ones, e,
                              h, tl, sh.blocks).unwrap().sync_on(&s).unwrap();
        });
    }
    let cfgs: Vec<(usize, usize, usize)> = std::env::var("GEMM_BENCH_QDQ").unwrap_or("64,128,32".into())
        .split(';').map(|c| { let v: Vec<usize> = c.split(',').map(|x| x.parse().unwrap()).collect(); (v[0], v[1], v[2]) })
        .collect();
    for (bm, bn, bk) in cfgs {
        if bm != sh.bm {
            continue;
        }
        let tl = MoeGemmTiles { bm, bn, bk };
        time(&format!("bf16 grouped gate/up {bm}x{bn}x{bk}"), flop_gu, &|| {
            moe::moe_gemm_bf16(&gu_bf, &x_rows_bf, &gu_b, &scr.perm, &scr.off, &scr.cnt, &scr.tile_expert, &scr.ntiles, e,
                               false, tl, sh.blocks).unwrap().sync_on(&s).unwrap();
        });
        if std::env::var("GEMM_BENCH_SKIP_QDQ").is_ok() { continue; }
        time(&format!("qdq gate/up {bm}x{bn}x{bk}"), flop_gu, &|| {
            moe::moe_gemm_qdq(&scr.gu, &scr.xq, &scr.xs, &gu_p, &gu_s, &scr.tile_expert, &scr.ntiles, &ones, &ones, &ones,
                              e, 2 * i, tl, sh.blocks).unwrap().sync_on(&s).unwrap();
        });
        if i % bk == 0 {
            time(&format!("qdq down {bm}x{bn}x{bk}"), flop_dn, &|| {
                moe::moe_gemm_qdq(&scr.y, &scr.aq, &scr.as_, &dn_p, &dn_s, &scr.tile_expert, &scr.ntiles, &ones, &ones,
                                  &ones, e, h, tl, sh.blocks).unwrap().sync_on(&s).unwrap();
            });
            time(&format!("bf16 grouped down {bm}x{bn}x{bk}"), flop_dn, &|| {
                moe::moe_gemm_bf16(&y_bf, &a_bf, &dn_b, &scr.perm, &scr.off, &scr.cnt, &scr.tile_expert, &scr.ntiles, e,
                                   false, tl, sh.blocks).unwrap().sync_on(&s).unwrap();
            });
        }
    }
}

/// Routing over many tile blocks (more routes than one routing chunk): every route counted once.
#[test]
fn routing_counts_every_route() {
    let (e, k) = (128usize, 8usize);
    let sms = Context::new(0).unwrap().multiprocessor_count().unwrap() as usize;
    let _ = sms;
    let sh = MoeShape::new(e, k, 2816, 704).unwrap();
    let s = stream();
    let mut rng = Rng(9);
    for t in [100usize, 129, 1000, 4096, 16384] {
        let idx: Vec<i32> = (0..t * k).map(|_| (rng.next() % e as u64) as i32).collect();
        let idt = up(idx.clone(), &[t * k]);
        let header = up(vec![t as i32, 0, 0, 0, 0, 0, 0, 0], &[8]);
        let rows = sh.rows(t);
        let (counts, rank, inv) = (zeros::<i32>(&[e]), zeros::<i32>(&[t * k]), zeros::<i32>(&[t * k]));
        let (off, cnt, nt, te, perm) = (zeros::<i32>(&[e]), zeros::<i32>(&[e]), zeros::<i32>(&[1]),
                                        zeros::<i32>(&[rows / sh.bm]), zeros::<i32>(&[rows]));
        moe::fill_i32(&counts, 0).unwrap().sync_on(&s).unwrap();
        moe::moe_rank(&rank, &idt, &counts, &header, k).unwrap().sync_on(&s).unwrap();
        let c = host(&counts);
        moe::moe_offsets(&off, &cnt, &nt, &te, &counts, e, sh.bm).unwrap().sync_on(&s).unwrap();
        moe::moe_scatter(&inv, &perm, &idt, &rank, &off, &header, k).unwrap().sync_on(&s).unwrap();
        let want: Vec<i32> = (0..e).map(|x| idx.iter().filter(|&&v| v as usize == x).count() as i32).collect();
        let rk = host(&rank);
        let maxrank_ok = (0..t * k).all(|i| rk[i] < want[idx[i] as usize]);
        println!("T={t}: counts sum {} of {}; counts equal {}; ranks in range {maxrank_ok}; cnt equal {}", c.iter().sum::<i32>(),
                 t * k, c == want, host(&cnt) == want);
        let need: i32 = want.iter().map(|&c| (c as usize).div_ceil(sh.bm) as i32).sum();
        let te_h = host(&te);
        let live = te_h.iter().filter(|&&x| x >= 0).count() as i32;
        println!("  ntiles {} (want {need}), live tile map entries {live}", host(&nt)[0]);
        assert!(c == want && maxrank_ok && host(&nt)[0] == need && live == need);
    }
}
