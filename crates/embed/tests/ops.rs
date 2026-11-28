//! Elementwise functions, normalisation and attention of the encoders against float64 versions.
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    missing_docs
)]

use proptest::prelude::*;
use semantic_atlas_embed::ops;

fn lcg(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn erf64(x: f64) -> f64 {
    // Composite Simpson rule on [0, x]: error far below 1e-12 with 4000 intervals for |x| <= 6.
    let n = 4000;
    let h = x / f64::from(n);
    let f = |t: f64| (-t * t).exp();
    let mut sum = f(0.0) + f(x);
    for i in 1..n {
        sum += f(f64::from(i) * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    sum * h / 3.0 * 2.0 / std::f64::consts::PI.sqrt()
}

#[test]
fn exp_is_accurate_and_saturates() {
    let mut worst = 0f64;
    let mut x = -87.0f32;
    while x < 88.0 {
        let got = f64::from(ops::exp(x));
        let want = f64::from(x).exp();
        worst = worst.max(((got - want) / want).abs());
        x += 0.013;
    }
    assert!(worst < 3e-7, "relative error {worst}");
    assert_eq!(ops::exp(0.0), 1.0);
    assert!(ops::exp(-1000.0) >= 0.0 && ops::exp(-1000.0) < 1e-37);
    assert_eq!(ops::exp(f32::NEG_INFINITY), 0.0);
    assert!(ops::exp(100.0).is_finite());
}

#[test]
fn erf_and_gelu_are_accurate() {
    let mut worst = 0f64;
    for i in -6000..=6000 {
        let x = i as f32 * 1e-3;
        worst = worst.max((f64::from(ops::erf(x)) - erf64(f64::from(x))).abs());
    }
    assert!(worst < 4e-7, "erf abs error {worst}"); // about 3 ulp of 1.0
    let mut xs = lcg(1, 1000, 8.0);
    let want: Vec<f64> = xs
        .iter()
        .map(|&v| 0.5 * f64::from(v) * (1.0 + erf64(f64::from(v) / 2f64.sqrt())))
        .collect();
    ops::gelu(&mut xs);
    for (g, w) in xs.iter().zip(&want) {
        assert!(
            (f64::from(*g) - w).abs() < 3e-6 * (1.0 + w.abs()),
            "{g} vs {w}"
        );
    }
}

#[test]
fn tanh_gelu_and_silu_glu_match_their_definitions() {
    let xs = lcg(2, 999, 10.0);
    let mut t = xs.clone();
    ops::gelu_tanh(&mut t);
    for (g, &v) in t.iter().zip(&xs) {
        let v = f64::from(v);
        let w = 0.5
            * v
            * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044_715 * v.powi(3))).tanh());
        assert!(
            (f64::from(*g) - w).abs() < 3e-6 * (1.0 + w.abs()),
            "{g} vs {w}"
        );
    }
    let gate = lcg(3, 999, 2.0);
    let mut out = vec![0.0; 999];
    ops::silu_mul(&xs, &gate, &mut out);
    for i in 0..999 {
        let v = f64::from(xs[i]);
        let w = v / (1.0 + (-v).exp()) * f64::from(gate[i]);
        assert!((f64::from(out[i]) - w).abs() < 3e-6 * (1.0 + w.abs()));
    }
}

#[test]
fn softmax_sums_to_one_and_ignores_minus_infinity() {
    let mut s = lcg(4, 37, 30.0);
    s[3] = f32::NEG_INFINITY;
    let max = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let want: Vec<f64> = s.iter().map(|&v| f64::from(v - max).exp()).collect();
    let total: f64 = want.iter().sum();
    ops::softmax(&mut s);
    assert_eq!(s[3], 0.0);
    for (g, w) in s.iter().zip(&want) {
        assert!((f64::from(*g) - w / total).abs() < 1e-6);
    }
}

#[test]
fn layer_norm_matches_float64() {
    let (rows, h) = (5, 96);
    let x = lcg(5, rows * h, 4.0);
    let w = lcg(6, h, 1.0);
    let b = lcg(7, h, 0.5);
    for bias in [true, false] {
        let mut y = x.clone();
        ops::layer_norm(&mut y, h, &w, bias.then_some(&b[..]), 1e-5);
        for r in 0..rows {
            let row: Vec<f64> = x[r * h..(r + 1) * h]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let mean = row.iter().sum::<f64>() / h as f64;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / h as f64;
            for j in 0..h {
                let want = (row[j] - mean) / (var + 1e-5).sqrt() * f64::from(w[j])
                    + if bias { f64::from(b[j]) } else { 0.0 };
                assert!((f64::from(y[r * h + j]) - want).abs() < 2e-5, "{r} {j}");
            }
        }
    }
}

fn attention64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    stride: usize,
    seq: usize,
    heads: usize,
    d: usize,
    window: Option<usize>,
) -> Vec<f64> {
    let mut out = vec![0f64; seq * heads * d];
    for h in 0..heads {
        for i in 0..seq {
            let mut s: Vec<f64> = (0..seq)
                .map(|j| {
                    if window.is_some_and(|w| i.abs_diff(j) > w) {
                        return f64::NEG_INFINITY;
                    }
                    (0..d)
                        .map(|e| {
                            f64::from(q[i * stride + h * d + e])
                                * f64::from(k[j * stride + h * d + e])
                        })
                        .sum::<f64>()
                        / (d as f64).sqrt()
                })
                .collect();
            let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = s
                .iter_mut()
                .map(|x| {
                    *x = (*x - max).exp();
                    *x
                })
                .sum();
            for e in 0..d {
                out[i * heads * d + h * d + e] = (0..seq)
                    .map(|j| s[j] / total * f64::from(v[j * stride + h * d + e]))
                    .sum();
            }
        }
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn attention_matches_float64(seq in 1usize..40, heads in 1usize..4, dh in 1usize..5, w in prop::option::of(0usize..6), seed in any::<u64>()) {
        let d = 8 * dh;
        let stride = 3 * heads * d; // q, k, v packed in one row, as ModernBERT's Wqkv output
        let qkv = lcg(seed, seq * stride, 2.0);
        let (q, k, v) = (&qkv[..], &qkv[heads * d..], &qkv[2 * heads * d..]);
        let mut out = vec![f32::NAN; seq * heads * d];
        ops::attention(q, k, v, stride, seq, heads, d, w, &mut out, &mut ops::AttentionScratch::default());
        let want = attention64(q, k, v, stride, seq, heads, d, w);
        for (g, w) in out.iter().zip(&want) {
            prop_assert!((f64::from(*g) - w).abs() < 2e-5, "{} vs {}", g, w);
        }
    }

    #[test]
    fn q8_attention_stays_close_to_float64(seq in 1usize..100, heads in 1usize..3, seed in any::<u64>()) {
        let d = 32;
        let stride = 3 * heads * d;
        let qkv = lcg(seed, seq * stride, 2.0);
        let (q, k, v) = (&qkv[..], &qkv[heads * d..], &qkv[2 * heads * d..]);
        let mut out = vec![f32::NAN; seq * heads * d];
        ops::attention_q8(q, k, v, stride, seq, heads, d, &mut out, &mut ops::Q8AttentionScratch::default());
        let want = attention64(q, k, v, stride, seq, heads, d, None);
        // Values are within [-2, 2]: 8-bit products keep the outputs within 2 % of that range.
        for (g, w) in out.iter().zip(&want) {
            prop_assert!((f64::from(*g) - w).abs() < 0.04, "{} vs {}", g, w);
        }
    }

    #[test]
    fn rope_rotates_halves(seq in 1usize..20, heads in 1usize..3, seed in any::<u64>()) {
        let d = 8;
        let stride = heads * d + 5;
        let theta = 10_000.0;
        let table = ops::RopeTable::new(theta, d, 32);
        let x = lcg(seed, seq * stride, 1.0);
        let mut y = x.clone();
        table.apply(&mut y, stride, seq, heads);
        for t in 0..seq {
            for h in 0..heads {
                for i in 0..d / 2 {
                    let f = t as f64 / theta.powf((2 * i) as f64 / d as f64);
                    let (a, b) = (f64::from(x[t * stride + h * d + i]), f64::from(x[t * stride + h * d + i + d / 2]));
                    let ya = a * f.cos() - b * f.sin();
                    let yb = b * f.cos() + a * f.sin();
                    prop_assert!((f64::from(y[t * stride + h * d + i]) - ya).abs() < 1e-6);
                    prop_assert!((f64::from(y[t * stride + h * d + i + d / 2]) - yb).abs() < 1e-6);
                }
            }
            // Bytes outside the heads are untouched.
            prop_assert_eq!(&y[t * stride + heads * d..(t + 1) * stride], &x[t * stride + heads * d..(t + 1) * stride]);
        }
    }
}

#[test]
fn rms_norm_matches_float64() {
    let (rows, h) = (6, 128);
    let x = lcg(11, rows * h, 3.0);
    let w = lcg(12, h, 1.0);
    let mut y = x.clone();
    ops::rms_norm(&mut y, h, &w, 1e-6);
    for r in 0..rows {
        let row: Vec<f64> = x[r * h..(r + 1) * h]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let ms = row.iter().map(|v| v * v).sum::<f64>() / h as f64;
        for j in 0..h {
            let want = row[j] / (ms + 1e-6).sqrt() * f64::from(w[j]);
            assert!((f64::from(y[r * h + j]) - want).abs() < 2e-5, "{r} {j}");
        }
    }
}

/// Causal attention with grouped key and value heads, in float64: query head `h` uses key
/// head `h / (heads / kv_heads)`, token `i` sees tokens `0..=i`.
fn causal_gqa64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
) -> Vec<f64> {
    let group = heads / kv_heads;
    let mut out = vec![0f64; seq * heads * d];
    for h in 0..heads {
        let g = h / group;
        for i in 0..seq {
            let mut s: Vec<f64> = (0..=i)
                .map(|j| {
                    (0..d)
                        .map(|e| {
                            f64::from(q[i * heads * d + h * d + e])
                                * f64::from(k[j * kv_heads * d + g * d + e])
                        })
                        .sum::<f64>()
                        / (d as f64).sqrt()
                })
                .collect();
            let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = s
                .iter_mut()
                .map(|x| {
                    *x = (*x - max).exp();
                    *x
                })
                .sum();
            for e in 0..d {
                out[i * heads * d + h * d + e] = (0..=i)
                    .map(|j| s[j] / total * f64::from(v[j * kv_heads * d + g * d + e]))
                    .sum();
            }
        }
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn causal_gqa_attention_matches_float64(seq in 1usize..30, kv_heads in 1usize..3, group in 1usize..4, big in any::<bool>(), seed in any::<u64>()) {
        let d = if big { 128 } else { 16 };
        let heads = kv_heads * group;
        let q = lcg(seed, seq * heads * d, 1.0);
        let k = lcg(seed ^ 1, seq * kv_heads * d, 1.0);
        let v = lcg(seed ^ 2, seq * kv_heads * d, 2.0);
        let mut out = vec![f32::NAN; seq * heads * d];
        ops::causal_attention(&q, &k, &v, seq, heads, kv_heads, d, &mut out, &mut ops::AttentionScratch::default());
        let want = causal_gqa64(&q, &k, &v, seq, heads, kv_heads, d);
        for (g, w) in out.iter().zip(&want) {
            prop_assert!((f64::from(*g) - w).abs() < 2e-5, "{} vs {}", g, w);
        }
    }
}
