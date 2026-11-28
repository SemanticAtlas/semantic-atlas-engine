//! Q8_0 x Q8 matrix product: every code path must give exactly the naive reference.
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    missing_docs
)] // bitwise equality is the property under test

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use proptest::prelude::*;
use semantic_atlas_embed::kernel::{self, Path, Scratch};
use semantic_atlas_embed::q8::{self, Q8View};

fn quantize_matrix(w: &[f32], cols: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in w.chunks(cols) {
        q8::quantize_row(row, &mut out);
    }
    out
}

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

#[test]
fn quantize_row_matches_candle_q8_0() {
    let x = lcg(7, 4 * 96, 3.0);
    let ours = quantize_matrix(&x, 96);
    let t = Tensor::from_vec(x, (4, 96), &Device::Cpu).unwrap();
    let theirs = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();
    assert_eq!(ours, theirs.data().unwrap().as_ref());
}

#[test]
fn dequantize_row_matches_candle_q8_0() {
    let x = lcg(8, 2 * 64, 0.5);
    let bytes = quantize_matrix(&x, 64);
    let mut ours = vec![0.0; 128];
    q8::dequantize_row(&bytes, &mut ours);
    let t = Tensor::from_vec(x, (2, 64), &Device::Cpu).unwrap();
    let theirs = QTensor::quantize(&t, GgmlDType::Q8_0)
        .unwrap()
        .dequantize(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(ours, theirs);
}

#[test]
fn fast_half_conversion_is_exact_for_finite_values() {
    for bits in 0..=u16::MAX {
        let h = half::f16::from_bits(bits);
        if h.is_finite() {
            assert_eq!(
                q8::f16_to_f32(bits).to_bits(),
                h.to_f32().to_bits(),
                "{bits:#06x}"
            );
        }
    }
}

#[test]
fn view_validates_shapes() {
    let bytes = quantize_matrix(&lcg(1, 64, 1.0), 64);
    assert!(Q8View::new(&bytes, 1, 64).is_ok());
    assert!(Q8View::new(&bytes, 2, 64).is_err());
    assert!(Q8View::new(&bytes, 2, 32).is_ok());
    assert!(Q8View::new(&bytes, 1, 48).is_err());
}

#[test]
fn reference_is_close_to_the_float_product() {
    let (m, n, k) = (5, 7, 96);
    let x = lcg(2, m * k, 1.0);
    let w = lcg(3, n * k, 0.2);
    let bytes = quantize_matrix(&w, k);
    let view = Q8View::new(&bytes, n, k).unwrap();
    let mut got = vec![0.0; m * n];
    kernel::matmul_reference(&x, m, view, &mut got);
    let mut deq = vec![0.0; n * k];
    q8::dequantize_row(&bytes, &mut deq);
    for t in 0..m {
        for c in 0..n {
            let exact: f32 = (0..k).map(|j| x[t * k + j] * deq[c * k + j]).sum();
            let err = (got[t * n + c] - exact).abs();
            assert!(err < 0.02, "({t}, {c}): {} vs {exact}", got[t * n + c]);
        }
    }
}

#[test]
fn zero_rows_and_zero_inputs_give_zero() {
    let (m, n, k) = (3, 5, 64);
    let mut w = lcg(4, n * k, 1.0);
    w[k..2 * k].fill(0.0); // a weight row of zeros: scale 0
    let bytes = quantize_matrix(&w, k);
    let view = Q8View::new(&bytes, n, k).unwrap();
    let mut x = lcg(5, m * k, 1.0);
    x[..k].fill(0.0); // a token of zeros
    let mut reference = vec![1.0; m * n];
    kernel::matmul_reference(&x, m, view, &mut reference);
    for path in Path::all() {
        let mut got = vec![1.0; m * n];
        kernel::matmul_with(*path, &x, m, view, &mut got, &mut Scratch::default());
        assert_eq!(got, reference, "{path:?}");
    }
    assert!(reference[..n].iter().all(|&v| v == 0.0));
    assert!((0..m).all(|t| reference[t * n + 1] == 0.0));
}

#[test]
fn scratch_is_reusable_across_shapes() {
    let mut scratch = Scratch::default();
    for (m, n, kb) in [(9, 13, 3), (1, 4, 1), (70, 6, 2), (2, 1, 5)] {
        let k = 32 * kb;
        let x = lcg(m as u64, m * k, 2.0);
        let bytes = quantize_matrix(&lcg(n as u64 + 100, n * k, 1.0), k);
        let view = Q8View::new(&bytes, n, k).unwrap();
        let mut reference = vec![0.0; m * n];
        kernel::matmul_reference(&x, m, view, &mut reference);
        let mut got = vec![0.0; m * n];
        kernel::matmul(&x, m, view, &mut got, &mut scratch);
        assert_eq!(got, reference, "m={m} n={n} k={k}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn every_path_equals_the_reference(
        m in 1usize..80,
        n in 1usize..23,
        kb in 1usize..9,
        seed in any::<u64>(),
        xscale in prop::sample::select(vec![1e-3f32, 0.7, 30.0]),
        wscale in prop::sample::select(vec![1e-2f32, 0.3, 4.0]),
    ) {
        let k = 32 * kb;
        let x = lcg(seed, m * k, xscale);
        let bytes = quantize_matrix(&lcg(seed ^ 0x5eed, n * k, wscale), k);
        let view = Q8View::new(&bytes, n, k).unwrap();
        let mut reference = vec![0.0; m * n];
        kernel::matmul_reference(&x, m, view, &mut reference);
        for path in Path::all() {
            let mut got = vec![f32::NAN; m * n];
            kernel::matmul_with(*path, &x, m, view, &mut got, &mut Scratch::default());
            prop_assert_eq!(&got, &reference, "{:?}", path);
        }
    }

    #[test]
    fn activation_quantization_is_exact_per_block(seed in any::<u64>(), kb in 1usize..6) {
        let k = 32 * kb;
        let x = lcg(seed, 3 * k, 5.0);
        let (q, d) = kernel::quantize_activations_reference(&x, k);
        for (b, &scale) in d.iter().enumerate() {
            let block = &x[b * 32..(b + 1) * 32];
            let amax = block.iter().fold(0f32, |a, v| a.max(v.abs()));
            prop_assert_eq!(scale, amax / 127.0);
            for j in 0..32 {
                let v = q[b * 32 + j];
                prop_assert!((-127..=127).contains(&v));
                prop_assert!((f32::from(v) * scale - block[j]).abs() <= scale * 0.5 + 1e-6);
            }
        }
    }
}
