//! The deterministic exp and ln against the platform's math library.
#![allow(missing_docs, clippy::float_cmp)]

use proptest::prelude::*;
use semantic_atlas_engine::detmath::{exp, ln};

/// Distance in units in the last place between two finite positive or negative floats.
fn ulps(a: f64, b: f64) -> u64 {
    let key = |x: f64| {
        let bits = x.to_bits().cast_signed();
        if bits < 0 { i64::MIN - bits } else { bits }
    };
    key(a).abs_diff(key(b))
}

#[test]
fn special_values() {
    assert_eq!(exp(0.0), 1.0);
    assert_eq!(exp(f64::NEG_INFINITY), 0.0);
    assert_eq!(exp(f64::INFINITY), f64::INFINITY);
    assert!(exp(f64::NAN).is_nan());
    assert_eq!(exp(710.0), f64::INFINITY);
    assert_eq!(exp(-746.0), 0.0);
    assert!(exp(-740.0) > 0.0, "subnormal results are kept");
    assert_eq!(ln(1.0), 0.0);
    assert_eq!(ln(0.0), f64::NEG_INFINITY);
    assert!(ln(-1.0).is_nan());
    assert!(ln(f64::NAN).is_nan());
    assert_eq!(ln(f64::INFINITY), f64::INFINITY);
    assert_eq!(ln(core::f64::consts::E), 1.0);
    assert!(ulps(ln(f64::MIN_POSITIVE / 8.0), (f64::MIN_POSITIVE / 8.0).ln()) <= 1);
}

#[test]
fn integers_used_by_the_measures_are_within_one_ulp() {
    for k in 1..200_000u32 {
        let x = f64::from(k);
        assert!(ulps(ln(x), x.ln()) <= 1, "ln({k})");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(20_000))]

    #[test]
    fn exp_is_within_one_ulp(x in -745.0f64..709.0) {
        let (a, b) = (exp(x), x.exp());
        prop_assert!(ulps(a, b) <= 1, "exp({x}) = {a} vs {b}");
    }

    #[test]
    fn exp_small_arguments(x in -2.0f64..2.0) {
        prop_assert!(ulps(exp(x), x.exp()) <= 1);
    }

    #[test]
    fn ln_is_within_one_ulp(x in 1e-300f64..1e300) {
        prop_assert!(ulps(ln(x), x.ln()) <= 1);
    }

    #[test]
    fn ln_near_one(x in 0.5f64..2.0) {
        prop_assert!(ulps(ln(x), x.ln()) <= 1);
    }
}
