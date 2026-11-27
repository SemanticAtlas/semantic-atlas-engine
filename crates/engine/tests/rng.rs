//! Tests use mathematical single-letter names (i, j, w, n) on purpose.
#![allow(
    clippy::many_single_char_names,
    clippy::type_complexity,
    clippy::float_cmp,
    missing_docs
)]
// Exact float comparisons are intended: weights are small integers, exactly representable.

use proptest::prelude::*;
use semantic_atlas_engine::rng::Rng;

#[test]
fn matches_reference_implementation_for_state_1_2_3_4() {
    let mut rng = Rng::from_state([1, 2, 3, 4]).unwrap();
    let out: Vec<u32> = (0..6).map(|_| rng.next_u32()).collect();
    assert_eq!(
        out,
        [
            11520,
            0,
            5_927_040,
            70_819_200,
            2_031_721_883,
            1_637_235_492
        ]
    );
}

/// Same seeds, states and outputs as the TypeScript implementation of @semanticatlas/core.
#[test]
fn matches_the_typescript_implementation() {
    let cases: [(u32, [u32; 4], [u32; 4], [u32; 3]); 4] = [
        (
            0,
            [1_684_164_658, 3_653_269_916, 2_939_563_536, 2_141_751_570],
            [1_789_933_344, 44_971_166, 2_521_387_044, 3_848_737_593],
            [114, 105, 38],
        ),
        (
            42,
            [551_831_576, 144_025_891, 322_543_647, 3_034_809_370],
            [660_444_221, 3_652_823_732, 77_672_526, 910_233_633],
            [756, 677, 64],
        ),
        (
            u32::MAX,
            [3_950_124_170, 4_293_442_868, 1_302_505_678, 2_762_329_221],
            [4_104_197_751, 1_825_856_343, 1_152_209_388, 2_427_537_429],
            [430, 610, 276],
        ),
        (
            2_147_483_647,
            [4_248_582_883, 4_262_198_461, 1_289_980_769, 2_026_769_080],
            [230_072_531, 684_329_983, 4_262_003_541, 2_574_601_272],
            [555, 974, 511],
        ),
    ];
    for (seed, state, u32s, ints) in cases {
        let mut rng = Rng::new(seed);
        assert_eq!(rng.state(), state, "state for seed {seed}");
        let got: Vec<u32> = (0..4).map(|_| rng.next_u32()).collect();
        assert_eq!(got, u32s, "outputs for seed {seed}");
        let got: Vec<u64> = (0..3).map(|_| rng.below(1000)).collect();
        assert_eq!(got, ints.map(u64::from), "integers for seed {seed}");
    }
}

#[test]
fn rejects_the_all_zero_state() {
    assert!(Rng::from_state([0, 0, 0, 0]).is_err());
}

#[test]
fn draws_roughly_uniform_integers() {
    let mut rng = Rng::new(7);
    let mut counts = [0u32; 10];
    let draws = 100_000;
    for _ in 0..draws {
        counts[rng.below(10) as usize] += 1;
    }
    let expected = f64::from(draws) / 10.0;
    let chi2: f64 = counts
        .iter()
        .map(|&c| (f64::from(c) - expected).powi(2) / expected)
        .sum();
    assert!(chi2 < 27.88, "chi2 = {chi2}"); // 0.999 quantile, 9 degrees of freedom
}

#[test]
fn resumes_from_a_saved_state() {
    let mut rng = Rng::new(99);
    rng.next_u32();
    let saved = rng.state();
    let next = rng.next_u32();
    assert_eq!(Rng::from_state(saved).unwrap().next_u32(), next);
}

proptest! {
    #[test]
    fn is_deterministic(seed: u32) {
        let mut a = Rng::new(seed);
        let mut b = Rng::new(seed);
        for _ in 0..50 { prop_assert_eq!(a.next_u32(), b.next_u32()); }
    }

    #[test]
    fn floats_are_in_unit_interval(seed: u32) {
        let mut rng = Rng::new(seed);
        for _ in 0..50 {
            let x = rng.next_f64();
            prop_assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn integers_are_below_the_bound(seed: u32, n in 1u64..=(1u64 << 32)) {
        let mut rng = Rng::new(seed);
        for _ in 0..20 { prop_assert!(rng.below(n) < n); }
    }

    #[test]
    fn shuffle_is_a_deterministic_permutation(seed: u32, values in proptest::collection::vec(any::<i32>(), 0..50)) {
        let mut a = values.clone();
        let mut b = values.clone();
        Rng::new(seed).shuffle(&mut a);
        Rng::new(seed).shuffle(&mut b);
        prop_assert_eq!(&a, &b);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        let mut expected = values.clone();
        expected.sort_unstable();
        prop_assert_eq!(sorted, expected);
    }
}
