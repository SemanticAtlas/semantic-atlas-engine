//! Tests use mathematical single-letter names (i, j, w, n) on purpose.
#![allow(
    clippy::many_single_char_names,
    clippy::type_complexity,
    clippy::float_cmp,
    missing_docs
)]
// Exact float comparisons are intended: weights are small integers, exactly representable.

use proptest::prelude::*;
use semantic_atlas_engine::graph::Csr;

fn rows(m: &Csr) -> Vec<Vec<(u32, f32)>> {
    (0..m.n())
        .map(|i| {
            let (t, w) = m.row(i);
            t.iter().copied().zip(w.iter().copied()).collect()
        })
        .collect()
}

fn weight(m: &Csr, i: usize, j: u32) -> f32 {
    let (t, w) = m.row(i);
    t.iter().position(|&x| x == j).map_or(0.0, |k| w[k])
}

#[test]
fn merges_duplicates_and_sorts_rows() {
    let m = Csr::from_triplets(3, &[0, 0, 0, 2], &[1, 1, 2, 0], &[2.0, 1.0, 1.0, 1.0]).unwrap();
    assert_eq!(
        rows(&m),
        vec![vec![(1, 3.0), (2, 1.0)], vec![], vec![(0, 1.0)]]
    );
    assert_eq!(m.offsets(), &[0, 2, 2, 3]);
}

#[test]
fn rejects_out_of_range_indices_and_mismatched_lengths() {
    assert!(Csr::from_triplets(2, &[0], &[2], &[1.0]).is_err());
    assert!(Csr::from_triplets(2, &[2], &[0], &[1.0]).is_err());
    assert!(Csr::from_triplets(2, &[0, 1], &[0], &[1.0]).is_err());
}

#[test]
fn rejects_non_finite_weights() {
    assert!(Csr::from_triplets(2, &[0], &[1], &[f32::NAN]).is_err());
    assert!(Csr::from_triplets(2, &[0], &[1], &[f32::INFINITY]).is_err());
}

#[test]
fn handles_the_empty_graph() {
    let m = Csr::from_triplets(0, &[], &[], &[]).unwrap();
    assert_eq!(m.n(), 0);
    assert_eq!(m.offsets(), &[0]);
}

fn graph() -> impl Strategy<Value = (usize, Vec<(u32, u32, f32)>)> {
    (1usize..30).prop_flat_map(|n| {
        let e = (0..n as u32, 0..n as u32, 1u8..6).prop_map(|(a, b, w)| (a, b, f32::from(w)));
        (Just(n), proptest::collection::vec(e, 0..120))
    })
}

fn build(n: usize, edges: &[(u32, u32, f32)]) -> Csr {
    let r: Vec<u32> = edges.iter().map(|e| e.0).collect();
    let c: Vec<u32> = edges.iter().map(|e| e.1).collect();
    let v: Vec<f32> = edges.iter().map(|e| e.2).collect();
    Csr::from_triplets(n, &r, &c, &v).unwrap()
}

proptest! {
    #[test]
    fn rows_are_sorted_unique_and_weight_is_preserved((n, edges) in graph()) {
        let m = build(n, &edges);
        prop_assert_eq!(m.offsets().len(), n + 1);
        for i in 0..n {
            let (t, _) = m.row(i);
            prop_assert!(t.windows(2).all(|w| w[0] < w[1]));
        }
        let expected: f64 = edges.iter().map(|e| f64::from(e.2)).sum();
        prop_assert!((m.total_weight() - expected).abs() < 1e-9);
    }

    #[test]
    fn does_not_depend_on_edge_order((n, edges) in graph()) {
        let mut reversed = edges.clone();
        reversed.reverse();
        prop_assert_eq!(build(n, &edges), build(n, &reversed));
    }

    #[test]
    fn transpose_is_an_involution((n, edges) in graph()) {
        let m = build(n, &edges);
        prop_assert_eq!(m.transpose().transpose(), m);
    }

    #[test]
    fn symmetrize_is_symmetric_without_self_loops((n, edges) in graph()) {
        let m = build(n, &edges);
        let s = m.symmetrize();
        for i in 0..n {
            prop_assert_eq!(weight(&s, i, i as u32), 0.0);
            for j in 0..n {
                if i == j { continue; }
                prop_assert_eq!(weight(&s, i, j as u32), weight(&s, j, i as u32));
                prop_assert_eq!(weight(&s, i, j as u32), weight(&m, i, j as u32) + weight(&m, j, i as u32));
            }
        }
    }

    #[test]
    fn relabelling_nodes_gives_an_isomorphic_graph((n, edges) in graph()) {
        let flip = |x: u32| (n as u32 - 1) - x;
        let relabelled: Vec<_> = edges.iter().map(|&(a, b, w)| (flip(a), flip(b), w)).collect();
        let m = build(n, &edges);
        let p = build(n, &relabelled);
        for i in 0..n {
            for j in 0..n as u32 {
                prop_assert_eq!(weight(&m, i, j), weight(&p, flip(i as u32) as usize, flip(j)));
            }
        }
    }
}
