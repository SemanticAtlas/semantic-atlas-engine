//! Exact k nearest neighbours: equality with a naive search, ties, determinism, symmetrisation.
#![allow(clippy::float_cmp, clippy::many_single_char_names, missing_docs)]

use proptest::prelude::*;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::knn::{
    self, ExactSearch, KnnLists, NeighbourSearch, Path, Symmetrization, VectorSet,
};
use semantic_atlas_engine::rng::Rng;

/// Naive O(n^2) search with the canonical dot product and a full sort.
fn naive(v: &VectorSet<'_>, k: usize) -> (Vec<u32>, Vec<f32>) {
    let n = v.n();
    let k = k.min(n.saturating_sub(1));
    let mut ids = Vec::new();
    let mut sims = Vec::new();
    for i in 0..n {
        let mut row: Vec<(f32, u32)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (knn::dot(v.row(i), v.row(j)), j as u32))
            .collect();
        row.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(s, j) in &row[..k] {
            ids.push(j);
            sims.push(s);
        }
    }
    (ids, sims)
}

fn random_unit(n: usize, dims: usize, seed: u32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut data: Vec<f32> = (0..n * dims)
        .map(|_| (rng.next_f64() * 2.0 - 1.0) as f32)
        .collect();
    for row in data.chunks_mut(dims) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in row {
            *x /= norm;
        }
    }
    data
}

fn vectors() -> impl Strategy<Value = (usize, usize, Vec<f32>, usize)> {
    (1usize..48, 1usize..19, 1usize..12).prop_flat_map(|(n, dims, k)| {
        // Small integers: many exact ties between similarities.
        let values = proptest::collection::vec((-2i8..=2).prop_map(f32::from), n * dims);
        (Just(n), Just(dims), values, Just(k))
    })
}

proptest! {
    #[test]
    fn equals_a_naive_search_ties_included((n, dims, data, k) in vectors()) {
        let v = VectorSet::new(&data, n, dims).unwrap();
        let (ids, sims) = naive(&v, k);
        for &path in Path::all() {
            let lists = ExactSearch::with_path(path).all_knn(&v, k).unwrap();
            prop_assert_eq!(lists.k(), k.min(n - 1));
            prop_assert_eq!(lists.ids(), &ids[..]);
            prop_assert_eq!(lists.similarities(), &sims[..]);
        }
    }

    #[test]
    fn dot_is_symmetric_bit_for_bit(a in proptest::collection::vec(-1.0f32..1.0, 0..70), seed in any::<u32>()) {
        let mut rng = Rng::new(seed);
        let b: Vec<f32> = a.iter().map(|_| (rng.next_f64() - 0.5) as f32).collect();
        prop_assert_eq!(knn::dot(&a, &b).to_bits(), knn::dot(&b, &a).to_bits());
    }
}

#[test]
fn matches_the_naive_search_on_real_sized_unit_vectors() {
    // Large enough for several blocks of the kernel, with odd sizes for the tails.
    let (n, dims) = (301, 37);
    let data = random_unit(n, dims, 5);
    let v = VectorSet::new(&data, n, dims).unwrap();
    let (ids, sims) = naive(&v, 9);
    let lists = ExactSearch::default().all_knn(&v, 9).unwrap();
    assert_eq!(lists.ids(), &ids[..]);
    assert_eq!(lists.similarities(), &sims[..]);
}

#[test]
fn is_deterministic() {
    let data = random_unit(200, 24, 11);
    let v = VectorSet::new(&data, 200, 24).unwrap();
    let a = ExactSearch::default().all_knn(&v, 7).unwrap();
    let b = ExactSearch::default().all_knn(&v, 7).unwrap();
    assert_eq!(a, b);
}

#[test]
fn neighbours_are_sorted_by_similarity_then_index() {
    // Four identical vectors and one other: every tie is broken by the lower index.
    let data = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let v = VectorSet::new(&data, 5, 2).unwrap();
    let lists = ExactSearch::default().all_knn(&v, 3).unwrap();
    assert_eq!(lists.neighbours(0), &[1, 2, 3]);
    assert_eq!(lists.neighbours(2), &[0, 1, 3]);
    assert_eq!(lists.neighbours(4), &[0, 1, 2]);
    assert_eq!(lists.similarities_of(4), &[0.0, 0.0, 0.0]);
}

#[test]
fn k_is_capped_at_n_minus_one_and_must_be_positive() {
    let data = random_unit(4, 3, 1);
    let v = VectorSet::new(&data, 4, 3).unwrap();
    assert_eq!(ExactSearch::default().all_knn(&v, 10).unwrap().k(), 3);
    assert!(ExactSearch::default().all_knn(&v, 0).is_err());
    let one = VectorSet::new(&data[..3], 1, 3).unwrap();
    let lists = ExactSearch::default().all_knn(&one, 5).unwrap();
    assert_eq!((lists.n(), lists.k()), (1, 0));
    let empty = VectorSet::new(&[], 0, 3).unwrap();
    assert_eq!(ExactSearch::default().all_knn(&empty, 5).unwrap().n(), 0);
}

#[test]
fn rejects_invalid_vectors() {
    assert!(VectorSet::new(&[1.0, 2.0, 3.0], 2, 2).is_err());
    assert!(VectorSet::new(&[1.0, f32::NAN], 1, 2).is_err());
    assert!(VectorSet::new(&[1.0, f32::INFINITY], 1, 2).is_err());
    assert!(VectorSet::new(&[], 0, 0).is_err());
}

#[test]
fn default_k_is_the_clamped_square_root() {
    assert_eq!(knn::default_k(0), 5);
    assert_eq!(knn::default_k(10), 5);
    assert_eq!(knn::default_k(49), 7);
    assert_eq!(knn::default_k(56), 7); // sqrt = 7.48
    assert_eq!(knn::default_k(57), 8); // sqrt = 7.55
    assert_eq!(knn::default_k(100), 10);
    assert_eq!(knn::default_k(5_000), 15);
    assert_eq!(knn::default_k(1_000_000), 15);
}

#[test]
fn directed_graph_has_similarities_as_weights() {
    let data = random_unit(30, 8, 3);
    let v = VectorSet::new(&data, 30, 8).unwrap();
    let lists = ExactSearch::default().all_knn(&v, 4).unwrap();
    let g = lists.to_csr();
    assert_eq!((g.n(), g.nnz()), (30, 120));
    for i in 0..30 {
        let (t, w) = g.row(i);
        assert!(t.windows(2).all(|p| p[0] < p[1]));
        for (&j, &s) in t.iter().zip(w) {
            let r = lists.neighbours(i).iter().position(|&x| x == j).unwrap();
            assert_eq!(lists.similarities_of(i)[r], s);
        }
    }
}

fn csr(n: usize, edges: &[(u32, u32, f32)]) -> Csr {
    let r: Vec<u32> = edges.iter().map(|e| e.0).collect();
    let c: Vec<u32> = edges.iter().map(|e| e.1).collect();
    let w: Vec<f32> = edges.iter().map(|e| e.2).collect();
    Csr::from_triplets(n, &r, &c, &w).unwrap()
}

#[test]
fn union_and_mutual_symmetrisation() {
    // 0 -> 1 and 1 -> 0 (mutual, weights 0.9 and 0.8), 0 -> 2 only, 2 -> 2 (self-loop, dropped).
    let g = csr(3, &[(0, 1, 0.9), (1, 0, 0.8), (0, 2, 0.5), (2, 2, 1.0)]);
    let u = knn::symmetrize(&g, Symmetrization::Union);
    assert_eq!(
        u,
        csr(3, &[(0, 1, 0.9), (1, 0, 0.9), (0, 2, 0.5), (2, 0, 0.5)])
    );
    let m = knn::symmetrize(&g, Symmetrization::Mutual);
    assert_eq!(m, csr(3, &[(0, 1, 0.8), (1, 0, 0.8)]));
}

#[test]
fn symmetric_knn_graphs_are_symmetric() {
    let data = random_unit(120, 16, 9);
    let v = VectorSet::new(&data, 120, 16).unwrap();
    let lists = ExactSearch::default().all_knn(&v, 6).unwrap();
    for mode in [Symmetrization::Union, Symmetrization::Mutual] {
        let s = lists.symmetric(mode);
        assert_eq!(s, s.transpose());
    }
    // Every node keeps at least its k neighbours in the union.
    let u = lists.symmetric(Symmetrization::Union);
    assert!((0..120).all(|i| u.row(i).0.len() >= 6));
}

#[test]
fn lists_can_be_built_from_an_external_index() {
    let lists = KnnLists::from_parts(3, 1, vec![1, 0, 1], vec![0.5, 0.5, 0.25]).unwrap();
    assert_eq!(lists.neighbours(2), &[1]);
    assert!(KnnLists::from_parts(3, 1, vec![1, 0], vec![0.5, 0.5]).is_err());
    assert!(KnnLists::from_parts(2, 1, vec![0, 0], vec![0.5, 0.5]).is_err()); // self
    assert!(KnnLists::from_parts(2, 1, vec![1, 5], vec![0.5, 0.5]).is_err()); // out of range
}
