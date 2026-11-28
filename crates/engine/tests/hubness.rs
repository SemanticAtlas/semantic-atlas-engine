//! Hubness: k-occurrence, skewness, and the three corrections on a hubby synthetic dataset.
#![allow(clippy::float_cmp, clippy::many_single_char_names, missing_docs)]

use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::hubness::{self, HubCorrection};
use semantic_atlas_engine::knn::{ExactSearch, NeighbourSearch, VectorSet};
use semantic_atlas_engine::rng::Rng;

/// Normalised i.i.d. Gaussian vectors around a common direction (`mean` on every coordinate):
/// in high dimension their kNN graph has strong hubs (Radovanovic et al., 2010). Centred
/// Gaussian vectors would be uniform on the sphere once normalised, without hubs.
fn gaussian_unit(n: usize, dims: usize, mean: f64, seed: u32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut data = Vec::with_capacity(n * dims);
    while data.len() < n * dims {
        let (u, v) = (1.0 - rng.next_f64(), rng.next_f64());
        let r = (-2.0 * u.ln()).sqrt();
        data.push((mean + r * (std::f64::consts::TAU * v).cos()) as f32);
        data.push((mean + r * (std::f64::consts::TAU * v).sin()) as f32);
    }
    data.truncate(n * dims);
    for row in data.chunks_mut(dims) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in row.iter_mut() {
            *x /= norm;
        }
    }
    data
}

fn csr(n: usize, edges: &[(u32, u32, f32)]) -> Csr {
    let r: Vec<u32> = edges.iter().map(|e| e.0).collect();
    let c: Vec<u32> = edges.iter().map(|e| e.1).collect();
    let w: Vec<f32> = edges.iter().map(|e| e.2).collect();
    Csr::from_triplets(n, &r, &c, &w).unwrap()
}

#[test]
fn k_occurrence_counts_the_lists_holding_each_node() {
    // Rows: 0 -> {1, 2}, 1 -> {2, 0}, 2 -> {1, 0} with distinct weights; 3 -> {2}.
    let g = csr(
        4,
        &[
            (0, 1, 0.9),
            (0, 2, 0.8),
            (1, 2, 0.7),
            (1, 0, 0.6),
            (2, 1, 0.5),
            (2, 0, 0.4),
            (3, 2, 0.3),
        ],
    );
    assert_eq!(hubness::k_occurrence(&g, 0), vec![2, 2, 3, 0]);
    // k = 1 keeps the best entry of each row only.
    assert_eq!(hubness::k_occurrence(&g, 1), vec![0, 2, 2, 0]);
}

#[test]
fn skewness_is_the_third_standardised_moment() {
    let s = hubness::skewness(&[1.0, 2.0, 3.0, 10.0]);
    assert!((s - 45.0 / 12.5f64.powf(1.5)).abs() < 1e-12);
    assert_eq!(hubness::skewness(&[3.0, 3.0, 3.0]), 0.0);
    assert_eq!(hubness::skewness(&[]), 0.0);
}

#[test]
fn report_summarises_the_counts() {
    let g = csr(3, &[(0, 1, 1.0), (2, 1, 1.0), (1, 0, 1.0)]);
    let h = hubness::hubness(&g, 0);
    assert_eq!(h.counts, vec![1, 2, 0]);
    assert_eq!((h.max, h.antihubs), (2, 1));
    assert!((h.mean - 1.0).abs() < 1e-12);
}

#[test]
fn corrections_reduce_hubness_on_gaussian_vectors() {
    let (n, dims, k) = (1500, 100, 10);
    let data = gaussian_unit(n, dims, 1.0, 42);
    let v = VectorSet::new(&data, n, dims).unwrap();
    let knn = ExactSearch::default().all_knn(&v, k).unwrap().to_csr();
    let candidates = ExactSearch::default()
        .all_knn(&v, hubness::CANDIDATE_FACTOR * k)
        .unwrap()
        .to_csr();
    let base = hubness::hubness(&knn, k).skewness;
    assert!(base > 2.0, "the dataset should be hubby, skewness {base}");
    for method in [
        HubCorrection::Mutual,
        HubCorrection::SharedNeighbours,
        HubCorrection::LocalScaling,
    ] {
        let g = hubness::correct_hubs(&candidates, k, method);
        assert_eq!(
            g.symmetric,
            g.symmetric.transpose(),
            "{method:?} must be symmetric"
        );
        assert!(g.symmetric.weights().iter().all(|w| w.is_finite()));
        assert!((0..n).all(|i| g.directed.row(i).0.len() <= k));
        let s = hubness::hubness(&g.directed, k).skewness;
        println!("{method:?}: skewness {base:.3} -> {s:.3}");
        assert!(s < base * 0.6, "{method:?}: skewness {base} -> {s}");
    }
    // Without extra candidates, re-ranking cannot change who is listed.
    let same = hubness::correct_hubs(&knn, k, HubCorrection::LocalScaling);
    assert_eq!(
        hubness::hubness(&same.directed, k).counts,
        hubness::hubness(&knn, k).counts
    );
}

#[test]
fn mutual_keeps_pairs_listed_both_ways() {
    let knn = csr(
        3,
        &[
            (0, 1, 0.9),
            (1, 0, 0.9),
            (2, 0, 0.5),
            (0, 2, 0.5),
            (1, 2, 0.4),
        ],
    );
    let g = hubness::correct_hubs(&knn, 0, HubCorrection::Mutual);
    assert_eq!(
        g.symmetric,
        csr(3, &[(0, 1, 0.9), (1, 0, 0.9), (0, 2, 0.5), (2, 0, 0.5)])
    );
    // With k = 1, row 0 keeps 1 only: 0 - 2 is no longer mutual.
    let g = hubness::correct_hubs(&knn, 1, HubCorrection::Mutual);
    assert_eq!(g.symmetric, csr(3, &[(0, 1, 0.9), (1, 0, 0.9)]));
}

#[test]
fn shared_neighbours_count_the_lists_with_self_included() {
    // K = 2. C+(0) = {0, 1, 2}, C+(1) = {0, 1, 2}, C+(2) = {0, 2, 3}, C+(3) = {0, 2, 3}.
    let knn = csr(
        4,
        &[
            (0, 1, 0.9),
            (0, 2, 0.8),
            (1, 0, 0.9),
            (1, 2, 0.7),
            (2, 0, 0.8),
            (2, 3, 0.6),
            (3, 2, 0.6),
            (3, 0, 0.1),
        ],
    );
    let g = hubness::correct_hubs(&knn, 2, HubCorrection::SharedNeighbours).symmetric;
    let w = |i: usize, j: u32| {
        let (t, w) = g.row(i);
        w[t.iter().position(|&x| x == j).unwrap()]
    };
    assert_eq!(w(0, 1), 1.0); // {0, 1, 2}
    assert_eq!(w(0, 2), 2.0 / 3.0); // {0, 2}
    assert_eq!(w(1, 2), 2.0 / 3.0); // {0, 2}
    assert_eq!(w(2, 3), 1.0); // {0, 2, 3}
    assert_eq!(w(0, 3), 2.0 / 3.0); // {0, 2}
    // k = 1: each row keeps its best candidate; 2 prefers 3 (weight 1) to 0 (2/3).
    let d = hubness::correct_hubs(&knn, 1, HubCorrection::SharedNeighbours).directed;
    assert_eq!(d.targets(), &[1, 0, 3, 2]);
}

#[test]
fn local_scaling_uses_the_distance_to_the_kth_neighbour() {
    // k = 1: sigma_0 = 1 - 0.9, sigma_1 = 1 - 0.9, sigma_2 = 1 - 0.5.
    let knn = csr(3, &[(0, 1, 0.9), (1, 0, 0.9), (2, 0, 0.5)]);
    let g = hubness::correct_hubs(&knn, 1, HubCorrection::LocalScaling).symmetric;
    let (t, w) = g.row(0);
    assert_eq!(t, &[1, 2]);
    let d01 = 1.0 - f64::from(0.9f32);
    let d02 = 1.0 - f64::from(0.5f32);
    let expected01 = (-(d01 * d01) / (d01 * d01)).exp() as f32;
    let expected02 = (-(d02 * d02) / (d01 * d02)).exp() as f32;
    assert!((w[0] - expected01).abs() < 1e-6);
    assert!((w[1] - expected02).abs() < 1e-6);
}
