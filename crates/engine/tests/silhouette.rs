//! Silhouette with the cosine distance: centroid identity against the pairwise definition.
#![allow(clippy::float_cmp, clippy::many_single_char_names, missing_docs)]

use proptest::prelude::*;
use semantic_atlas_engine::knn::VectorSet;
use semantic_atlas_engine::rng::Rng;
use semantic_atlas_engine::silhouette::{self, Sampling};

/// Clustered vectors (not normalised: the silhouette normalises them itself).
fn clustered(n: usize, dims: usize, clusters: usize, seed: u32) -> (Vec<f32>, Vec<u32>) {
    let mut rng = Rng::new(seed);
    let centres: Vec<f64> = (0..clusters * dims).map(|_| rng.next_f64() - 0.5).collect();
    let mut data = Vec::new();
    let mut labels = Vec::new();
    for i in 0..n {
        let c = i % clusters;
        labels.push(c as u32);
        for d in 0..dims {
            data.push((centres[c * dims + d] + 0.4 * (rng.next_f64() - 0.5)) as f32);
        }
    }
    (data, labels)
}

/// The definition: mean cosine distances to the own cluster and to the nearest other one.
fn naive(data: &[f32], n: usize, dims: usize, labels: &[u32]) -> Vec<f64> {
    let row = |i: usize| &data[i * dims..(i + 1) * dims];
    let cos = |i: usize, j: usize| {
        let (a, b) = (row(i), row(j));
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    };
    let k = *labels.iter().max().unwrap() as usize + 1;
    (0..n)
        .map(|i| {
            let mut sum = vec![0.0; k];
            let mut count = vec![0usize; k];
            for j in 0..n {
                if j != i {
                    sum[labels[j] as usize] += 1.0 - cos(i, j);
                    count[labels[j] as usize] += 1;
                }
            }
            let own = labels[i] as usize;
            if count[own] == 0 {
                return 0.0;
            }
            let a = sum[own] / count[own] as f64;
            let b = (0..k)
                .filter(|&c| c != own && count[c] > 0)
                .map(|c| sum[c] / count[c] as f64)
                .fold(f64::INFINITY, f64::min);
            if a.max(b) > 0.0 {
                (b - a) / a.max(b)
            } else {
                0.0
            }
        })
        .collect()
}

#[test]
fn equals_the_pairwise_definition() {
    let (n, dims) = (150, 12);
    let (data, mut labels) = clustered(n, dims, 4, 3);
    labels[7] = 9; // a singleton cluster (s = 0), and empty ids 4 to 8
    let v = VectorSet::new(&data, n, dims).unwrap();
    let s = silhouette::silhouette(&v, &labels, Sampling::Exact).unwrap();
    let expected = naive(&data, n, dims, &labels);
    assert_eq!(s.nodes, (0..n as u32).collect::<Vec<_>>());
    for (a, b) in s.values.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
    assert_eq!(s.values[7], 0.0);
    // Per-cluster and overall means.
    assert_eq!(s.clusters.len(), 10);
    for c in 0..10u32 {
        let members: Vec<f64> = (0..n)
            .filter(|&i| labels[i] == c)
            .map(|i| expected[i])
            .collect();
        let mean = if members.is_empty() {
            0.0
        } else {
            members.iter().sum::<f64>() / members.len() as f64
        };
        assert!((s.clusters[c as usize] - mean).abs() < 1e-9);
        assert_eq!(s.cluster_sizes[c as usize] as usize, members.len());
    }
    let mean = expected.iter().sum::<f64>() / n as f64;
    assert!((s.mean - mean).abs() < 1e-9);
    assert!(s.mean > 0.3, "well separated clusters: {}", s.mean);
}

#[test]
fn sampling_evaluates_a_seeded_subset_exactly() {
    let (n, dims) = (400, 8);
    let (data, labels) = clustered(n, dims, 5, 4);
    let v = VectorSet::new(&data, n, dims).unwrap();
    let exact = silhouette::silhouette(&v, &labels, Sampling::Exact).unwrap();
    let s = silhouette::silhouette(
        &v,
        &labels,
        Sampling::Nodes {
            count: 100,
            seed: 1,
        },
    )
    .unwrap();
    assert_eq!(s.nodes.len(), 100);
    assert!(s.nodes.windows(2).all(|p| p[0] < p[1]));
    for (&i, &x) in s.nodes.iter().zip(&s.values) {
        assert_eq!(x, exact.values[i as usize]);
    }
    assert!((s.mean - exact.mean).abs() < 0.05);
    let again = silhouette::silhouette(
        &v,
        &labels,
        Sampling::Nodes {
            count: 100,
            seed: 1,
        },
    )
    .unwrap();
    assert_eq!(s, again);
    let other = silhouette::silhouette(
        &v,
        &labels,
        Sampling::Nodes {
            count: 100,
            seed: 2,
        },
    )
    .unwrap();
    assert_ne!(s.nodes, other.nodes);
    // A sample of n or more nodes is the exact computation.
    let all = silhouette::silhouette(&v, &labels, Sampling::Nodes { count: n, seed: 1 }).unwrap();
    assert_eq!(all, exact);
}

#[test]
fn rejects_invalid_input() {
    let data = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let v = VectorSet::new(&data, 3, 2).unwrap();
    assert!(silhouette::silhouette(&v, &[0, 1], Sampling::Exact).is_err());
    assert!(silhouette::silhouette(&v, &[0, 0, 7], Sampling::Exact).is_err());
    // Node 2 is the zero vector: no cosine distance.
    assert!(silhouette::silhouette(&v, &[0, 1, 1], Sampling::Exact).is_err());
    let v = VectorSet::new(&data[..4], 2, 2).unwrap();
    assert!(silhouette::silhouette(&v, &[0, 0], Sampling::Exact).is_err()); // one cluster
    assert!(silhouette::silhouette(&v, &[0, 1], Sampling::Nodes { count: 0, seed: 0 }).is_err());
}

proptest! {
    #[test]
    fn values_are_in_range_and_invariant_to_relabelling(
        seed in any::<u32>(), n in 3usize..40, k in 2usize..5,
    ) {
        let (data, labels) = clustered(n, 6, k, seed);
        let v = VectorSet::new(&data, n, 6).unwrap();
        let s = silhouette::silhouette(&v, &labels, Sampling::Exact).unwrap();
        prop_assert!(s.values.iter().all(|x| x.is_finite() && (-1.0..=1.0).contains(x)));
        // Reverse the nodes and rename the clusters.
        let mut rev = Vec::new();
        for i in (0..n).rev() {
            rev.extend_from_slice(&data[i * 6..(i + 1) * 6]);
        }
        let top = *labels.iter().max().unwrap();
        let rev_labels: Vec<u32> = labels.iter().rev().map(|&l| top - l).collect();
        let w = VectorSet::new(&rev, n, 6).unwrap();
        let r = silhouette::silhouette(&w, &rev_labels, Sampling::Exact).unwrap();
        for i in 0..n {
            prop_assert!((s.values[i] - r.values[n - 1 - i]).abs() < 1e-12);
        }
    }
}
