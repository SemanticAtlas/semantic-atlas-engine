//! Similarity distribution of random pairs, near duplicates and isolation.
#![allow(clippy::float_cmp, clippy::many_single_char_names, missing_docs)]

use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::knn::{self, ExactSearch, NeighbourSearch, VectorSet};
use semantic_atlas_engine::rng::Rng;
use semantic_atlas_engine::similarity::{self, SimilarityDistribution};

fn random_unit(n: usize, dims: usize, seed: u32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut data: Vec<f32> = (0..n * dims)
        .map(|_| (rng.next_f64() * 2.0 - 1.0) as f32)
        .collect();
    for row in data.chunks_mut(dims) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in row.iter_mut() {
            *x /= norm;
        }
    }
    data
}

fn all_pairs(v: &VectorSet<'_>) -> Vec<f32> {
    let mut out = Vec::new();
    for i in 0..v.n() {
        for j in i + 1..v.n() {
            out.push(knn::dot(v.row(i), v.row(j)));
        }
    }
    out.sort_by(f32::total_cmp);
    out
}

#[test]
fn small_sets_use_every_pair() {
    let data = random_unit(40, 8, 1);
    let v = VectorSet::new(&data, 40, 8).unwrap();
    let d = SimilarityDistribution::sample(&v, 20_000, 7).unwrap();
    assert!(d.is_exhaustive());
    assert_eq!(d.values(), &all_pairs(&v)[..]);
}

#[test]
fn sampling_is_seeded_and_sized() {
    let data = random_unit(400, 8, 2);
    let v = VectorSet::new(&data, 400, 8).unwrap();
    let a = SimilarityDistribution::sample(&v, 5_000, 3).unwrap();
    let b = SimilarityDistribution::sample(&v, 5_000, 3).unwrap();
    let c = SimilarityDistribution::sample(&v, 5_000, 4).unwrap();
    assert!(!a.is_exhaustive());
    assert_eq!(a.len(), 5_000);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert!(a.values().windows(2).all(|p| p[0] <= p[1]));
}

#[test]
fn sampled_centiles_estimate_the_exact_ones() {
    let data = random_unit(400, 8, 5); // 79,800 pairs, 20,000 sampled
    let v = VectorSet::new(&data, 400, 8).unwrap();
    let exact = SimilarityDistribution::from_sorted(all_pairs(&v)).unwrap();
    let sampled = SimilarityDistribution::sample(&v, 20_000, 9).unwrap();
    let (e, s) = (exact.centiles(), sampled.centiles());
    for c in [5, 25, 50, 75, 95] {
        assert!(
            (e[c] - s[c]).abs() < 0.02,
            "centile {c}: {} vs {}",
            e[c],
            s[c]
        );
    }
}

#[test]
fn quantiles_interpolate_linearly_like_numpy() {
    let d = SimilarityDistribution::from_sorted(vec![0.0, 1.0, 2.0, 4.0]).unwrap();
    assert_eq!(d.quantile(0.0), 0.0);
    assert_eq!(d.quantile(1.0), 4.0);
    assert_eq!(d.quantile(0.5), 1.5);
    assert!((d.quantile(0.9) - 3.4).abs() < 1e-12); // numpy.quantile([0, 1, 2, 4], 0.9)
    let c = d.centiles();
    assert_eq!((c[0], c[50], c[100]), (0.0, 1.5, 4.0));
}

#[test]
fn centile_of_is_the_mid_rank() {
    let d = SimilarityDistribution::from_sorted(vec![0.1, 0.2, 0.2, 0.3]).unwrap();
    assert_eq!(d.centile_of(0.0), 0.0);
    assert_eq!(d.centile_of(0.1), 12.5);
    assert_eq!(d.centile_of(0.2), 50.0);
    assert_eq!(d.centile_of(0.25), 75.0);
    assert_eq!(d.centile_of(1.0), 100.0);
}

#[test]
fn rejects_invalid_input() {
    let data = random_unit(1, 4, 1);
    let v = VectorSet::new(&data, 1, 4).unwrap();
    assert!(SimilarityDistribution::sample(&v, 100, 0).is_err());
    let data = random_unit(5, 4, 1);
    let v = VectorSet::new(&data, 5, 4).unwrap();
    assert!(SimilarityDistribution::sample(&v, 0, 0).is_err());
    assert!(SimilarityDistribution::from_sorted(vec![]).is_err());
    assert!(SimilarityDistribution::from_sorted(vec![0.3, 0.1]).is_err());
    assert!(SimilarityDistribution::from_sorted(vec![0.1, f32::NAN]).is_err());
}

#[test]
fn near_duplicates_need_a_high_centile_and_the_floor() {
    // 200 random vectors, then copies of 3 of them with a tiny change.
    let (n0, dims) = (200, 16);
    let mut data = random_unit(n0, dims, 8);
    for src in [3usize, 50, 120] {
        let mut row = data[src * dims..(src + 1) * dims].to_vec();
        row[0] += 0.01;
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut row {
            *x /= norm;
        }
        data.extend(row);
    }
    let n = n0 + 3;
    let v = VectorSet::new(&data, n, dims).unwrap();
    let lists = ExactSearch::default().all_knn(&v, 5).unwrap();
    let dist = SimilarityDistribution::sample(&v, 20_000, 1).unwrap();
    let (threshold, pairs) = similarity::near_duplicates(&lists.to_csr(), &dist, 99.9, 0.95);
    assert!(threshold >= 0.95);
    let found: Vec<(u32, u32)> = pairs.iter().map(|p| (p.a, p.b)).collect();
    let mut expected = vec![(3, 200), (50, 201), (120, 202)];
    expected.sort_by(|x, y| {
        let s = |p: &(u32, u32)| knn::dot(v.row(p.0 as usize), v.row(p.1 as usize));
        s(y).total_cmp(&s(x)).then(x.cmp(y))
    });
    assert_eq!(found, expected);
    assert!(pairs.windows(2).all(|p| p[0].similarity >= p[1].similarity));
    // A floor above every similarity finds nothing.
    assert!(
        similarity::near_duplicates(&lists.to_csr(), &dist, 99.9, 1.01)
            .1
            .is_empty()
    );
}

#[test]
fn isolation_is_one_minus_the_nearest_similarity() {
    let g = Csr::from_triplets(3, &[0, 0, 1], &[1, 2, 0], &[0.25, 0.75, 0.5]).unwrap();
    assert_eq!(similarity::isolation(&g), vec![0.25, 0.5, 1.0]);
}
