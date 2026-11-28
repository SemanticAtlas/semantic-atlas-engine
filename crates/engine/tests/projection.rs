//! Projections on seeded synthetic clusters: quality thresholds, determinism, stability of a
//! warm-started recomputation after adding 5 % of points.

use semantic_atlas_engine::knn::{ExactSearch, NeighbourSearch, VectorSet};
use semantic_atlas_engine::projection::{
    PacmapOptions, TsneOptions, UmapOptions, pacmap, pca, place_among, procrustes,
    projection_quality, tsne, umap,
};
use semantic_atlas_engine::rng::Rng;

/// `clusters` blobs of `per` unit vectors in `dims` dimensions (centre plus noise).
fn blobs(clusters: usize, per: usize, dims: usize, noise: f64, seed: u32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let centres: Vec<Vec<f64>> = (0..clusters)
        .map(|_| (0..dims).map(|_| rng.next_f64() * 2.0 - 1.0).collect())
        .collect();
    let mut out = Vec::with_capacity(clusters * per * dims);
    for i in 0..clusters * per {
        let c = &centres[i % clusters];
        let v: Vec<f64> = c
            .iter()
            .map(|&x| x + noise * (rng.next_f64() + rng.next_f64() + rng.next_f64() - 1.5))
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        out.extend(v.iter().map(|x| (x / norm) as f32));
    }
    out
}

fn diameter(y: &[f32], n: usize) -> f64 {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for i in 0..n {
        for c in 0..2 {
            lo[c] = lo[c].min(f64::from(y[i * 2 + c]));
            hi[c] = hi[c].max(f64::from(y[i * 2 + c]));
        }
    }
    ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2)).sqrt()
}

const N: usize = 300;
const DIMS: usize = 24;

#[test]
fn every_method_keeps_neighbourhoods_and_is_deterministic() {
    let data = blobs(6, N / 6, DIMS, 0.9, 11);
    let v = VectorSet::new(&data, N, DIMS).unwrap();
    let knn = ExactSearch::default().all_knn(&v, 30).unwrap().to_csr();
    let init = pca(&v, 2, 1).unwrap();
    let maps = [
        (
            "tsne",
            tsne(
                &knn,
                &TsneOptions {
                    init: Some(init.clone()),
                    seed: 1,
                    ..TsneOptions::default()
                },
            )
            .unwrap(),
        ),
        (
            "umap",
            umap(
                &knn,
                &UmapOptions {
                    init: Some(init.clone()),
                    seed: 1,
                    ..UmapOptions::default()
                },
            )
            .unwrap(),
        ),
        (
            "pacmap",
            pacmap(
                &v,
                &PacmapOptions {
                    seed: 1,
                    ..PacmapOptions::default()
                },
            )
            .unwrap(),
        ),
        ("pca", init.clone()),
    ];
    for (name, y) in &maps {
        assert_eq!(y.len(), N * 2);
        assert!(y.iter().all(|x| x.is_finite()), "{name}");
        let q = projection_quality(&v, y, 2, 10, None, 0).unwrap();
        eprintln!("{name}: {q:?}");
        if *name != "pca" {
            assert!(q.trustworthiness >= 0.85, "{name}: {q:?}");
            assert!(q.continuity >= 0.85, "{name}: {q:?}");
        }
    }
    // Same input, same seed: same bits.
    let again = tsne(
        &knn,
        &TsneOptions {
            init: Some(init.clone()),
            seed: 1,
            ..TsneOptions::default()
        },
    )
    .unwrap();
    assert_eq!(again, maps[0].1);
    let again = umap(
        &knn,
        &UmapOptions {
            init: Some(init),
            seed: 1,
            ..UmapOptions::default()
        },
    )
    .unwrap();
    assert_eq!(again, maps[1].1);
    let again = pacmap(
        &v,
        &PacmapOptions {
            seed: 1,
            ..PacmapOptions::default()
        },
    )
    .unwrap();
    assert_eq!(again, maps[2].1);
}

#[test]
fn three_dimensional_maps() {
    let data = blobs(4, 40, DIMS, 0.8, 5);
    let v = VectorSet::new(&data, 160, DIMS).unwrap();
    let knn = ExactSearch::default().all_knn(&v, 15).unwrap().to_csr();
    let init = pca(&v, 3, 1).unwrap();
    let t = tsne(
        &knn,
        &TsneOptions {
            out_dims: 3,
            init: Some(init.clone()),
            ..TsneOptions::default()
        },
    )
    .unwrap();
    let u = umap(
        &knn,
        &UmapOptions {
            out_dims: 3,
            init: Some(init),
            ..UmapOptions::default()
        },
    )
    .unwrap();
    let p = pacmap(
        &v,
        &PacmapOptions {
            out_dims: 3,
            ..PacmapOptions::default()
        },
    )
    .unwrap();
    for y in [&t, &u, &p] {
        assert_eq!(y.len(), 160 * 3);
        assert!(
            projection_quality(&v, y, 3, 10, None, 0)
                .unwrap()
                .trustworthiness
                > 0.85
        );
    }
}

/// Adds 5 % of points, recomputes from the previous map (new points placed among their
/// neighbours), aligns, and measures how far the old points moved.
fn stability(method: &str) -> f64 {
    let all = blobs(6, 63, DIMS, 0.9, 21);
    let total = 378;
    let old = 360;
    let v_old = VectorSet::new(&all[..old * DIMS], old, DIMS).unwrap();
    let v_all = VectorSet::new(&all, total, DIMS).unwrap();
    let knn_old = ExactSearch::default().all_knn(&v_old, 30).unwrap().to_csr();
    let knn_all = ExactSearch::default().all_knn(&v_all, 30).unwrap().to_csr();
    let run = |v: &VectorSet<'_>, knn, init: Vec<f32>, warm: bool| -> Vec<f32> {
        match method {
            "tsne" => tsne(
                knn,
                &TsneOptions {
                    init: Some(init),
                    warm_start: warm,
                    seed: 2,
                    ..TsneOptions::default()
                },
            )
            .unwrap(),
            "umap" => umap(
                knn,
                &UmapOptions {
                    init: Some(init),
                    warm_start: warm,
                    seed: 2,
                    ..UmapOptions::default()
                },
            )
            .unwrap(),
            _ => pacmap(
                v,
                &PacmapOptions {
                    init: Some(init),
                    warm_start: warm,
                    seed: 2,
                    ..PacmapOptions::default()
                },
            )
            .unwrap(),
        }
    };
    let first = run(&v_old, &knn_old, pca(&v_old, 2, 1).unwrap(), false);
    let mut start = first.clone();
    start.resize(total * 2, 0.0);
    let placed: Vec<bool> = (0..total).map(|i| i < old).collect();
    let start = place_among(&knn_all, 2, &start, &placed, 3).unwrap();
    let second = run(&v_all, &knn_all, start, true);
    let aligned = procrustes(&first, &second[..old * 2], old, 2, None).unwrap();
    let moved: f64 = (0..old)
        .map(|i| {
            let dx = f64::from(aligned[i * 2] - first[i * 2]);
            let dy = f64::from(aligned[i * 2 + 1] - first[i * 2 + 1]);
            (dx * dx + dy * dy).sqrt()
        })
        .sum::<f64>()
        / old as f64;
    moved / diameter(&first, old)
}

#[test]
fn warm_start_after_adding_five_percent_moves_little() {
    for method in ["tsne", "umap", "pacmap"] {
        let s = stability(method);
        eprintln!("{method}: mean move {:.2} % of the diameter", 100.0 * s);
        assert!(s <= 0.05, "{method}: {s}");
    }
}
