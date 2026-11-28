//! Benchmark and quality of the projections on a file of L2-normalised f32 vectors (default:
//! the 480 x 384 vectors of spike S3 of semantic-atlas-core, not versioned).
//!
//! `cargo run --release --example bench_projections -- [vectors.bin] [dims]`

#![allow(clippy::many_single_char_names, clippy::too_many_lines)]

use semantic_atlas_engine::knn::{ExactSearch, NeighbourSearch, VectorSet, default_k};
use semantic_atlas_engine::projection::{
    PacmapOptions, TsneOptions, UmapOptions, pacmap, pca, place_among, procrustes,
    projection_quality, tsne, umap,
};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map_or(
        "../semantic-atlas-core/spikes/s3-clusters/vectors.bin",
        String::as_str,
    );
    let dims: usize = args.get(2).and_then(|d| d.parse().ok()).unwrap_or(384);
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("{path} not found: skipped");
        return;
    };
    let data: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let n = data.len() / dims;
    let v = VectorSet::new(&data, n, dims).unwrap();
    let k = default_k(n);
    println!("{n} vectors of {dims} dimensions, defaultK = {k}");
    let t0 = Instant::now();
    let init = pca(&v, 2, 1).unwrap();
    println!("pca: {:.3} s", t0.elapsed().as_secs_f64());
    for (name, kk) in [
        ("tsne", 90),
        ("tsne-k", k),
        ("umap", k),
        ("umap-15", 15),
        ("pacmap", 0),
    ] {
        let knn = ExactSearch::default()
            .all_knn(&v, kk.max(1))
            .unwrap()
            .to_csr();
        let t = Instant::now();
        let y = match name {
            "tsne" | "tsne-k" => tsne(
                &knn,
                &TsneOptions {
                    init: Some(init.clone()),
                    seed: 1,
                    ..TsneOptions::default()
                },
            )
            .unwrap(),
            "umap" | "umap-15" => umap(
                &knn,
                &UmapOptions {
                    init: Some(init.clone()),
                    seed: 1,
                    ..UmapOptions::default()
                },
            )
            .unwrap(),
            _ => pacmap(
                &v,
                &PacmapOptions {
                    seed: 1,
                    ..PacmapOptions::default()
                },
            )
            .unwrap(),
        };
        let secs = t.elapsed().as_secs_f64();
        let q = projection_quality(&v, &y, 2, 10, None, 0).unwrap();
        println!(
            "{name:8} (k {kk:3}): {secs:.3} s  trustworthiness {:.3}  continuity {:.3}  10-NN kept {:.3}",
            q.trustworthiness, q.continuity, q.knn_preservation
        );
    }
    // Stability: first 95 %, then all from the previous map.
    let old = n * 95 / 100;
    let v_old = VectorSet::new(&data[..old * dims], old, dims).unwrap();
    for name in ["tsne", "umap", "pacmap"] {
        let kk = if name == "tsne" { 90 } else { k };
        let knn_old = ExactSearch::default().all_knn(&v_old, kk).unwrap().to_csr();
        let knn_all = ExactSearch::default().all_knn(&v, kk).unwrap().to_csr();
        let start_old = pca(&v_old, 2, 1).unwrap();
        let run = |vv: &VectorSet<'_>, knn, init: Vec<f32>, warm: bool| match name {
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
                vv,
                &PacmapOptions {
                    init: Some(init),
                    warm_start: warm,
                    seed: 2,
                    ..PacmapOptions::default()
                },
            )
            .unwrap(),
        };
        let first = run(&v_old, &knn_old, start_old, false);
        let mut start = first.clone();
        start.resize(n * 2, 0.0);
        let placed: Vec<bool> = (0..n).map(|i| i < old).collect();
        let start = place_among(&knn_all, 2, &start, &placed, 3).unwrap();
        let second = run(&v, &knn_all, start, true);
        let aligned = procrustes(&first, &second[..old * 2], old, 2, None).unwrap();
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for i in 0..old {
            for c in 0..2 {
                lo[c] = lo[c].min(first[i * 2 + c]);
                hi[c] = hi[c].max(first[i * 2 + c]);
            }
        }
        let diameter = f64::from((hi[0] - lo[0]).hypot(hi[1] - lo[1]));
        let moved: f64 = (0..old)
            .map(|i| {
                f64::from(
                    (aligned[i * 2] - first[i * 2]).hypot(aligned[i * 2 + 1] - first[i * 2 + 1]),
                )
            })
            .sum::<f64>()
            / old as f64;
        println!(
            "{name:8}: +5 % notes, warm start: old points moved {:.2} % of the diameter",
            100.0 * moved / diameter
        );
    }
}
