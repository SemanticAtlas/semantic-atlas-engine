//! Native projections of one small seeded case, saved in `tests/fixtures/projections-native.json`.
//! The loader tests (npm/tests/projections.test.ts) check that engine.wasm gives the same bits.
//!
//! The test fails when the native results change; regenerate the file with
//! `SA_UPDATE_FIXTURES=1 cargo test -p semantic-atlas-engine --test projection_reference`.
#![allow(missing_docs, clippy::many_single_char_names)]

use semantic_atlas_engine::knn::{ExactSearch, NeighbourSearch, VectorSet};
use semantic_atlas_engine::projection::{
    PacmapOptions, TsneOptions, UmapOptions, pacmap, pca, place_among, procrustes,
    projection_quality, tsne, umap,
};
use semantic_atlas_engine::rng::Rng;
use serde_json::json;

const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/projections-native.json"
);

#[test]
fn native_projections_are_stable() {
    let (n, dims, k) = (60usize, 8usize, 15usize);
    let mut rng = Rng::new(42);
    let centres: Vec<Vec<f64>> = (0..3)
        .map(|_| (0..dims).map(|_| rng.next_f64() - 0.5).collect())
        .collect();
    let mut vectors = Vec::with_capacity(n * dims);
    for i in 0..n {
        let v: Vec<f64> = centres[i % 3]
            .iter()
            .map(|&c| c + 0.3 * (rng.next_f64() - 0.5))
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        vectors.extend(v.iter().map(|x| (x / norm) as f32));
    }
    let v = VectorSet::new(&vectors, n, dims).unwrap();
    let knn = ExactSearch::default().all_knn(&v, k).unwrap().to_csr();
    let init = pca(&v, 2, 3).unwrap();
    let t = tsne(
        &knn,
        &TsneOptions {
            init: Some(init.clone()),
            iterations: Some(300),
            seed: 5,
            ..TsneOptions::default()
        },
    )
    .unwrap();
    let u = umap(
        &knn,
        &UmapOptions {
            init: Some(init.clone()),
            epochs: Some(100),
            seed: 5,
            ..UmapOptions::default()
        },
    )
    .unwrap();
    let p = pacmap(
        &v,
        &PacmapOptions {
            iterations: Some(200),
            seed: 5,
            ..PacmapOptions::default()
        },
    )
    .unwrap();
    let t3 = tsne(
        &knn,
        &TsneOptions {
            out_dims: 3,
            iterations: Some(100),
            seed: 5,
            ..TsneOptions::default()
        },
    )
    .unwrap();
    let aligned = procrustes(&init, &t, n, 2, None).unwrap();
    let q = projection_quality(&v, &t, 2, 10, Some(30), 7).unwrap();
    let placed: Vec<bool> = (0..n).map(|i| i % 4 != 0).collect();
    let placed_y = place_among(&knn, 2, &t, &placed, 9).unwrap();
    let got = json!({
        "inputs": { "n": n, "dims": dims, "k": k, "vectors": vectors },
        "pca": init,
        "tsne": t,
        "tsne3": t3,
        "umap": u,
        "pacmap": p,
        "procrustes": aligned,
        "quality": [q.trustworthiness, q.continuity, q.knn_preservation, q.evaluated],
        "placed": placed_y,
    });
    let text = serde_json::to_string(&got).unwrap() + "\n";
    if std::env::var_os("SA_UPDATE_FIXTURES").is_some() {
        std::fs::write(PATH, &text).unwrap();
    }
    let expected = std::fs::read_to_string(PATH).expect("run with SA_UPDATE_FIXTURES=1 once");
    assert!(
        text == expected,
        "native results changed: regenerate {PATH}"
    );
}
