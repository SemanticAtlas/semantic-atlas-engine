//! Native results of every measure on one small case, kept in tests/fixtures/metrics-native.json.
//! The loader tests (npm/tests/metrics.test.ts) check that engine.wasm gives the same values.
//!
//! The test fails when the native results change; regenerate the file with
//! `SA_UPDATE_FIXTURES=1 cargo test -p semantic-atlas-engine --test native_reference`.
#![allow(clippy::too_many_lines, missing_docs)]

use semantic_atlas_engine::centrality::{self, BetweennessOptions, PagerankOptions};
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::hubness::{self, HubCorrection};
use semantic_atlas_engine::knn::{ExactSearch, NeighbourSearch, Symmetrization, VectorSet};
use semantic_atlas_engine::rng::Rng;
use semantic_atlas_engine::roles;
use semantic_atlas_engine::silhouette::{self, Sampling};
use semantic_atlas_engine::similarity::{self, SimilarityDistribution};
use semantic_atlas_engine::structure;
use serde_json::{Value, json};

const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/metrics-native.json"
);

fn csr_json(m: &Csr) -> Value {
    json!({
        "n": m.n(),
        "offsets": m.offsets(),
        "targets": m.targets(),
        "weights": m.weights().iter().map(|&w| f64::from(w)).collect::<Vec<_>>(),
    })
}

fn f32s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

fn inputs() -> (usize, usize, Vec<f32>, Vec<u32>) {
    let (n, dims) = (64, 24);
    let mut rng = Rng::new(2026);
    let mut data: Vec<f32> = (0..n * dims)
        .map(|_| (rng.next_f64() * 2.0 - 0.6) as f32)
        .collect();
    // Node 63 is a near duplicate of node 5.
    for d in 0..dims {
        data[63 * dims + d] = data[5 * dims + d] + if d == 0 { 0.01 } else { 0.0 };
    }
    for row in data.chunks_mut(dims) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in row {
            *x /= norm;
        }
    }
    let labels = (0..n as u32).map(|i| i % 4).collect();
    (n, dims, data, labels)
}

fn compute() -> Value {
    let (n, dims, data, labels) = inputs();
    let v = VectorSet::new(&data, n, dims).unwrap();
    let lists = ExactSearch::default().all_knn(&v, 5).unwrap();
    let directed = lists.to_csr();
    let union = lists.symmetric(Symmetrization::Union);
    let mutual = lists.symmetric(Symmetrization::Mutual);
    let candidates = ExactSearch::default().all_knn(&v, 15).unwrap().to_csr();
    let corrections: Vec<Value> = [
        ("mutual", HubCorrection::Mutual),
        ("snn", HubCorrection::SharedNeighbours),
        ("localScaling", HubCorrection::LocalScaling),
    ]
    .iter()
    .map(|&(name, method)| {
        let c = hubness::correct_hubs(&candidates, 5, method);
        json!({"method": name, "directed": csr_json(&c.directed), "symmetric": csr_json(&c.symmetric)})
    })
    .collect();
    let dist = SimilarityDistribution::sample(&v, 300, 3).unwrap();
    let probes = [-0.5f32, 0.0, 0.3, 0.9];
    let (threshold, dups) = similarity::near_duplicates(&directed, &dist, 99.0, 0.9);
    let h = hubness::hubness(&directed, 0);
    let deg = centrality::degrees(&union);
    let pr = centrality::pagerank(&union, &PagerankOptions::default()).unwrap();
    let personalization: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
    let pr_directed = centrality::pagerank(
        &directed,
        &PagerankOptions {
            personalization: Some(personalization.clone()),
            ..PagerankOptions::default()
        },
    )
    .unwrap();
    // Lengths for weighted shortest paths: 1 - similarity, plus a margin to stay positive.
    let rows: Vec<u32> = (0..n as u32)
        .flat_map(|i| std::iter::repeat_n(i, union.row(i as usize).0.len()))
        .collect();
    let lengths: Vec<f32> = union.weights().iter().map(|&s| 1.01 - s).collect();
    let distance = Csr::from_triplets(n, &rows, union.targets(), &lengths).unwrap();
    let bc = centrality::betweenness(&union, &BetweennessOptions::default()).unwrap();
    let bc_weighted = centrality::betweenness(
        &distance,
        &BetweennessOptions {
            weighted: true,
            ..BetweennessOptions::default()
        },
    )
    .unwrap();
    let bc_sampled = centrality::betweenness(
        &union,
        &BetweennessOptions {
            sources: Some(16),
            seed: 2,
            ..BetweennessOptions::default()
        },
    )
    .unwrap();
    let r = roles::roles(&union, &labels, true).unwrap();
    let s_exact = silhouette::silhouette(&v, &labels, Sampling::Exact).unwrap();
    let s_sampled =
        silhouette::silhouette(&v, &labels, Sampling::Nodes { count: 20, seed: 4 }).unwrap();
    json!({
        "inputs": {
            "n": n, "dims": dims, "k": 5, "candidates": 15,
            "vectors": f32s(&data), "labels": labels,
            "pairs": 300, "pairsSeed": 3, "probes": f32s(&probes),
            "nearCentile": 99.0, "nearFloor": 0.9,
            "personalization": personalization,
            "distance": csr_json(&distance),
            "sources": 16, "sourcesSeed": 2,
            "silhouetteSample": 20, "silhouetteSeed": 4,
        },
        "knn": {
            "k": lists.k(), "ids": lists.ids(), "sims": f32s(lists.similarities()),
            "directed": csr_json(&directed), "union": csr_json(&union), "mutual": csr_json(&mutual),
        },
        "corrections": corrections,
        "distribution": {
            "sample": f32s(dist.values()),
            "centiles": dist.centiles().to_vec(),
            "probes": probes.iter().map(|&s| dist.centile_of(s)).collect::<Vec<_>>(),
        },
        "nearDuplicates": {
            "threshold": f64::from(threshold),
            "pairs": dups.iter().map(|p| json!([p.a, p.b, f64::from(p.similarity)])).collect::<Vec<_>>(),
        },
        "hubness": {
            "counts": h.counts, "skewness": h.skewness, "mean": h.mean, "std": h.std,
            "max": h.max, "antihubs": h.antihubs,
        },
        "degrees": {
            "in": deg.in_degree, "out": deg.out_degree,
            "inStrength": deg.in_strength, "outStrength": deg.out_strength,
        },
        "pagerank": {"scores": pr.scores, "iterations": pr.iterations},
        "pagerankPersonalized": {"scores": pr_directed.scores, "iterations": pr_directed.iterations},
        "betweenness": bc,
        "betweennessWeighted": bc_weighted,
        "betweennessSampled": bc_sampled,
        "coreNumbers": structure::core_numbers(&union),
        "articulationPoints": structure::articulation_points(&mutual),
        "bridges": structure::bridges(&mutual).iter().map(|&(a, b)| json!([a, b])).collect::<Vec<_>>(),
        "roles": {
            "participation": r.participation, "withinModuleZ": r.within_module_z,
            "roles": r.roles.iter().map(|&x| x as u8).collect::<Vec<_>>(),
            "simpleRoles": r.roles.iter().map(|&x| x.simple() as u8).collect::<Vec<_>>(),
        },
        "silhouette": {
            "values": s_exact.values, "clusters": s_exact.clusters, "mean": s_exact.mean,
        },
        "silhouetteSampled": {
            "nodes": s_sampled.nodes, "values": s_sampled.values,
            "clusters": s_sampled.clusters, "clusterSizes": s_sampled.cluster_sizes,
            "mean": s_sampled.mean,
        },
        "isolation": f32s(&similarity::isolation(&directed)),
    })
}

#[test]
fn native_results_match_the_committed_fixture() {
    let got = compute();
    // Floats are written with the shortest representation that reads back exactly, so the text
    // itself is compared (serde_json may parse a float 1 ulp off without `float_roundtrip`).
    let text = serde_json::to_string(&got).unwrap() + "\n";
    if std::env::var_os("SA_UPDATE_FIXTURES").is_some() {
        std::fs::write(PATH, &text).unwrap();
    }
    let expected = std::fs::read_to_string(PATH).expect("run with SA_UPDATE_FIXTURES=1 once");
    assert!(
        text == expected,
        "native results changed: regenerate {PATH}"
    );
    // The case exercises what it should.
    assert_eq!(got["nearDuplicates"]["pairs"][0][0], 5);
    assert!(!got["articulationPoints"].as_array().unwrap().is_empty());
}
