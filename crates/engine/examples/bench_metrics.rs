//! Native benchmark of the graph and vector measures (one thread).
//!
//!   cargo run --release -p semantic-atlas-engine --example `bench_metrics` [-- --max 20000]
//!
//! Vectors: `n x 384` Gaussian values around a common direction, L2-normalised (hubby, like real
//! embeddings). kNN for n = 1,000, 5,000 and 20,000; then, on the 20,000-node union kNN graph
//! (k = 15), the graph measures. Prints a markdown table with the load average before and after;
//! `scripts/bench-metrics.mjs` measures the same steps in WebAssembly.
#![allow(clippy::cast_possible_wrap, clippy::too_many_lines, missing_docs)]

use semantic_atlas_engine::centrality::{self, BetweennessOptions, PagerankOptions};
use semantic_atlas_engine::connected;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::hubness::{self, HubCorrection};
use semantic_atlas_engine::knn::{self, ExactSearch, NeighbourSearch, Symmetrization, VectorSet};
use semantic_atlas_engine::rng::Rng;
use semantic_atlas_engine::roles;
use semantic_atlas_engine::silhouette::{self, Sampling};
use semantic_atlas_engine::similarity::SimilarityDistribution;
use semantic_atlas_engine::structure;
use std::time::Instant;

const DIMS: usize = 384;

fn vectors(n: usize, seed: u32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut data = Vec::with_capacity(n * DIMS);
    while data.len() < n * DIMS {
        let (u, v) = (1.0 - rng.next_f64(), rng.next_f64());
        let r = (-2.0 * u.ln()).sqrt();
        data.push((0.3 + r * (std::f64::consts::TAU * v).cos()) as f32);
        data.push((0.3 + r * (std::f64::consts::TAU * v).sin()) as f32);
    }
    for row in data.chunks_mut(DIMS) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in row {
            *x /= norm;
        }
    }
    data
}

fn load() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

/// Median time in ms of `runs` runs of `f`, and its last result.
fn time<R>(runs: usize, mut f: impl FnMut() -> R) -> (f64, R) {
    let mut times = Vec::new();
    let mut last = None;
    for _ in 0..runs {
        let t = Instant::now();
        last = Some(f());
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], last.unwrap())
}

fn main() {
    let max: usize = std::env::args()
        .skip_while(|a| a != "--max")
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000);
    let before = load();
    let mut rows: Vec<(String, f64)> = Vec::new();
    let mut graph = None;
    for n in [1_000, 5_000, 20_000].into_iter().filter(|&n| n <= max) {
        let data = vectors(n, 1);
        let v = VectorSet::new(&data, n, DIMS).unwrap();
        let k = knn::default_k(n);
        let runs = if n <= 5_000 { 3 } else { 1 };
        let (ms, lists) = time(runs, || ExactSearch::default().all_knn(&v, k).unwrap());
        rows.push((format!("kNN exact, n = {n}, d = {DIMS}, k = {k}"), ms));
        if n == 5_000 || n == max {
            let (ms, _) = time(3, || SimilarityDistribution::sample(&v, 20_000, 1).unwrap());
            rows.push((format!("similarity centiles, 20,000 pairs, n = {n}"), ms));
        }
        if n == 5_000 {
            let candidates = ExactSearch::default().all_knn(&v, 3 * k).unwrap().to_csr();
            for method in [
                HubCorrection::Mutual,
                HubCorrection::SharedNeighbours,
                HubCorrection::LocalScaling,
            ] {
                let (ms, c) = time(3, || hubness::correct_hubs(&candidates, k, method));
                let s = hubness::hubness(&c.directed, k).skewness;
                let base = hubness::hubness(&lists.to_csr(), k).skewness;
                rows.push((
                    format!(
                        "hubness correction {method:?}, n = {n} (skewness {base:.2} -> {s:.2})"
                    ),
                    ms,
                ));
            }
        }
        if n == max {
            graph = Some((data, lists));
        }
    }
    let (data, lists) = graph.expect("at least one size");
    let n = lists.n();
    let v = VectorSet::new(&data, n, DIMS).unwrap();
    let (ms, g) = time(3, || lists.symmetric(Symmetrization::Union));
    rows.push((
        format!("union graph, n = {n}, {} links stored", g.nnz()),
        ms,
    ));
    let lengths: Vec<f32> = g.weights().iter().map(|&s| 1.0001 - s).collect();
    let row_ids: Vec<u32> = (0..n as u32)
        .flat_map(|i| std::iter::repeat_n(i, g.row(i as usize).0.len()))
        .collect();
    let dist = Csr::from_triplets(n, &row_ids, g.targets(), &lengths).unwrap();
    let (ms, pr) = time(5, || {
        centrality::pagerank(&g, &PagerankOptions::default()).unwrap()
    });
    rows.push((format!("PageRank ({} iterations)", pr.iterations), ms));
    let tight = PagerankOptions {
        tolerance: 1e-10,
        max_iterations: 1_000,
        ..PagerankOptions::default()
    };
    let (ms, pr) = time(5, || centrality::pagerank(&g, &tight).unwrap());
    rows.push((
        format!("PageRank, tolerance 1e-10 ({} iterations)", pr.iterations),
        ms,
    ));
    for weighted in [false, true] {
        let o = BetweennessOptions {
            weighted,
            sources: Some(512),
            seed: 1,
            ..BetweennessOptions::default()
        };
        let graph = if weighted { &dist } else { &g };
        let (ms, _) = time(3, || centrality::betweenness(graph, &o).unwrap());
        let kind = if weighted { "weighted" } else { "unweighted" };
        rows.push((format!("betweenness, 512 sources, {kind}"), ms));
    }
    let (ms, _) = time(5, || structure::core_numbers(&g));
    rows.push(("k-core".into(), ms));
    let (ms, _) = time(5, || structure::articulation_points(&g));
    rows.push(("articulation points".into(), ms));
    let (ms, _) = time(5, || structure::bridges(&g));
    rows.push(("bridges".into(), ms));
    let (ms, _) = time(5, || connected::connected_components(&g));
    rows.push(("connected components".into(), ms));
    let (ms, _) = time(5, || hubness::hubness(&lists.to_csr(), 0));
    rows.push(("hubness (k-occurrence, skewness)".into(), ms));
    let labels: Vec<u32> = (0..n as u32).map(|i| i % 50).collect();
    let (ms, _) = time(5, || roles::roles(&g, &labels, true).unwrap());
    rows.push(("roles (participation, z), 50 modules".into(), ms));
    let (ms, _) = time(3, || {
        silhouette::silhouette(&v, &labels, Sampling::Exact).unwrap()
    });
    rows.push(("silhouette, exact, 50 clusters".into(), ms));
    let sampling = Sampling::Nodes {
        count: 2_000,
        seed: 1,
    };
    let (ms, _) = time(5, || silhouette::silhouette(&v, &labels, sampling).unwrap());
    rows.push(("silhouette, 2,000 sampled nodes, 50 clusters".into(), ms));
    let after = load();
    println!("| Step (native, one thread) | ms |\n|---|---:|");
    for (name, ms) in rows {
        println!("| {name} | {ms:.1} |");
    }
    println!("\nLoad average before: {before}; after: {after}.");
}
