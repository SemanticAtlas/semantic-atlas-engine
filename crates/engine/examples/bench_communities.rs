//! Benchmark of Leiden, consensus and hierarchy on a kNN-like graph of 20,000 nodes.
//!
//! `cargo run --release -p semantic-atlas-engine --example bench_communities [nodes] [k] [spread] [max_iterations]`
//!
//! `max_iterations` (default 0, until stable) applies to the single Leiden runs only.
//!
//! Points come from a seeded mixture of 100 unit Gaussian clusters in 8 dimensions, whose centres
//! are drawn from a Gaussian of standard deviation `spread` (default 1.5: overlapping clusters); each point links to
//! its k nearest neighbours (exact, brute force) with weight 1 / (1 + distance), and the graph is
//! symmetrised (w_ij + w_ji). The graph is written to target/bench/knn-<nodes>.bin (u32 n, u32 m,
//! then m rows, m columns as u32 and m weights as f32, little endian) for
//! scripts/bench-communities.mjs, which times the same calls in WebAssembly.
#![allow(missing_docs, clippy::doc_markdown, clippy::many_single_char_names)]

use semantic_atlas_engine::consensus::{ConsensusOptions, consensus, hierarchy};
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::leiden::{LeidenOptions, leiden};
use semantic_atlas_engine::rng::Rng;
use std::io::Write;
use std::time::Instant;

const DIMS: usize = 8;

fn gaussian(rng: &mut Rng) -> f64 {
    // Box-Muller with the platform logarithm: only the benchmark input depends on it.
    let u = 1.0 - rng.next_f64();
    let v = rng.next_f64();
    (-2.0 * u.ln()).sqrt() * (2.0 * core::f64::consts::PI * v).cos()
}

fn knn_graph(n: usize, k: usize, spread: f64, seed: u32) -> Csr {
    let mut rng = Rng::new(seed);
    let centres: Vec<[f64; DIMS]> = (0..100)
        .map(|_| core::array::from_fn(|_| spread * gaussian(&mut rng)))
        .collect();
    let points: Vec<[f32; DIMS]> = (0..n)
        .map(|_| {
            let c = &centres[rng.below(100) as usize];
            core::array::from_fn(|d| (c[d] + gaussian(&mut rng)) as f32)
        })
        .collect();
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (i, p) in points.iter().enumerate() {
        best.clear();
        for (j, q) in points.iter().enumerate() {
            if i == j {
                continue;
            }
            let d: f32 = p.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
            if best.len() < k || d < best[k - 1].0 {
                let at = best.partition_point(|x| x.0 <= d);
                best.insert(at, (d, j as u32));
                best.truncate(k);
            }
        }
        for &(d, j) in &best {
            rows.push(i as u32);
            cols.push(j);
            vals.push(1.0 / (1.0 + d.sqrt()));
        }
    }
    let directed = Csr::from_triplets(n, &rows, &cols, &vals).unwrap();
    std::fs::create_dir_all("target/bench").unwrap();
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(format!("target/bench/knn-{n}.bin")).unwrap(),
    );
    f.write_all(&(n as u32).to_le_bytes()).unwrap();
    f.write_all(&(rows.len() as u32).to_le_bytes()).unwrap();
    for x in rows.iter().chain(&cols) {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
    for w in &vals {
        f.write_all(&w.to_le_bytes()).unwrap();
    }
    directed.symmetrize()
}

fn main() {
    let args: Vec<f64> = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect();
    let n = args.first().map_or(20_000, |&x| x as usize);
    let k = args.get(1).map_or(10, |&x| x as usize);
    let spread = args.get(2).copied().unwrap_or(1.5);
    let max_iterations = args.get(3).map_or(0, |&x| x as u32);
    let t = Instant::now();
    let g = knn_graph(n, k, spread, 2026);
    println!(
        "graph: {n} nodes, {} entries, mean degree {:.1}, built in {:.1} s",
        g.nnz(),
        g.nnz() as f64 / n as f64,
        t.elapsed().as_secs_f64()
    );
    let mut times = Vec::new();
    for seed in 0..5 {
        let t = Instant::now();
        let c = leiden(
            &g,
            &LeidenOptions {
                seed,
                max_iterations,
                ..LeidenOptions::default()
            },
            None,
            None,
        )
        .unwrap();
        let s = t.elapsed().as_secs_f64();
        times.push(s);
        println!(
            "leiden seed {seed}: {s:.3} s, {} clusters, Q {}, {} iterations",
            c.clusters, c.quality, c.iterations
        );
        if std::env::var_os("HISTORY").is_some() {
            println!("  history {:?}", c.history);
        }
    }
    times.sort_by(f64::total_cmp);
    println!("leiden median {:.3} s", times[times.len() / 2]);
    let t = Instant::now();
    let c = consensus(&g, &ConsensusOptions::default()).unwrap();
    println!(
        "consensus (10 runs): {:.3} s, {} clusters, Q {}, mean cluster stability {:.4}",
        t.elapsed().as_secs_f64(),
        c.communities.clusters,
        c.communities.quality,
        c.cluster_stability.iter().sum::<f64>() / c.cluster_stability.len() as f64
    );
    let t = Instant::now();
    let levels = hierarchy(&g, &[0.25, 1.0, 4.0], &ConsensusOptions::default()).unwrap();
    println!(
        "hierarchy (3 levels x 10 runs): {:.3} s, clusters {:?}",
        t.elapsed().as_secs_f64(),
        levels
            .iter()
            .map(|l| l.consensus.communities.clusters)
            .collect::<Vec<_>>()
    );
}
