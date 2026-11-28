//! Fixtures shared by the community-detection tests (see scripts/make-community-fixtures.py).
#![allow(dead_code, missing_docs)]

use flate2::read::GzDecoder;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::rng::Rng;
use serde_json::Value;
use std::io::Read;
use std::path::PathBuf;

pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

pub fn reference() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("communities-reference.json")).unwrap())
        .unwrap()
}

pub fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

/// Undirected graph from edge pairs and weights (both directions stored).
pub fn undirected(n: usize, edges: &[(u32, u32)], weights: &[f32]) -> Csr {
    let r: Vec<u32> = edges.iter().map(|e| e.0).collect();
    let c: Vec<u32> = edges.iter().map(|e| e.1).collect();
    Csr::from_triplets(n, &r, &c, weights).unwrap().symmetrize()
}

/// Zachary's karate club: (graph, factions), unweighted or with the networkx weights.
pub fn karate(weighted: bool) -> (Csr, Vec<u32>) {
    let r = reference();
    let k = &r["karate"];
    let edges: Vec<(u32, u32)> = k["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_u64().unwrap() as u32, e[1].as_u64().unwrap() as u32))
        .collect();
    let weights: Vec<f32> = if weighted {
        k["weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_f64().unwrap() as f32)
            .collect()
    } else {
        vec![1.0; edges.len()]
    };
    (undirected(34, &edges, &weights), u32s(&k["factions"]))
}

/// LFR graph of tests/fixtures: (graph, ground truth).
pub fn lfr(file: &str) -> (Csr, Vec<u32>) {
    let mut text = String::new();
    GzDecoder::new(std::fs::File::open(fixture(file)).unwrap())
        .read_to_string(&mut text)
        .unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let n: usize = lines
        .next()
        .unwrap()
        .strip_prefix("n ")
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(lines.next(), Some("membership"));
    let truth: Vec<u32> = lines
        .next()
        .unwrap()
        .split(' ')
        .map(|x| x.parse().unwrap())
        .collect();
    assert_eq!(lines.next(), Some("edges"));
    let edges: Vec<(u32, u32)> = lines
        .map(|l| {
            let mut it = l.split(' ').map(|x| x.parse::<u32>().unwrap());
            (it.next().unwrap(), it.next().unwrap())
        })
        .collect();
    (undirected(n, &edges, &vec![1.0; edges.len()]), truth)
}

/// Planted partition: `groups` groups of `size` nodes, each pair linked with probability `p_in`
/// inside a group and `p_out` across. Returns (graph, ground truth).
pub fn planted(groups: u32, size: u32, p_in: f64, p_out: f64, seed: u32) -> (Csr, Vec<u32>) {
    let n = groups * size;
    let mut rng = Rng::new(seed);
    let mut edges = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let p = if i / size == j / size { p_in } else { p_out };
            if rng.next_f64() < p {
                edges.push((i, j));
            }
        }
    }
    let truth = (0..n).map(|i| i / size).collect();
    (
        undirected(n as usize, &edges, &vec![1.0; edges.len()]),
        truth,
    )
}

/// Ring of cliques of the given sizes, consecutive cliques joined by one edge.
pub fn ring_of_cliques(sizes: &[u32]) -> (Csr, Vec<u32>) {
    let mut edges = Vec::new();
    let mut truth = Vec::new();
    let mut start = 0u32;
    let mut starts = Vec::new();
    for (c, &s) in sizes.iter().enumerate() {
        starts.push(start);
        for i in 0..s {
            truth.push(c as u32);
            for j in i + 1..s {
                edges.push((start + i, start + j));
            }
        }
        start += s;
    }
    if sizes.len() > 1 {
        for c in 0..sizes.len() {
            let next = (c + 1) % sizes.len();
            edges.push((starts[c], starts[next] + sizes[next] - 1));
        }
    }
    (
        undirected(start as usize, &edges, &vec![1.0; edges.len()]),
        truth,
    )
}

/// Same partition up to labels.
pub fn same_partition(a: &[u32], b: &[u32]) -> bool {
    semantic_atlas_engine::partition::canonical(a) == semantic_atlas_engine::partition::canonical(b)
}
