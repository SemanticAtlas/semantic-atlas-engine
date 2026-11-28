//! Structure of undirected graphs: k-core decomposition, articulation points and bridges.
//!
//! The graph is the undirected pattern of the matrix: `i` and `j` are linked when `i -> j` or
//! `j -> i` is stored; weights and self-loops are ignored. The depth-first searches use an
//! explicit stack, so a path of a million nodes needs no deep recursion.
// Mathematical notation (i, j, k, n, s, w...), as in the papers cited.
#![allow(clippy::many_single_char_names)]

use crate::graph::Csr;
use crate::measure::undirected_pattern;

/// Core number of every node (Batagelj and Zaversnik, 2003): the largest `k` such that the node
/// belongs to a subgraph where every node has degree at least `k`. O(n + m).
#[must_use]
pub fn core_numbers(g: &Csr) -> Vec<u32> {
    let p = undirected_pattern(g);
    let n = p.n();
    let mut degree: Vec<usize> = (0..n).map(|i| p.row(i).0.len()).collect();
    let max = degree.iter().copied().max().unwrap_or(0);
    // Bucket sort of the nodes by degree: `vert` sorted, `pos` its inverse, `bin` bucket starts.
    let mut bin = vec![0usize; max + 2];
    for &d in &degree {
        bin[d + 1] += 1;
    }
    for d in 0..=max {
        bin[d + 1] += bin[d];
    }
    let mut start = bin.clone();
    let mut vert = vec![0usize; n];
    let mut pos = vec![0usize; n];
    for v in 0..n {
        let d = degree[v];
        pos[v] = start[d];
        vert[pos[v]] = v;
        start[d] += 1;
    }
    for i in 0..n {
        let v = vert[i];
        for &u in p.row(v).0 {
            let u = u as usize;
            if degree[u] > degree[v] {
                // Move u to the front of its bucket, then shrink the bucket.
                let du = degree[u];
                let pu = pos[u];
                let pw = bin[du];
                let w = vert[pw];
                if u != w {
                    vert.swap(pu, pw);
                    pos[u] = pw;
                    pos[w] = pu;
                }
                bin[du] += 1;
                degree[u] -= 1;
            }
        }
    }
    degree.into_iter().map(|d| d as u32).collect()
}

const NONE: u32 = u32::MAX;

/// Depth-first search results of [`dfs`].
struct Cuts {
    articulation: Vec<bool>,
    bridges: Vec<(u32, u32)>,
}

/// Hopcroft-Tarjan low-link search, iterative.
fn dfs(g: &Csr) -> Cuts {
    let p = undirected_pattern(g);
    let n = p.n();
    let offsets = p.offsets();
    let targets = p.targets();
    let mut disc = vec![NONE; n];
    let mut low = vec![0u32; n];
    let mut parent = vec![NONE; n];
    let mut cuts = Cuts {
        articulation: vec![false; n],
        bridges: Vec::new(),
    };
    let mut stack: Vec<(u32, u32)> = Vec::new(); // (node, next edge position)
    let mut time = 0u32;
    for root in 0..n {
        if disc[root] != NONE {
            continue;
        }
        disc[root] = time;
        low[root] = time;
        time += 1;
        let mut root_children = 0;
        stack.push((root as u32, offsets[root]));
        while let Some(top) = stack.last_mut() {
            let v = top.0 as usize;
            if top.1 < offsets[v + 1] {
                let w = targets[top.1 as usize] as usize;
                top.1 += 1;
                if disc[w] == NONE {
                    parent[w] = v as u32;
                    disc[w] = time;
                    low[w] = time;
                    time += 1;
                    if v == root {
                        root_children += 1;
                    }
                    stack.push((w as u32, offsets[w]));
                } else if w as u32 != parent[v] {
                    low[v] = low[v].min(disc[w]);
                }
            } else {
                stack.pop();
                if let Some(&(u, _)) = stack.last() {
                    let u = u as usize;
                    low[u] = low[u].min(low[v]);
                    if low[v] > disc[u] {
                        cuts.bridges.push((u.min(v) as u32, u.max(v) as u32));
                    }
                    if u != root && low[v] >= disc[u] {
                        cuts.articulation[u] = true;
                    }
                }
            }
        }
        if root_children >= 2 {
            cuts.articulation[root] = true;
        }
    }
    cuts.bridges.sort_unstable();
    cuts
}

/// Articulation points (cut vertices): nodes whose removal increases the number of connected
/// components, sorted. O(n + m).
#[must_use]
pub fn articulation_points(g: &Csr) -> Vec<u32> {
    dfs(g)
        .articulation
        .iter()
        .enumerate()
        .filter_map(|(i, &a)| a.then_some(i as u32))
        .collect()
}

/// Bridges: links whose removal increases the number of connected components, as `(a, b)`
/// with `a < b`, sorted. O(n + m).
#[must_use]
pub fn bridges(g: &Csr) -> Vec<(u32, u32)> {
    dfs(g).bridges
}
