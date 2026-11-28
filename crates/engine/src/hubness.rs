//! Hubness of kNN graphs and three corrections.
//!
//! In high dimension a few points (hubs) appear in the kNN lists of very many others, and many
//! points (anti-hubs) in none (Radovanovic, Nanopoulos and Ivanovic, 2010). Hubness is measured
//! by the k-occurrence `N_k(x)`, the number of lists holding `x`, and by the skewness of its
//! distribution. Each correction computes a new weight for the pairs of a candidate kNN graph
//! (more candidates than `k` per node), re-ranks each row by it and keeps the best `k`: the
//! corrected lists, and their union as a weighted symmetric graph.
// Mathematical notation (i, j, k, n, s, w...), as in the papers cited.
#![allow(clippy::many_single_char_names)]

use crate::graph::Csr;
use crate::knn::{Symmetrization, symmetrize};

/// Smallest local scale, so that duplicates (distance 0 to the k-th neighbour) stay finite.
const MIN_SIGMA: f64 = 1e-6;

/// The best `k` entries of each row, by decreasing weight then increasing index; `k = 0` keeps
/// whole rows.
fn top_k(g: &Csr, i: usize, k: usize, out: &mut Vec<u32>) {
    out.clear();
    let (t, w) = g.row(i);
    if k == 0 || t.len() <= k {
        out.extend_from_slice(t);
        return;
    }
    let mut order: Vec<usize> = (0..t.len()).collect();
    order.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then(t[a].cmp(&t[b])));
    out.extend(order[..k].iter().map(|&p| t[p]));
}

/// k-occurrence: for each node, the number of rows whose best `k` entries hold it (`k = 0`:
/// whole rows, the in-degree).
#[must_use]
pub fn k_occurrence(g: &Csr, k: usize) -> Vec<u32> {
    let mut counts = vec![0u32; g.n()];
    let mut row = Vec::new();
    for i in 0..g.n() {
        top_k(g, i, k, &mut row);
        for &j in &row {
            counts[j as usize] += 1;
        }
    }
    counts
}

/// Skewness `m3 / m2^(3/2)` with the population moments (`scipy.stats.skew`, `bias=True`);
/// 0 for an empty or constant sample.
#[must_use]
pub fn skewness(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let (mut m2, mut m3) = (0.0, 0.0);
    for &x in values {
        let d = x - mean;
        m2 += d * d;
        m3 += d * d * d;
    }
    let (m2, m3) = (m2 / n, m3 / n);
    if m2 <= f64::EPSILON * mean.abs().max(1.0) {
        0.0
    } else {
        m3 / m2.powf(1.5)
    }
}

/// Hubness summary of a graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Hubness {
    /// k-occurrence of every node.
    pub counts: Vec<u32>,
    /// Skewness of the counts.
    pub skewness: f64,
    /// Mean of the counts.
    pub mean: f64,
    /// Population standard deviation of the counts.
    pub std: f64,
    /// Highest count.
    pub max: u32,
    /// Nodes in no list (anti-hubs).
    pub antihubs: usize,
}

/// k-occurrence and its summary, see [`k_occurrence`].
#[must_use]
pub fn hubness(g: &Csr, k: usize) -> Hubness {
    let counts = k_occurrence(g, k);
    let values: Vec<f64> = counts.iter().map(|&c| f64::from(c)).collect();
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let std = (values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n).sqrt();
    Hubness {
        skewness: skewness(&values),
        mean,
        std,
        max: counts.iter().copied().max().unwrap_or(0),
        antihubs: counts.iter().filter(|&&c| c == 0).count(),
        counts,
    }
}

/// Candidates per node recommended for [`correct_hubs`]: `CANDIDATE_FACTOR * k`.
pub const CANDIDATE_FACTOR: usize = 3;

/// A hubness correction of a kNN graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HubCorrection {
    /// Mutual kNN graph: keep `i - j` only when each is in the other's `k` best candidates;
    /// weight = similarity.
    Mutual,
    /// Shared nearest neighbours (Jarvis and Patrick, 1973): weight
    /// `|C+(i) ∩ C+(j)| / (K + 1)`, where `C+(i)` holds the `K` candidates of `i` and `i` itself.
    SharedNeighbours,
    /// Local scaling (Zelnik-Manor and Perona, 2004): weight `exp(-d_ij^2 / (sigma_i sigma_j))`
    /// with `d = 1 - similarity` and `sigma_i` the distance from `i` to its k-th neighbour.
    LocalScaling,
}

/// A corrected kNN graph.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrectedKnn {
    /// For each node, its `k` best candidates by corrected weight (ties: higher similarity,
    /// then lower index); for [`HubCorrection::Mutual`], the mutual graph itself.
    pub directed: Csr,
    /// Union of `directed` with its transpose (weights are symmetric), self-loops removed.
    pub symmetric: Csr,
}

/// Corrects the hubness of a kNN graph.
///
/// `candidates` is a directed kNN graph whose weights are similarities, with `K` entries per
/// row (an exact search with `K = CANDIDATE_FACTOR * k` is recommended). The corrected weight
/// is computed for every candidate pair, each row is re-ranked by it and its best `k` entries
/// are kept: a hub stays in a list only if the corrected weight still ranks it high. With
/// `K = k` the shared-neighbour and local-scaling corrections can only reorder the lists, so
/// they leave the k-occurrence unchanged. `k = 0` keeps every candidate.
#[must_use]
pub fn correct_hubs(candidates: &Csr, k: usize, method: HubCorrection) -> CorrectedKnn {
    let n = candidates.n();
    let width = |i: usize| candidates.row(i).0.len();
    let k_max = (0..n).map(width).max().unwrap_or(0);
    let k = if k == 0 { k_max } else { k };
    // Candidates of each row by decreasing similarity, ties by index.
    let ranked: Vec<Vec<(u32, f32)>> = (0..n)
        .map(|i| {
            let (t, w) = candidates.row(i);
            let mut r: Vec<(u32, f32)> = t.iter().copied().zip(w.iter().copied()).collect();
            r.retain(|&(j, _)| j as usize != i);
            r.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            r
        })
        .collect();
    if method == HubCorrection::Mutual {
        let directed = from_rows(n, ranked.iter().map(|r| &r[..r.len().min(k)]));
        let mutual = symmetrize(&directed, Symmetrization::Mutual);
        return CorrectedKnn {
            directed: mutual.clone(),
            symmetric: mutual,
        };
    }
    let weight: Box<dyn Fn(usize, u32, f32) -> f32> = if method == HubCorrection::SharedNeighbours {
        {
            // C+(i): the candidates of i with i inserted, sorted.
            let sets: Vec<Vec<u32>> = ranked
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let mut l: Vec<u32> = r.iter().map(|e| e.0).collect();
                    l.push(i as u32);
                    l.sort_unstable();
                    l
                })
                .collect();
            let denominator = (k_max + 1) as f64;
            Box::new(move |i, j, _| {
                (intersection(&sets[i], &sets[j as usize]) as f64 / denominator) as f32
            })
        }
    } else {
        {
            let sigma: Vec<f64> = ranked
                .iter()
                .map(|r| {
                    let far = r.get(k.min(r.len()).wrapping_sub(1)).map_or(1.0, |e| e.1);
                    (1.0 - f64::from(far)).max(MIN_SIGMA)
                })
                .collect();
            Box::new(move |i, j, s| {
                let d = (1.0 - f64::from(s)).max(0.0);
                (-(d * d) / (sigma[i] * sigma[j as usize])).exp() as f32
            })
        }
    };
    let rows: Vec<Vec<(u32, f32)>> = ranked
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut c: Vec<(u32, f32, f32)> =
                r.iter().map(|&(j, s)| (j, weight(i, j, s), s)).collect();
            c.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then(b.2.total_cmp(&a.2))
                    .then(a.0.cmp(&b.0))
            });
            c.truncate(k);
            c.into_iter().map(|(j, w, _)| (j, w)).collect()
        })
        .collect();
    let directed = from_rows(n, rows.iter().map(Vec::as_slice));
    let symmetric = symmetrize(&directed, Symmetrization::Union);
    CorrectedKnn {
        directed,
        symmetric,
    }
}

/// Number of common values of two sorted lists.
fn intersection(a: &[u32], b: &[u32]) -> usize {
    let (mut p, mut q, mut shared) = (0, 0, 0);
    while p < a.len() && q < b.len() {
        match a[p].cmp(&b[q]) {
            core::cmp::Ordering::Less => p += 1,
            core::cmp::Ordering::Greater => q += 1,
            core::cmp::Ordering::Equal => {
                shared += 1;
                p += 1;
                q += 1;
            }
        }
    }
    shared
}

/// Directed graph from rows of `(target, weight)`.
fn from_rows<'a>(n: usize, rows: impl Iterator<Item = &'a [(u32, f32)]>) -> Csr {
    let (mut r, mut t, mut w) = (Vec::new(), Vec::new(), Vec::new());
    for (i, row) in rows.enumerate() {
        for &(j, x) in row {
            r.push(i as u32);
            t.push(j);
            w.push(x);
        }
    }
    Csr::from_triplets(n, &r, &t, &w).expect("rows of a valid graph")
}
