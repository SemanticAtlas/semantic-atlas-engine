//! Silhouette of a partition of vectors, with the cosine distance `d(i, j) = 1 - cos(v_i, v_j)`.
//!
//! `s(i) = (b - a) / max(a, b)`, where `a` is the mean distance from `i` to the other members
//! of its cluster and `b` the smallest mean distance to another cluster (Rousseeuw, 1987);
//! `s(i) = 0` for a node alone in its cluster, as scikit-learn.
//!
//! The mean cosine distance from `i` to a cluster `C` is `1 - u_i . (sum_{j in C} u_j) / |C|`
//! with `u` the normalised vectors, so the cluster sums give the exact silhouette in
//! O(n K d) for K clusters instead of O(n^2 d) pairs. Sums are in `f64`.
// Mathematical notation (i, j, k, n, s, w...), as in the papers cited.
#![allow(clippy::many_single_char_names)]

use crate::knn::VectorSet;
use crate::measure::{MeasureError, check_len};
use crate::rng::Rng;

/// Which nodes are evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    /// Every node.
    Exact,
    /// `count` nodes drawn without replacement with the seeded generator (every node if
    /// `count >= n`). Each sampled value is exact; the cluster and overall means are estimates.
    Nodes {
        /// Number of nodes.
        count: usize,
        /// Seed of the sample.
        seed: u32,
    },
}

/// Silhouette values.
#[derive(Debug, Clone, PartialEq)]
pub struct Silhouette {
    /// Evaluated nodes, increasing.
    pub nodes: Vec<u32>,
    /// `s(i)` of each evaluated node, in `[-1, 1]`.
    pub values: Vec<f64>,
    /// Mean of the evaluated members of each cluster id (`max label + 1` values; 0 without any).
    pub clusters: Vec<f64>,
    /// Evaluated members of each cluster id.
    pub cluster_sizes: Vec<u32>,
    /// Mean over the evaluated nodes.
    pub mean: f64,
}

/// Silhouette of the partition `labels` (one cluster id per vector, below `n`).
///
/// # Errors
/// If `labels` does not have `n` values or holds an id `>= n`, fewer than two clusters are
/// non-empty, a vector is zero, or the sample size is 0.
pub fn silhouette(
    v: &VectorSet<'_>,
    labels: &[u32],
    sampling: Sampling,
) -> Result<Silhouette, MeasureError> {
    let (n, dims) = (v.n(), v.dims());
    check_len("labels", n, labels.len())?;
    if labels.iter().any(|&l| l as usize >= n) {
        return Err(MeasureError::InvalidParameter(
            "cluster ids must be below n",
        ));
    }
    let nodes = sample_nodes(n, sampling)?;
    let k = labels.iter().max().map_or(0, |&l| l as usize + 1);
    let mut size = vec![0usize; k];
    for &l in labels {
        size[l as usize] += 1;
    }
    if size.iter().filter(|&&s| s > 0).count() < 2 {
        return Err(MeasureError::InvalidParameter(
            "the silhouette needs at least two non-empty clusters",
        ));
    }
    let inv_norm: Vec<f64> = (0..n)
        .map(|i| {
            let s: f64 = v.row(i).iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            if s > 0.0 {
                Ok(1.0 / s.sqrt())
            } else {
                Err(MeasureError::InvalidParameter(
                    "the cosine distance needs non-zero vectors",
                ))
            }
        })
        .collect::<Result<_, _>>()?;
    // Sum of the normalised vectors of each cluster.
    let mut sums = vec![0.0f64; k * dims];
    for i in 0..n {
        let s = &mut sums[labels[i] as usize * dims..][..dims];
        for (acc, &x) in s.iter_mut().zip(v.row(i)) {
            *acc += f64::from(x) * inv_norm[i];
        }
    }
    let mut u = vec![0.0f64; dims];
    let values: Vec<f64> = nodes
        .iter()
        .map(|&i| {
            let i = i as usize;
            let own = labels[i] as usize;
            if size[own] == 1 {
                return 0.0;
            }
            for (x, &y) in u.iter_mut().zip(v.row(i)) {
                *x = f64::from(y) * inv_norm[i];
            }
            let self_dot: f64 = u.iter().map(|x| x * x).sum();
            let mut a = 0.0;
            let mut b = f64::INFINITY;
            for c in 0..k {
                if size[c] == 0 {
                    continue;
                }
                let d: f64 = u
                    .iter()
                    .zip(&sums[c * dims..][..dims])
                    .map(|(x, y)| x * y)
                    .sum();
                if c == own {
                    a = 1.0 - (d - self_dot) / (size[c] - 1) as f64;
                } else {
                    b = b.min(1.0 - d / size[c] as f64);
                }
            }
            let m = a.max(b);
            if m > 0.0 {
                ((b - a) / m).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let mut clusters = vec![0.0; k];
    let mut cluster_sizes = vec![0u32; k];
    for (&i, &s) in nodes.iter().zip(&values) {
        clusters[labels[i as usize] as usize] += s;
        cluster_sizes[labels[i as usize] as usize] += 1;
    }
    for (c, &m) in clusters.iter_mut().zip(&cluster_sizes) {
        if m > 0 {
            *c /= f64::from(m);
        }
    }
    let mean = values.iter().sum::<f64>() / values.len().max(1) as f64;
    Ok(Silhouette {
        nodes,
        values,
        clusters,
        cluster_sizes,
        mean,
    })
}

/// The evaluated nodes, increasing.
fn sample_nodes(n: usize, sampling: Sampling) -> Result<Vec<u32>, MeasureError> {
    Ok(match sampling {
        Sampling::Nodes { count: 0, .. } => {
            return Err(MeasureError::InvalidParameter(
                "sample size must be positive",
            ));
        }
        Sampling::Nodes { count, seed } if count < n => {
            let mut perm: Vec<u32> = (0..n as u32).collect();
            let mut rng = Rng::new(seed);
            for i in 0..count {
                let j = i + rng.below((n - i) as u64) as usize;
                perm.swap(i, j);
            }
            perm.truncate(count);
            perm.sort_unstable();
            perm
        }
        _ => (0..n as u32).collect(),
    })
}
