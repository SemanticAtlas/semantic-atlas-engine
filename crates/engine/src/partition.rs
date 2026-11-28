//! Partitions of the nodes of a graph: validation of the input, canonical labels, cluster sizes
//! and connected components.
//!
//! A partition is a membership vector: `membership[i]` is the cluster label of node `i`. Results
//! of the engine use **canonical labels**: `0..k`, numbered by decreasing cluster size, ties broken
//! by the smallest node of each cluster. Two partitions are the same clustering if and only if
//! their canonical forms are equal.

use crate::graph::Csr;
use core::fmt;

/// Error returned for invalid community-detection input.
#[derive(Debug, Clone, PartialEq)]
pub enum CommunityError {
    /// The graph is not symmetric: `w(i, j) != w(j, i)` (use `Csr::symmetrize`).
    NotSymmetric {
        /// Row of the first mismatch.
        i: u32,
        /// Column of the first mismatch.
        j: u32,
    },
    /// The graph has a self-loop on this node (use `Csr::symmetrize`, which removes them).
    SelfLoop(u32),
    /// A weight is negative.
    NegativeWeight,
    /// A vector has the wrong length.
    LengthMismatch {
        /// What the vector holds.
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Length given.
        got: usize,
    },
    /// A cluster label is not below the number of nodes, where that is required.
    LabelOutOfRange {
        /// Offending label.
        label: u32,
        /// Number of nodes.
        n: usize,
    },
    /// A parameter is out of its domain.
    InvalidParameter(&'static str),
}

impl fmt::Display for CommunityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSymmetric { i, j } => {
                write!(f, "graph is not symmetric: w({i}, {j}) != w({j}, {i})")
            }
            Self::SelfLoop(i) => write!(f, "graph has a self-loop on node {i}"),
            Self::NegativeWeight => f.write_str("graph weights must not be negative"),
            Self::LengthMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected} values, got {got}"),
            Self::LabelOutOfRange { label, n } => {
                write!(f, "cluster label {label} out of range for {n} nodes")
            }
            Self::InvalidParameter(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for CommunityError {}

/// Checks that `g` is an undirected weighted graph: symmetric, without self-loops, with
/// non-negative weights. Costs O(m log d) for m entries and maximal degree d.
///
/// # Errors
/// [`CommunityError::NotSymmetric`], [`CommunityError::SelfLoop`] or
/// [`CommunityError::NegativeWeight`].
pub fn check_undirected(g: &Csr) -> Result<(), CommunityError> {
    for i in 0..g.n() {
        let (targets, weights) = g.row(i);
        for (&j, &w) in targets.iter().zip(weights) {
            if j as usize == i {
                return Err(CommunityError::SelfLoop(i as u32));
            }
            if w < 0.0 {
                return Err(CommunityError::NegativeWeight);
            }
            let (back, back_w) = g.row(j as usize);
            match back.binary_search(&(i as u32)) {
                Ok(k) if back_w[k].to_bits() == w.to_bits() => {}
                _ => {
                    return Err(CommunityError::NotSymmetric { i: i as u32, j });
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn check_length(
    what: &'static str,
    expected: usize,
    got: usize,
) -> Result<(), CommunityError> {
    if expected == got {
        Ok(())
    } else {
        Err(CommunityError::LengthMismatch {
            what,
            expected,
            got,
        })
    }
}

/// Dense labels `0..k` in order of first appearance, and `k`. Labels may be any `u32`.
/// Costs O(n log n).
#[must_use]
pub fn dense_labels(membership: &[u32]) -> (Vec<u32>, usize) {
    // u64 keys: every sort of the crate's community code shares one instantiation.
    let mut unique: Vec<u64> = membership.iter().map(|&x| u64::from(x)).collect();
    unique.sort_unstable();
    unique.dedup();
    let mut id = vec![u32::MAX; unique.len()];
    let mut k = 0u32;
    let dense = membership
        .iter()
        .map(|&label| {
            let u = unique.partition_point(|&x| x < u64::from(label));
            if id[u] == u32::MAX {
                id[u] = k;
                k += 1;
            }
            id[u]
        })
        .collect();
    (dense, k as usize)
}

/// Canonical labels: `0..k` by decreasing cluster size, ties by the smallest node of the cluster.
/// Returns the new membership and `k`. Labels may be any `u32`. Costs O(n log n).
#[must_use]
pub fn canonical(membership: &[u32]) -> (Vec<u32>, usize) {
    let (dense, k) = dense_labels(membership);
    // Dense labels follow first appearance, so the smallest node of label c precedes that of c + 1.
    let mut sizes = vec![0u32; k];
    for &c in &dense {
        sizes[c as usize] += 1;
    }
    // One u64 key per cluster, (decreasing size, label): unstable sorts of u64 keep the module small.
    let mut order: Vec<u64> = (0..k as u32)
        .map(|c| (u64::from(u32::MAX - sizes[c as usize]) << 32) | u64::from(c))
        .collect();
    order.sort_unstable();
    let mut rank = vec![0u32; k];
    for (r, &key) in order.iter().enumerate() {
        rank[key as u32 as usize] = r as u32;
    }
    (dense.iter().map(|&c| rank[c as usize]).collect(), k)
}

/// Nonzero cells `(a, b, count)` of the contingency table of two label vectors of the same length,
/// sorted by `(a, b)`. Costs O(n log n).
pub(crate) fn pair_counts(a: &[u32], b: &[u32]) -> Vec<(u32, u32, u64)> {
    let mut keys: Vec<u64> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (u64::from(x) << 32) | u64::from(y))
        .collect();
    keys.sort_unstable();
    let mut cells: Vec<(u32, u32, u64)> = Vec::new();
    for key in keys {
        let (x, y) = ((key >> 32) as u32, key as u32);
        match cells.last_mut() {
            Some(cell) if cell.0 == x && cell.1 == y => cell.2 += 1,
            _ => cells.push((x, y, 1)),
        }
    }
    cells
}

/// Number of nodes of each label `0..=max(label)`; labels must be below `membership.len()`.
///
/// # Errors
/// [`CommunityError::LabelOutOfRange`].
pub fn cluster_sizes(membership: &[u32]) -> Result<Vec<u32>, CommunityError> {
    let n = membership.len();
    let mut sizes = Vec::new();
    for &c in membership {
        if c as usize >= n {
            return Err(CommunityError::LabelOutOfRange { label: c, n });
        }
        if c as usize >= sizes.len() {
            sizes.resize(c as usize + 1, 0);
        }
        sizes[c as usize] += 1;
    }
    Ok(sizes)
}

/// Connected components of an undirected graph (edges of weight 0 included), labelled `0..k` in
/// order of their smallest node. Returns the labels and `k`. Costs O(n + m).
///
/// # Errors
/// The graph must be undirected, see [`check_undirected`].
pub fn connected_components(g: &Csr) -> Result<(Vec<u32>, usize), CommunityError> {
    check_undirected(g)?;
    Ok(components_where(g, |_, _| true))
}

/// Components of the subgraph keeping the edges `(i, j)` for which `keep(i, j)` holds.
pub(crate) fn components_where(g: &Csr, keep: impl Fn(usize, usize) -> bool) -> (Vec<u32>, usize) {
    let n = g.n();
    let mut label = vec![u32::MAX; n];
    let mut stack = Vec::new();
    let mut k = 0u32;
    for start in 0..n {
        if label[start] != u32::MAX {
            continue;
        }
        label[start] = k;
        stack.push(start as u32);
        while let Some(v) = stack.pop() {
            for &u in g.row(v as usize).0 {
                if label[u as usize] == u32::MAX && keep(v as usize, u as usize) {
                    label[u as usize] = k;
                    stack.push(u);
                }
            }
        }
        k += 1;
    }
    (label, k as usize)
}
