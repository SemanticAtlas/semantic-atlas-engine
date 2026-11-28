//! Leiden community detection (Traag, Waltman and van Eck, 2019, "From Louvain to Leiden:
//! guaranteeing well-connected communities", Sci. Rep. 9:5233).
//!
//! Each iteration runs, from the current partition P of the original graph:
//!
//! 1. **fast local moving**: nodes are visited from a queue (initially in a seeded random order);
//!    a node moves to the neighbouring community, or to an empty one, with the largest quality
//!    gain if that gain is positive, and its neighbours outside the new community are queued again;
//! 2. **refinement**: inside each community of P, starting from singletons, only nodes still alone
//!    and well connected to their community are merged, into well-connected sub-communities
//!    chosen at random with probability ∝ exp(gain / θ) among the non-negative gains, so every
//!    refined community is a γ-connected subset;
//! 3. **aggregation** of the graph by the refined partition, the aggregate nodes starting in the
//!    community of P that holds them; then back to 1 on the aggregate graph, until every
//!    community is a single node (or the refinement merges nothing).
//!
//! Iterations repeat until one changes nothing (or `max_iterations`). The quality functions are
//! modularity with resolution γ and the constant Potts model (CPM). Every random choice comes
//! from one seeded [`Rng`], node orders and sums are fixed, and the exponential is
//! [`detmath::exp`], so a seed gives the same partition bit for bit on every platform.
//!
//! See `docs/METRICS.md` for the definitions and `docs/ARCHITECTURE.md` for the design choices.

// Mathematical notation, in the code and the documentation: A_ij, k_i, δ(c_i, c_j), Σ_c.
#![allow(
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use crate::detmath;
use crate::graph::Csr;
use crate::partition::{
    CommunityError, canonical, check_length, check_undirected, components_where, dense_labels,
};
use crate::quality;
use crate::rng::Rng;
use std::collections::{BinaryHeap, VecDeque};

/// Quality function optimised by Leiden.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Objective {
    /// Modularity with resolution γ: 1/(2m) Σ_ij (A_ij − γ k_i k_j / 2m) δ(c_i, c_j).
    #[default]
    Modularity,
    /// Constant Potts model: Σ_ij (A_ij − γ n_i n_j) δ(c_i, c_j), unit node weights.
    Cpm,
}

/// Parameters of [`leiden`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeidenOptions {
    /// Quality function.
    pub objective: Objective,
    /// Resolution γ ≥ 0: larger values give smaller communities.
    pub resolution: f64,
    /// Randomness θ ≥ 0 of the refinement, in units of edge weight (0 merges greedily).
    pub theta: f64,
    /// Maximal number of iterations; 0 runs until an iteration changes nothing (at most
    /// [`MAX_ITERATIONS`]).
    pub max_iterations: u32,
    /// Seed of the random generator.
    pub seed: u32,
    /// Clusters smaller than this are merged into their most connected neighbour (0 or 1: off).
    pub min_size: u32,
}

impl Default for LeidenOptions {
    fn default() -> Self {
        Self {
            objective: Objective::Modularity,
            resolution: 1.0,
            theta: 0.01,
            max_iterations: 0,
            seed: 0,
            min_size: 0,
        }
    }
}

/// Upper bound on the iterations when `max_iterations` is 0.
pub const MAX_ITERATIONS: u32 = 1000;

/// A partition found by [`leiden`].
#[derive(Debug, Clone, PartialEq)]
pub struct Communities {
    /// Canonical cluster label of each node (see [`canonical`]).
    pub membership: Vec<u32>,
    /// Number of clusters.
    pub clusters: usize,
    /// Quality of `membership` on the input graph: modularity, or CPM as in [`quality::cpm`].
    pub quality: f64,
    /// Iterations run.
    pub iterations: u32,
    /// Whether the last iteration changed nothing.
    pub stable: bool,
    /// Quality (same scale as `quality`) before the first iteration and after each iteration,
    /// before the merging of small clusters.
    pub history: Vec<f64>,
    /// Communities split by the final connectivity check. Leiden guarantees connected
    /// communities, so this is 0 in practice; the check is a safeguard (splitting a disconnected
    /// community always increases the quality).
    pub splits: u32,
}

/// Graph of one level: symmetric adjacency without the diagonal, self-loop weight of each node
/// (internal weight of an aggregate, each edge counted once) and node weight (strength for
/// modularity, number of original nodes for CPM).
#[derive(Debug, Clone)]
pub(crate) struct Network {
    offsets: Vec<u32>,
    targets: Vec<u32>,
    weights: Vec<f64>,
    self_w: Vec<f64>,
    node_w: Vec<f64>,
}

impl Network {
    /// Network of a checked undirected graph; node weights are strengths for modularity, ones for
    /// CPM, or the given ones.
    pub(crate) fn new(g: &Csr, objective: Objective, node_w: Option<Vec<f64>>) -> Self {
        let weights: Vec<f64> = g.weights().iter().map(|&w| f64::from(w)).collect();
        let n = g.n();
        let node_w = node_w.unwrap_or_else(|| match objective {
            Objective::Modularity => (0..n)
                .map(|i| g.row(i).1.iter().map(|&w| f64::from(w)).sum())
                .collect(),
            Objective::Cpm => vec![1.0; n],
        });
        Self {
            offsets: g.offsets().to_vec(),
            targets: g.targets().to_vec(),
            weights,
            self_w: vec![0.0; n],
            node_w,
        }
    }

    fn n(&self) -> usize {
        self.node_w.len()
    }

    fn row(&self, v: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.offsets[v] as usize, self.offsets[v + 1] as usize);
        (&self.targets[a..b], &self.weights[a..b])
    }

    /// Unnormalised quality H = Σ_c e_c − ρ/2 Σ_c A_c² of dense labels `comm` (`k` labels).
    fn quality(&self, comm: &[u32], k: usize, rho: f64) -> f64 {
        let mut internal = vec![0.0; k];
        let mut weight = vec![0.0; k];
        for v in 0..self.n() {
            let c = comm[v] as usize;
            weight[c] += self.node_w[v];
            internal[c] += self.self_w[v];
            let (targets, weights) = self.row(v);
            let mut twice = 0.0;
            for (&u, &w) in targets.iter().zip(weights) {
                if comm[u as usize] as usize == c {
                    twice += w;
                }
            }
            internal[c] += 0.5 * twice;
        }
        (0..k)
            .map(|c| internal[c] - 0.5 * rho * weight[c] * weight[c])
            .sum()
    }

    /// Aggregate network of the dense labels `labels` (`k` labels).
    fn aggregate(&self, labels: &[u32], k: usize) -> Self {
        let n = self.n();
        let mut start = vec![0u32; k + 1];
        for &c in labels {
            start[c as usize + 1] += 1;
        }
        for c in 0..k {
            start[c + 1] += start[c];
        }
        let mut members = vec![0u32; n];
        let mut fill = start.clone();
        for (v, &c) in labels.iter().enumerate() {
            members[fill[c as usize] as usize] = v as u32;
            fill[c as usize] += 1;
        }
        let mut offsets = Vec::with_capacity(k + 1);
        offsets.push(0u32);
        let mut targets = Vec::new();
        let mut weights = Vec::new();
        let mut self_w = vec![0.0; k];
        let mut node_w = vec![0.0; k];
        let mut acc = vec![0.0f64; k];
        let mut seen = vec![false; k];
        let mut touched: Vec<u32> = Vec::new();
        for c in 0..k {
            let mut twice = 0.0;
            for &v in &members[start[c] as usize..start[c + 1] as usize] {
                let v = v as usize;
                self_w[c] += self.self_w[v];
                node_w[c] += self.node_w[v];
                let (ts, ws) = self.row(v);
                for (&u, &w) in ts.iter().zip(ws) {
                    let d = labels[u as usize];
                    if d as usize == c {
                        twice += w;
                    } else {
                        if !seen[d as usize] {
                            seen[d as usize] = true;
                            touched.push(d);
                        }
                        acc[d as usize] += w;
                    }
                }
            }
            self_w[c] += 0.5 * twice;
            // Rows keep the order of first contact: deterministic, and no sort needed.
            for &d in &touched {
                targets.push(d);
                weights.push(acc[d as usize]);
                acc[d as usize] = 0.0;
                seen[d as usize] = false;
            }
            touched.clear();
            offsets.push(targets.len() as u32);
        }
        Self {
            offsets,
            targets,
            weights,
            self_w,
            node_w,
        }
    }
}

/// Dense labels in order of first appearance for labels below `labels.len()`, in O(n).
fn dense_small(labels: &[u32]) -> (Vec<u32>, usize) {
    let mut id = vec![u32::MAX; labels.len()];
    let mut k = 0u32;
    let dense = labels
        .iter()
        .map(|&c| {
            if id[c as usize] == u32::MAX {
                id[c as usize] = k;
                k += 1;
            }
            id[c as usize]
        })
        .collect();
    (dense, k as usize)
}

/// Seeded random permutation of `0..n`.
fn permutation(n: usize, rng: &mut Rng) -> Vec<u32> {
    let mut order: Vec<u32> = (0..n as u32).collect();
    rng.shuffle(&mut order);
    order
}

/// Fast local moving (Algorithm A.2, `MoveNodesFast`). `comm` holds labels below `net.n()`.
/// Returns whether a node moved.
fn move_nodes(net: &Network, comm: &mut [u32], fixed: &[bool], rho: f64, rng: &mut Rng) -> bool {
    let n = net.n();
    let mut comm_w = vec![0.0f64; n];
    let mut comm_n = vec![0u32; n];
    for v in 0..n {
        comm_w[comm[v] as usize] += net.node_w[v];
        comm_n[comm[v] as usize] += 1;
    }
    // Empty community ids, the smallest on top.
    let mut empty: Vec<u32> = (0..n as u32)
        .rev()
        .filter(|&c| comm_n[c as usize] == 0)
        .collect();
    let mut queue: VecDeque<u32> = permutation(n, rng).into();
    let mut queued = vec![true; n];
    let mut edge_w = vec![0.0f64; n];
    let mut seen = vec![false; n];
    let mut touched: Vec<u32> = Vec::new();
    let mut moved = false;
    while let Some(v) = queue.pop_front() {
        let v = v as usize;
        queued[v] = false;
        if fixed[v] {
            continue;
        }
        let current = comm[v];
        let a = net.node_w[v];
        seen[current as usize] = true;
        touched.push(current);
        let (targets, weights) = net.row(v);
        let mut edge_sum = 0.0;
        let mut linked = false;
        for (&u, &w) in targets.iter().zip(weights) {
            let c = comm[u as usize];
            if !seen[c as usize] {
                seen[c as usize] = true;
                touched.push(c);
            }
            edge_w[c as usize] += w;
            edge_sum += w;
            linked |= c == current;
        }
        comm_w[current as usize] -= a;
        comm_n[current as usize] -= 1;
        let stay = edge_w[current as usize] - rho * a * comm_w[current as usize];
        let (mut best, mut best_gain) = (current, stay);
        for &c in &touched[1..] {
            let gain = edge_w[c as usize] - rho * a * comm_w[c as usize];
            if gain > best_gain {
                best = c;
                best_gain = gain;
            }
        }
        if comm_n[current as usize] > 0
            && best_gain < 0.0
            && let Some(&e) = empty.last()
        {
            best = e;
            best_gain = 0.0;
        }
        // Rounding guard: a move must gain more than the noise of the sums it compares.
        let scale = edge_sum + rho * a * (comm_w[current as usize] + comm_w[best as usize]);
        if best != current && best_gain - stay <= 1e-10 * scale {
            best = current;
        }
        // A node without any edge into its community (only possible with a zero node weight, as
        // for an isolated node under modularity, where every move gains 0) leaves it for an empty
        // one: the quality is unchanged and the community stays connected.
        if best == current
            && comm_n[current as usize] > 0
            && !linked
            && let Some(&e) = empty.last()
        {
            best = e;
        }
        for &c in &touched {
            edge_w[c as usize] = 0.0;
            seen[c as usize] = false;
        }
        touched.clear();
        if empty.last() == Some(&best) {
            empty.pop();
        }
        comm[v] = best;
        comm_w[best as usize] += a;
        comm_n[best as usize] += 1;
        if best != current {
            moved = true;
            if comm_n[current as usize] == 0 {
                empty.push(current);
            }
            for &u in targets {
                let u = u as usize;
                if !queued[u] && comm[u] != best && !fixed[u] {
                    queued[u] = true;
                    queue.push_back(u as u32);
                }
            }
        }
    }
    moved
}

/// Refinement (Algorithm A.2, `RefinePartition` and `MergeNodesSubset`) of the partition `comm`
/// (dense labels, `k` of them). Returns the refined dense labels and their number.
fn refine(
    net: &Network,
    comm: &[u32],
    k: usize,
    rho: f64,
    theta: f64,
    rng: &mut Rng,
) -> (Vec<u32>, usize) {
    let n = net.n();
    let mut cluster: Vec<u32> = (0..n as u32).collect();
    let mut cluster_w = net.node_w.clone();
    let mut total = vec![0.0f64; k];
    let mut external = vec![0.0f64; n];
    for v in 0..n {
        total[comm[v] as usize] += net.node_w[v];
        let (targets, weights) = net.row(v);
        for (&u, &w) in targets.iter().zip(weights) {
            if comm[u as usize] == comm[v] {
                external[v] += w;
            }
        }
    }
    let mut singleton = vec![true; n];
    let mut edge_w = vec![0.0f64; n];
    let mut seen = vec![false; n];
    let mut touched: Vec<u32> = Vec::new();
    let mut candidates: Vec<(u32, f64)> = Vec::new();
    for v in permutation(n, rng) {
        let v = v as usize;
        let s = comm[v];
        let all = total[s as usize];
        let a = net.node_w[v];
        // Only nodes still alone, and well connected to their community, may move.
        if !singleton[v] || external[v] < rho * a * (all - a) {
            continue;
        }
        cluster_w[v] = 0.0;
        external[v] = 0.0;
        seen[v] = true;
        touched.push(v as u32);
        let (targets, weights) = net.row(v);
        for (&u, &w) in targets.iter().zip(weights) {
            if comm[u as usize] != s {
                continue;
            }
            let c = cluster[u as usize];
            if !seen[c as usize] {
                seen[c as usize] = true;
                touched.push(c);
            }
            edge_w[c as usize] += w;
        }
        // Well-connected clusters with a non-negative gain; the empty cluster of v always is one.
        let mut max_gain = f64::NEG_INFINITY;
        for &c in &touched {
            let cw = cluster_w[c as usize];
            if external[c as usize] >= rho * cw * (all - cw) {
                let gain = edge_w[c as usize] - rho * a * cw;
                if gain >= 0.0 {
                    candidates.push((c, gain));
                    max_gain = max_gain.max(gain);
                }
            }
        }
        let chosen = if theta > 0.0 {
            // Probability ∝ exp(gain / θ), shifted by the largest gain so it cannot overflow.
            let mut cumulative = 0.0;
            for cand in &mut candidates {
                cumulative += detmath::exp((cand.1 - max_gain) / theta);
                cand.1 = cumulative;
            }
            let r = cumulative * rng.next_f64();
            candidates
                .iter()
                .find(|cand| cand.1 > r)
                .map_or(v as u32, |cand| cand.0)
        } else {
            candidates
                .iter()
                .find(|cand| cand.1 >= max_gain)
                .map_or(v as u32, |cand| cand.0)
        };
        candidates.clear();
        for &c in &touched {
            edge_w[c as usize] = 0.0;
            seen[c as usize] = false;
        }
        touched.clear();
        cluster_w[chosen as usize] += a;
        for (&u, &w) in targets.iter().zip(weights) {
            if comm[u as usize] != s {
                continue;
            }
            if cluster[u as usize] == chosen {
                external[chosen as usize] -= w;
            } else {
                external[chosen as usize] += w;
            }
        }
        if chosen as usize != v {
            cluster[v] = chosen;
            singleton[chosen as usize] = false;
        }
    }
    dense_small(&cluster)
}

/// One Leiden iteration (Algorithm A.1) from the dense labels `membership` of the base network.
/// Returns whether the partition changed.
fn iterate(
    base: &Network,
    membership: &mut [u32],
    fixed: &[bool],
    rho: f64,
    theta: f64,
    rng: &mut Rng,
) -> bool {
    let mut owned: Option<Network> = None;
    let mut comm = membership.to_vec();
    let mut fixed_level = fixed.to_vec();
    let mut node_of: Vec<u32> = (0..base.n() as u32).collect();
    let mut changed = false;
    loop {
        let net = owned.as_ref().unwrap_or(base);
        changed |= move_nodes(net, &mut comm, &fixed_level, rho, rng);
        let (dense, k) = dense_small(&comm);
        comm = dense;
        if k == net.n() {
            break;
        }
        let (refined, kr) = refine(net, &comm, k, rho, theta, rng);
        if kr == net.n() {
            break; // the refinement merged nothing: aggregating would not shrink the graph
        }
        let aggregate = net.aggregate(&refined, kr);
        let mut next = vec![0u32; kr];
        let mut next_fixed = vec![false; kr];
        for v in 0..net.n() {
            let r = refined[v] as usize;
            next[r] = comm[v];
            next_fixed[r] |= fixed_level[v];
        }
        for x in &mut node_of {
            *x = refined[*x as usize];
        }
        comm = next;
        fixed_level = next_fixed;
        owned = Some(aggregate);
    }
    for (m, &x) in membership.iter_mut().zip(&node_of) {
        *m = comm[x as usize];
    }
    changed
}

/// Result of the optimisation on a network, before canonical labels and quality reporting.
pub(crate) struct Optimised {
    pub(crate) membership: Vec<u32>,
    pub(crate) iterations: u32,
    pub(crate) stable: bool,
    pub(crate) history: Vec<f64>,
    pub(crate) splits: u32,
}

/// Leiden on the network `net` of graph `g` (same rows), with the normalised resolution `rho` (γ / 2m for modularity, γ for CPM),
/// from dense labels `start`; `history` holds H, unnormalised.
pub(crate) fn optimise(
    g: &Csr,
    net: &Network,
    rho: f64,
    start: Vec<u32>,
    fixed: &[bool],
    opts: &LeidenOptions,
) -> Optimised {
    let mut rng = Rng::new(opts.seed);
    let mut membership = start;
    let quality = |m: &[u32]| {
        let (d, k) = dense_small(m);
        net.quality(&d, k, rho)
    };
    let mut history = vec![quality(&membership)];
    let limit = if opts.max_iterations == 0 {
        MAX_ITERATIONS
    } else {
        opts.max_iterations
    };
    let mut iterations = 0;
    let mut stable = false;
    while iterations < limit {
        let changed = iterate(net, &mut membership, fixed, rho, opts.theta, &mut rng);
        iterations += 1;
        history.push(quality(&membership));
        if !changed {
            stable = true;
            break;
        }
    }
    // Safeguard: split any community that is not connected in the network (never seen in tests),
    // except those holding fixed nodes, whose constraint wins over connectivity.
    let (before, split, after) = split_disconnected(g, &membership, fixed);
    Optimised {
        membership: split,
        iterations,
        stable,
        history,
        splits: (after - before) as u32,
    }
}

/// Splits the communities of `membership` into their connected parts, except the communities
/// holding a fixed node. Returns the number of communities before, the new dense labels and their
/// number.
fn split_disconnected(g: &Csr, membership: &[u32], fixed: &[bool]) -> (usize, Vec<u32>, usize) {
    let (dense, before) = dense_labels(membership);
    let (components, k) = components_where(g, |i, j| dense[i] == dense[j]);
    let mut holds_fixed = vec![false; before];
    for (i, &f) in fixed.iter().enumerate() {
        holds_fixed[dense[i] as usize] |= f;
    }
    let labels: Vec<u32> = (0..dense.len())
        .map(|i| {
            if holds_fixed[dense[i] as usize] {
                (k + dense[i] as usize) as u32
            } else {
                components[i]
            }
        })
        .collect();
    let (split, after) = dense_labels(&labels);
    (before, split, after)
}

pub(crate) fn check_options(opts: &LeidenOptions) -> Result<(), CommunityError> {
    if !(opts.resolution.is_finite() && opts.resolution >= 0.0) {
        return Err(CommunityError::InvalidParameter(
            "resolution must be finite and non-negative",
        ));
    }
    if !(opts.theta.is_finite() && opts.theta >= 0.0) {
        return Err(CommunityError::InvalidParameter(
            "theta must be finite and non-negative",
        ));
    }
    Ok(())
}

/// Normalised resolution ρ of the gains e − ρ a_v A_C, and the factor from H to the reported
/// quality (modularity H / m, CPM 2 H). `None` for a graph without edge weight under modularity.
pub(crate) fn scales(net: &Network, opts: &LeidenOptions) -> Option<(f64, f64)> {
    match opts.objective {
        Objective::Modularity => {
            let two_m: f64 = net.node_w.iter().sum();
            (two_m > 0.0).then(|| (opts.resolution / two_m, 2.0 / two_m))
        }
        Objective::Cpm => Some((opts.resolution, 2.0)),
    }
}

/// Quality of `membership` on `g` as reported in [`Communities::quality`].
pub(crate) fn reported_quality(g: &Csr, membership: &[u32], opts: &LeidenOptions) -> f64 {
    let q = match opts.objective {
        Objective::Modularity => quality::modularity(g, membership, opts.resolution),
        Objective::Cpm => quality::cpm(g, membership, opts.resolution),
    };
    q.unwrap_or(f64::NAN)
}

/// Dense starting labels from an optional initial membership: nodes beyond its length or labelled
/// `u32::MAX` start alone.
pub(crate) fn starting_labels(
    n: usize,
    initial: Option<&[u32]>,
) -> Result<Vec<u32>, CommunityError> {
    let Some(initial) = initial else {
        return Ok((0..n as u32).collect());
    };
    if initial.len() > n {
        return Err(CommunityError::LengthMismatch {
            what: "initial membership (at most one label per node)",
            expected: n,
            got: initial.len(),
        });
    }
    // Labelled nodes keep their (dense) label; the others get fresh labels after them.
    let labelled: Vec<u32> = initial.iter().copied().filter(|&l| l != u32::MAX).collect();
    let (dense, k) = dense_labels(&labelled);
    let mut next = k as u32;
    let mut it = dense.into_iter();
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        match initial.get(i) {
            Some(&l) if l != u32::MAX => labels.push(it.next().unwrap_or(0)),
            _ => {
                labels.push(next);
                next += 1;
            }
        }
    }
    Ok(labels)
}

/// Finds communities with the Leiden algorithm.
///
/// `initial` warm-starts from a previous membership (any labels; nodes beyond its length or
/// labelled `u32::MAX` start alone). `fixed[i]` keeps node `i` in its starting community: fixed
/// nodes that start together stay together, fixed nodes that start apart stay apart, and other
/// nodes may still join or leave their communities. A community holding fixed nodes may then be
/// disconnected (the constraint wins); all others are connected. Costs about O(m) per pass of local moving.
///
/// # Errors
/// Invalid graph (see [`check_undirected`]), parameters out of range, or vectors of the wrong
/// length.
pub fn leiden(
    g: &Csr,
    opts: &LeidenOptions,
    initial: Option<&[u32]>,
    fixed: Option<&[bool]>,
) -> Result<Communities, CommunityError> {
    check_undirected(g)?;
    check_options(opts)?;
    let n = g.n();
    let start = starting_labels(n, initial)?;
    let no_fixed;
    let fixed = if let Some(f) = fixed {
        check_length("fixed nodes", n, f.len())?;
        f
    } else {
        no_fixed = vec![false; n];
        &no_fixed
    };
    let net = Network::new(g, opts.objective, None);
    let Some((rho, factor)) = scales(&net, opts) else {
        // No edge weight: modularity is 0 for every partition; keep the starting one, split into
        // its connected parts like any result.
        let (_, split, _) = split_disconnected(g, &start, fixed);
        return Ok(finish(g, split, 0, true, vec![0.0], 0, opts));
    };
    let out = optimise(g, &net, rho, start, fixed, opts);
    let history = out.history.iter().map(|h| h * factor).collect();
    Ok(finish(
        g,
        out.membership,
        out.iterations,
        out.stable,
        history,
        out.splits,
        opts,
    ))
}

pub(crate) fn finish(
    g: &Csr,
    membership: Vec<u32>,
    iterations: u32,
    stable: bool,
    history: Vec<f64>,
    splits: u32,
    opts: &LeidenOptions,
) -> Communities {
    let merged = if opts.min_size > 1 {
        merge_small(g, &membership, opts.min_size)
    } else {
        membership
    };
    let (membership, clusters) = canonical(&merged);
    let quality = reported_quality(g, &membership, opts);
    Communities {
        membership,
        clusters,
        quality,
        iterations,
        stable,
        history,
        splits,
    }
}

/// Merges every cluster with fewer than `min_size` nodes into the neighbouring cluster with the
/// strongest connection (largest total edge weight; ties to the cluster that comes first in node
/// order), smallest clusters first, until no small cluster has a neighbour. A small cluster without any edge leaving it (a
/// whole connected component, or several) stays apart. Returns canonical labels.
///
/// # Errors
/// Invalid graph or membership of the wrong length.
pub fn merge_small_clusters(
    g: &Csr,
    membership: &[u32],
    min_size: u32,
) -> Result<Vec<u32>, CommunityError> {
    check_undirected(g)?;
    check_length("membership", g.n(), membership.len())?;
    Ok(canonical(&merge_small(g, membership, min_size)).0)
}

fn merge_small(g: &Csr, membership: &[u32], min_size: u32) -> Vec<u32> {
    let (dense, k) = dense_labels(membership);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); k];
    for (i, &c) in dense.iter().enumerate() {
        members[c as usize].push(i as u32);
    }
    let mut size: Vec<u32> = members.iter().map(|m| m.len() as u32).collect();
    // Union-find: root[c] == c while c is alive.
    let mut root: Vec<u32> = (0..k as u32).collect();
    let find = |root: &mut Vec<u32>, mut c: u32| {
        while root[c as usize] != c {
            let up = root[root[c as usize] as usize];
            root[c as usize] = up;
            c = up;
        }
        c
    };
    // Smallest first: keys (size, label) as u64.
    let key = |s: u32, c: u32| core::cmp::Reverse((u64::from(s) << 32) | u64::from(c));
    let mut heap: BinaryHeap<core::cmp::Reverse<u64>> = (0..k as u32)
        .filter(|&c| size[c as usize] < min_size)
        .map(|c| key(size[c as usize], c))
        .collect();
    let mut acc = vec![0.0f64; k];
    let mut seen = vec![false; k];
    let mut touched: Vec<u32> = Vec::new();
    while let Some(core::cmp::Reverse(top)) = heap.pop() {
        let (s, c) = ((top >> 32) as u32, top as u32);
        if root[c as usize] != c || size[c as usize] != s {
            continue; // merged or grown since it was queued
        }
        for &i in &members[c as usize] {
            let (targets, weights) = g.row(i as usize);
            for (&j, &w) in targets.iter().zip(weights) {
                let d = find(&mut root, dense[j as usize]);
                if d != c {
                    if !seen[d as usize] {
                        seen[d as usize] = true;
                        touched.push(d);
                    }
                    acc[d as usize] += f64::from(w);
                }
            }
        }
        let mut target: Option<(u32, f64)> = None;
        for &d in &touched {
            let w = acc[d as usize];
            if target.is_none_or(|(t, best)| w > best || (w >= best && d < t)) {
                target = Some((d, w));
            }
            acc[d as usize] = 0.0;
            seen[d as usize] = false;
        }
        touched.clear();
        let Some((t, _)) = target else {
            continue; // no edge leaves this cluster: a whole component, it stays apart
        };
        root[c as usize] = t;
        size[t as usize] += size[c as usize];
        let moved = std::mem::take(&mut members[c as usize]);
        members[t as usize].extend(moved);
        if size[t as usize] < min_size {
            heap.push(key(size[t as usize], t));
        }
    }
    dense.iter().map(|&c| find(&mut root, c)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random undirected graph with weights 1 to 4.
    fn random_graph(n: usize, m: usize, seed: u32) -> Csr {
        let mut rng = Rng::new(seed);
        let (mut r, mut c, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..m {
            let (i, j) = (rng.below(n as u64) as u32, rng.below(n as u64) as u32);
            r.push(i);
            c.push(j);
            w.push((1 + rng.below(4)) as f32);
        }
        Csr::from_triplets(n, &r, &c, &w).unwrap().symmetrize()
    }

    fn connected_within(net: &Network, labels: &[u32], members: &[usize]) -> bool {
        let inside = |v: usize| members.contains(&v);
        let mut seen = vec![false; net.n()];
        let mut stack = vec![members[0]];
        seen[members[0]] = true;
        let mut count = 1;
        while let Some(v) = stack.pop() {
            for &u in net.row(v).0 {
                let u = u as usize;
                if !seen[u] && inside(u) && labels[u] == labels[v] {
                    seen[u] = true;
                    count += 1;
                    stack.push(u);
                }
            }
        }
        count == members.len()
    }

    #[test]
    fn refinement_is_nested_connected_and_aggregation_keeps_the_quality() {
        for seed in 0..200 {
            let g = random_graph(40, 90, seed);
            let net = Network::new(&g, Objective::Modularity, None);
            let (rho, _) = scales(&net, &LeidenOptions::default()).unwrap();
            let mut rng = Rng::new(seed);
            let mut comm: Vec<u32> = (0..40).collect();
            let before = net.quality(&comm, 40, rho);
            move_nodes(&net, &mut comm, &[false; 40], rho, &mut rng);
            let (comm, k) = dense_small(&comm);
            let after = net.quality(&comm, k, rho);
            assert!(after >= before - 1e-12, "local moving lowered the quality");
            for theta in [0.0, 0.01, 1.0] {
                let (refined, kr) = refine(&net, &comm, k, rho, theta, &mut rng);
                for r in 0..kr as u32 {
                    let members: Vec<usize> = (0..40).filter(|&v| refined[v] == r).collect();
                    assert!(
                        members.iter().all(|&v| comm[v] == comm[members[0]]),
                        "nested"
                    );
                    assert!(connected_within(&net, &refined, &members), "connected");
                }
                // The aggregate network, with the unrefined partition, has the same quality.
                let aggregate = net.aggregate(&refined, kr);
                let mut lifted = vec![0u32; kr];
                for v in 0..40 {
                    lifted[refined[v] as usize] = comm[v];
                }
                let q = aggregate.quality(&lifted, k, rho);
                assert!(
                    (q - after).abs() < 1e-12,
                    "aggregation changed the quality: {q} vs {after}"
                );
            }
        }
    }
}
