//! Degrees and strengths, `PageRank` and betweenness centrality, on a CSR graph.
//!
//! Row `i` of the matrix holds the links `i -> j`. Undirected graphs are passed as symmetric
//! matrices (both directions stored). Results are computed in `f64`, in a fixed order, and
//! follow networkx 2.8.8 (checked against its values in the tests).
// Shortest paths compare float distances exactly, as networkx does.
#![allow(clippy::float_cmp)]
// Mathematical notation (i, j, k, n, s, w...), as in the papers cited.
#![allow(clippy::many_single_char_names)]

use crate::graph::Csr;
use crate::measure::{MeasureError, check_len, check_symmetric};
use crate::rng::Rng;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// In and out degrees and strengths (sums of weights) of every node.
#[derive(Debug, Clone, PartialEq)]
pub struct Degrees {
    /// Number of links `j -> i`.
    pub in_degree: Vec<u32>,
    /// Number of links `i -> j`.
    pub out_degree: Vec<u32>,
    /// Sum of the weights of the links `j -> i`.
    pub in_strength: Vec<f64>,
    /// Sum of the weights of the links `i -> j`.
    pub out_strength: Vec<f64>,
}

/// Degrees and strengths; a self-loop counts once in each direction. O(n + m).
#[must_use]
pub fn degrees(g: &Csr) -> Degrees {
    let n = g.n();
    let mut d = Degrees {
        in_degree: vec![0; n],
        out_degree: vec![0; n],
        in_strength: vec![0.0; n],
        out_strength: vec![0.0; n],
    };
    for i in 0..n {
        let (t, w) = g.row(i);
        d.out_degree[i] = t.len() as u32;
        for (&j, &x) in t.iter().zip(w) {
            d.in_degree[j as usize] += 1;
            d.in_strength[j as usize] += f64::from(x);
            d.out_strength[i] += f64::from(x);
        }
    }
    d
}

/// Parameters of [`pagerank`].
#[derive(Debug, Clone, PartialEq)]
pub struct PagerankOptions {
    /// Probability of following a link, in `[0, 1]` (default 0.85).
    pub damping: f64,
    /// Convergence: stop when the L1 change of an iteration is below `n * tolerance`
    /// (default 1e-6, as networkx).
    pub tolerance: f64,
    /// Iterations before giving up (default 100).
    pub max_iterations: usize,
    /// Follow links in proportion to their weight (default); otherwise each link counts 1.
    pub weighted: bool,
    /// Teleportation distribution (`n` non-negative values, normalised here); uniform if `None`.
    pub personalization: Option<Vec<f64>>,
}

impl Default for PagerankOptions {
    fn default() -> Self {
        Self {
            damping: 0.85,
            tolerance: 1e-6,
            max_iterations: 100,
            weighted: true,
            personalization: None,
        }
    }
}

/// `PageRank` scores.
#[derive(Debug, Clone, PartialEq)]
pub struct Pagerank {
    /// Score of every node; they sum to 1.
    pub scores: Vec<f64>,
    /// Iterations run.
    pub iterations: usize,
}

/// `PageRank` by power iteration, as networkx's `pagerank`: start from the uniform vector, follow
/// a link with probability `damping` (in proportion to its weight), teleport otherwise. The
/// mass of dangling nodes (no out-link, or only zero weights) is spread uniformly over all
/// nodes, also when a personalisation is given (networkx would follow the personalisation
/// unless `dangling` is set). O(m) per iteration.
///
/// # Errors
/// Invalid parameters, a negative weight, a personalisation of the wrong length, negative or
/// summing to 0, or no convergence within `max_iterations`.
pub fn pagerank(g: &Csr, opts: &PagerankOptions) -> Result<Pagerank, MeasureError> {
    let n = g.n();
    if !(0.0..=1.0).contains(&opts.damping) {
        return Err(MeasureError::InvalidParameter("damping must be in [0, 1]"));
    }
    if !(opts.tolerance.is_finite() && opts.tolerance > 0.0) {
        return Err(MeasureError::InvalidParameter("tolerance must be positive"));
    }
    if opts.max_iterations == 0 {
        return Err(MeasureError::InvalidParameter(
            "max_iterations must be positive",
        ));
    }
    if opts.weighted && g.weights().iter().any(|&w| w < 0.0) {
        return Err(MeasureError::InvalidWeight(
            "PageRank needs non-negative weights",
        ));
    }
    if n == 0 {
        return Ok(Pagerank {
            scores: Vec::new(),
            iterations: 0,
        });
    }
    let nf = n as f64;
    let teleport = match &opts.personalization {
        None => vec![1.0 / nf; n],
        Some(p) => {
            check_len("personalization", n, p.len())?;
            if p.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(MeasureError::InvalidParameter(
                    "personalization values must be finite and non-negative",
                ));
            }
            let sum: f64 = p.iter().sum();
            if sum <= 0.0 {
                return Err(MeasureError::InvalidParameter(
                    "personalization must not sum to 0",
                ));
            }
            p.iter().map(|x| x / sum).collect()
        }
    };
    let weight = |w: f32| if opts.weighted { f64::from(w) } else { 1.0 };
    // 1 / out-strength, 0 for dangling nodes.
    let inv: Vec<f64> = (0..n)
        .map(|i| {
            let s: f64 = g.row(i).1.iter().map(|&w| weight(w)).sum();
            if s > 0.0 { 1.0 / s } else { 0.0 }
        })
        .collect();
    let alpha = opts.damping;
    let mut x = vec![1.0 / nf; n];
    let mut next = vec![0.0; n];
    for iteration in 1..=opts.max_iterations {
        next.fill(0.0);
        let mut dangling = 0.0;
        for i in 0..n {
            if inv[i] == 0.0 {
                dangling += x[i];
                continue;
            }
            let (t, w) = g.row(i);
            for (&j, &wij) in t.iter().zip(w) {
                next[j as usize] += x[i] * (weight(wij) * inv[i]);
            }
        }
        let spread = dangling / nf;
        let mut err = 0.0;
        for j in 0..n {
            next[j] = alpha * (next[j] + spread) + (1.0 - alpha) * teleport[j];
            err += (next[j] - x[j]).abs();
        }
        std::mem::swap(&mut x, &mut next);
        if err < nf * opts.tolerance {
            return Ok(Pagerank {
                scores: x,
                iterations: iteration,
            });
        }
    }
    Err(MeasureError::NotConverged {
        iterations: opts.max_iterations,
    })
}

/// Parameters of [`betweenness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BetweennessOptions {
    /// Weights are lengths (strictly positive), shortest paths by Dijkstra; otherwise each
    /// link has length 1 (breadth-first search). Default false.
    pub weighted: bool,
    /// Divide by `(n - 1)(n - 2)`, as networkx (`normalized=True`, the default).
    pub normalized: bool,
    /// Directed graph. When false (default) the matrix must be symmetric, and unnormalised
    /// values are halved, as networkx does for undirected graphs.
    pub directed: bool,
    /// Number of sampled source nodes (networkx's `k`); `None` uses every node (exact).
    pub sources: Option<usize>,
    /// Seed of the source sample.
    pub seed: u32,
}

impl Default for BetweennessOptions {
    fn default() -> Self {
        Self {
            weighted: false,
            normalized: true,
            directed: false,
            sources: None,
            seed: 0,
        }
    }
}

/// Betweenness centrality (Brandes, 2001): for every node, the sum over pairs `(s, t)` of the
/// share of shortest `s - t` paths through it, endpoints excluded, with the rescaling of
/// networkx. With `sources = Some(k)`, `k < n`, only `k` distinct sources drawn with the seeded
/// generator are used and the sum is scaled by `n / k` (an unbiased estimate, as networkx's
/// `k=` option, Brandes and Pich 2007). O(k m) unweighted, O(k (m + n) log n) weighted.
///
/// # Errors
/// A non-symmetric matrix when `!directed`, a non-positive weight when `weighted`, or
/// `sources = Some(0)`.
pub fn betweenness(g: &Csr, opts: &BetweennessOptions) -> Result<Vec<f64>, MeasureError> {
    let n = g.n();
    if !opts.directed {
        check_symmetric(g)?;
    }
    if opts.weighted && g.weights().iter().any(|&w| w <= 0.0) {
        return Err(MeasureError::InvalidWeight(
            "weighted betweenness needs strictly positive lengths",
        ));
    }
    let sources: Vec<u32> = match opts.sources {
        Some(0) => {
            return Err(MeasureError::InvalidParameter(
                "the number of sources must be positive",
            ));
        }
        Some(k) if k < n => {
            // Partial Fisher-Yates: the first k values of a seeded permutation.
            let mut perm: Vec<u32> = (0..n as u32).collect();
            let mut rng = Rng::new(opts.seed);
            for i in 0..k {
                let j = i + rng.below((n - i) as u64) as usize;
                perm.swap(i, j);
            }
            perm.truncate(k);
            perm
        }
        _ => (0..n as u32).collect(),
    };
    let mut bc = vec![0.0; n];
    let mut work = Work::new(n);
    for &s in &sources {
        if opts.weighted {
            work.dijkstra(g, s as usize);
        } else {
            work.bfs(g, s as usize);
        }
        work.accumulate(g, s as usize, opts.weighted, &mut bc);
    }
    let mut scale = if opts.normalized {
        if n <= 2 {
            1.0
        } else {
            1.0 / ((n - 1) as f64 * (n - 2) as f64)
        }
    } else if opts.directed {
        1.0
    } else {
        0.5
    };
    if sources.len() < n {
        scale *= n as f64 / sources.len() as f64;
    }
    for b in &mut bc {
        *b *= scale;
    }
    Ok(bc)
}

/// A distance in the Dijkstra queue, ordered by `total_cmp`.
#[derive(Clone, Copy, PartialEq)]
struct Dist(f64);

impl Eq for Dist {}

impl PartialOrd for Dist {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Dist {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Per-source buffers of Brandes' algorithm, reset only where a search went.
struct Work {
    dist: Vec<f64>,
    sigma: Vec<f64>,
    delta: Vec<f64>,
    /// Nodes in order of non-decreasing distance from the source.
    order: Vec<u32>,
    settled: Vec<bool>,
    heap: BinaryHeap<Reverse<(Dist, u32)>>,
}

impl Work {
    fn new(n: usize) -> Self {
        Self {
            dist: vec![f64::INFINITY; n],
            sigma: vec![0.0; n],
            delta: vec![0.0; n],
            order: Vec::with_capacity(n),
            settled: vec![false; n],
            heap: BinaryHeap::new(),
        }
    }

    fn reset(&mut self) {
        for &v in &self.order {
            let v = v as usize;
            self.dist[v] = f64::INFINITY;
            self.sigma[v] = 0.0;
            self.delta[v] = 0.0;
            self.settled[v] = false;
        }
        self.order.clear();
    }

    /// Breadth-first search: distances (in links) and numbers of shortest paths.
    fn bfs(&mut self, g: &Csr, s: usize) {
        self.reset();
        self.dist[s] = 0.0;
        self.sigma[s] = 1.0;
        self.order.push(s as u32);
        let mut head = 0;
        while head < self.order.len() {
            let v = self.order[head] as usize;
            head += 1;
            let dv = self.dist[v];
            for &w in g.row(v).0 {
                let w = w as usize;
                if self.dist[w] == f64::INFINITY {
                    self.dist[w] = dv + 1.0;
                    self.order.push(w as u32);
                }
                if self.dist[w] == dv + 1.0 {
                    self.sigma[w] += self.sigma[v];
                }
            }
        }
    }

    /// Dijkstra: distances, settle order, then numbers of shortest paths in that order.
    fn dijkstra(&mut self, g: &Csr, s: usize) {
        self.reset();
        self.dist[s] = 0.0;
        self.heap.push(Reverse((Dist(0.0), s as u32)));
        while let Some(Reverse((Dist(d), v))) = self.heap.pop() {
            let v = v as usize;
            if self.settled[v] || d > self.dist[v] {
                continue;
            }
            self.settled[v] = true;
            self.order.push(v as u32);
            let (t, w) = g.row(v);
            for (&x, &len) in t.iter().zip(w) {
                let x = x as usize;
                let nd = d + f64::from(len);
                if !self.settled[x] && nd < self.dist[x] {
                    self.dist[x] = nd;
                    self.heap.push(Reverse((Dist(nd), x as u32)));
                }
            }
        }
        // Unsettled nodes reached by a relaxation keep a finite distance: they are all settled
        // here (the queue is drained), so `order` holds every reached node.
        self.sigma[s] = 1.0;
        for p in 0..self.order.len() {
            let v = self.order[p] as usize;
            let (t, w) = g.row(v);
            for (&x, &len) in t.iter().zip(w) {
                let x = x as usize;
                if self.dist[v] + f64::from(len) == self.dist[x] {
                    self.sigma[x] += self.sigma[v];
                }
            }
        }
    }

    /// Back-propagates the dependencies of source `s` into `bc`.
    fn accumulate(&mut self, g: &Csr, s: usize, weighted: bool, bc: &mut [f64]) {
        for p in (0..self.order.len()).rev() {
            let v = self.order[p] as usize;
            let (t, w) = g.row(v);
            let mut dv = 0.0;
            for (&x, &len) in t.iter().zip(w) {
                let x = x as usize;
                let step = if weighted { f64::from(len) } else { 1.0 };
                if self.dist[v] + step == self.dist[x] {
                    dv += (1.0 + self.delta[x]) / self.sigma[x];
                }
            }
            self.delta[v] = self.sigma[v] * dv;
            if v != s {
                bc[v] += self.delta[v];
            }
        }
    }
}
