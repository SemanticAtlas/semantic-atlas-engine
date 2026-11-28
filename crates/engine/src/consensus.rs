//! Consensus of several Leiden runs, with stability scores, and hierarchies of partitions at
//! several resolutions.
//!
//! **Consensus.** Leiden runs `runs` times with seeds drawn from the base seed. The co-assignment
//! c_ij (share of the runs that put i and j together) is computed on the edges of the graph only,
//! so the cost stays O(runs · m), never O(n²). Leiden then runs once more on the graph whose edge
//! weights are A_ij · c_ij, **keeping the null model of the original graph** (its node strengths
//! and its normalisation 2m for modularity, unit node weights for CPM) and the same resolution:
//! edges the runs disagree on attract less, edges they always cut vanish, and when all runs agree
//! their partition is a fixed point. Stability scores compare the consensus with the runs, over
//! **all member pairs** (not only edges):
//!
//! - of a cluster K: the mean, over the runs, of the share of the pairs of K that the run keeps
//!   together, Σ_r Σ_c C(|K ∩ c|, 2) / (runs · C(|K|, 2)); 1 for a single node;
//! - of a node i of K: the mean, over the runs, of the share of the other members of K in the
//!   run cluster of i, (|K ∩ c_r(i)| − 1) / (|K| − 1); for a cluster of one node, the share of the
//!   runs that also leave i alone. The mean node stability of a cluster of two nodes or more is
//!   its cluster stability.
//!
//! **Hierarchy.** One consensus per resolution, coarse (smallest γ) to fine; the parent of a
//! cluster is the cluster of the previous, coarser level that holds most of its nodes (ties to the
//! smallest label), and `parent_overlap` is the share of its nodes in that parent (1 when the
//! levels nest).

// Mathematical notation, in the code and the documentation: A_ij, k_i, δ(c_i, c_j), Σ_c.
#![allow(
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use crate::graph::Csr;
use crate::leiden::{
    Communities, LeidenOptions, Network, Objective, check_options, finish, leiden, optimise, scales,
};
use crate::partition::{CommunityError, check_undirected, pair_counts};
use crate::rng::Rng;

/// Parameters of [`consensus`] and [`hierarchy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsensusOptions {
    /// Options of every Leiden run; `seed` seeds the seeds of the runs, and `min_size` applies to
    /// the consensus partition only.
    pub leiden: LeidenOptions,
    /// Number of Leiden runs (at least 1; 1 gives the single run, with stabilities of 1).
    pub runs: u32,
}

impl Default for ConsensusOptions {
    fn default() -> Self {
        Self {
            leiden: LeidenOptions::default(),
            runs: 10,
        }
    }
}

/// A consensus partition and its stability.
#[derive(Debug, Clone, PartialEq)]
pub struct Consensus {
    /// The consensus partition; its quality is measured on the original graph.
    pub communities: Communities,
    /// Stability of each cluster, by label.
    pub cluster_stability: Vec<f64>,
    /// Stability of each node.
    pub node_stability: Vec<f64>,
    /// Quality of each run on the original graph.
    pub run_quality: Vec<f64>,
}

/// Consensus of `opts.runs` Leiden runs; see the module documentation.
///
/// # Errors
/// Invalid graph or parameters.
pub fn consensus(g: &Csr, opts: &ConsensusOptions) -> Result<Consensus, CommunityError> {
    check_undirected(g)?;
    check_options(&opts.leiden)?;
    if opts.runs == 0 {
        return Err(CommunityError::InvalidParameter(
            "consensus needs at least one run",
        ));
    }
    let n = g.n();
    let mut seeds = Rng::new(opts.leiden.seed);
    let raw = LeidenOptions {
        min_size: 0,
        ..opts.leiden
    };
    if opts.runs == 1 {
        let run = leiden(
            g,
            &LeidenOptions {
                seed: seeds.next_u32(),
                ..opts.leiden
            },
            None,
            None,
        )?;
        return Ok(Consensus {
            cluster_stability: vec![1.0; run.clusters],
            node_stability: vec![1.0; n],
            run_quality: vec![run.quality],
            communities: run,
        });
    }
    let mut runs = Vec::with_capacity(opts.runs as usize);
    for _ in 0..opts.runs {
        let o = LeidenOptions {
            seed: seeds.next_u32(),
            ..raw
        };
        runs.push(leiden(g, &o, None, None)?);
    }
    let run_quality = runs.iter().map(|r| r.quality).collect();

    let reweighted = co_assignment(g, &runs)?;
    // The null model of the original graph: its node weights, hence its normalisation 2m.
    let node_w = match opts.leiden.objective {
        Objective::Modularity => (0..n)
            .map(|i| g.row(i).1.iter().map(|&w| f64::from(w)).sum())
            .collect(),
        Objective::Cpm => vec![1.0; n],
    };
    let net = Network::new(&reweighted, opts.leiden.objective, Some(node_w));
    let final_opts = LeidenOptions {
        seed: seeds.next_u32(),
        ..opts.leiden
    };
    let communities = match scales(&net, &opts.leiden) {
        Some((rho, factor)) => {
            let out = optimise(
                &reweighted,
                &net,
                rho,
                (0..n as u32).collect(),
                &vec![false; n],
                &final_opts,
            );
            let history = out.history.iter().map(|h| h * factor).collect();
            finish(
                g,
                out.membership,
                out.iterations,
                out.stable,
                history,
                out.splits,
                &final_opts,
            )
        }
        None => finish(
            g,
            (0..n as u32).collect(),
            0,
            true,
            vec![0.0],
            0,
            &final_opts,
        ),
    };
    let (cluster_stability, node_stability) =
        stability(&communities.membership, communities.clusters, &runs);
    Ok(Consensus {
        communities,
        cluster_stability,
        node_stability,
        run_quality,
    })
}

/// The graph reweighted by co-assignment: A_ij · c_ij on the edges of `g`, where c_ij is the
/// share of the runs that put i and j together; pairs never together are dropped. O(runs · m).
fn co_assignment(g: &Csr, runs: &[Communities]) -> Result<Csr, CommunityError> {
    let r = runs.len() as f64;
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..g.n() {
        let (targets, weights) = g.row(i);
        for (&j, &w) in targets.iter().zip(weights) {
            let together = runs
                .iter()
                .filter(|run| run.membership[i] == run.membership[j as usize])
                .count();
            if together > 0 {
                rows.push(i as u32);
                cols.push(j);
                vals.push((f64::from(w) * together as f64 / r) as f32);
            }
        }
    }
    Csr::from_triplets(g.n(), &rows, &cols, &vals)
        .map_err(|_| CommunityError::InvalidParameter("co-assignment graph"))
}

/// Cluster and node stability of a canonical partition against the runs, in O(runs · n log n).
fn stability(membership: &[u32], k: usize, runs: &[Communities]) -> (Vec<f64>, Vec<f64>) {
    let n = membership.len();
    let mut size = vec![0u64; k];
    for &c in membership {
        size[c as usize] += 1;
    }
    let mut pairs_kept = vec![0.0f64; k];
    let mut node = vec![0.0f64; n];
    for run in runs {
        let mut run_size = vec![0u32; run.clusters];
        for &c in &run.membership {
            run_size[c as usize] += 1;
        }
        // Cells (K, c, |K ∩ c|) of the consensus cluster K and the run cluster c.
        let cells = pair_counts(membership, &run.membership);
        for &(c, _, overlap) in &cells {
            pairs_kept[c as usize] += (overlap * (overlap - 1) / 2) as f64;
        }
        for (i, s) in node.iter_mut().enumerate() {
            let (c, rc) = (membership[i], run.membership[i]);
            let size_c = size[c as usize];
            *s += if size_c > 1 {
                let at = cells.partition_point(|cell| (cell.0, cell.1) < (c, rc));
                (cells[at].2 - 1) as f64 / (size_c - 1) as f64
            } else {
                f64::from(u8::from(run_size[rc as usize] == 1))
            };
        }
    }
    let r = runs.len() as f64;
    let cluster = (0..k)
        .map(|c| {
            if size[c] > 1 {
                pairs_kept[c] / (r * (size[c] * (size[c] - 1) / 2) as f64)
            } else {
                1.0
            }
        })
        .collect();
    (cluster, node.into_iter().map(|s| s / r).collect())
}

/// One level of a [`hierarchy`].
#[derive(Debug, Clone, PartialEq)]
pub struct HierarchyLevel {
    /// Resolution of this level.
    pub resolution: f64,
    /// Consensus partition at this resolution.
    pub consensus: Consensus,
    /// For each cluster, its parent in the previous (coarser) level; empty for the first level.
    pub parent: Vec<u32>,
    /// For each cluster, the share of its nodes that lie in its parent; empty for the first level.
    pub parent_overlap: Vec<f64>,
}

/// Consensus partitions at increasing resolutions (coarse to fine), each cluster linked to the
/// coarser cluster that holds most of its nodes. Level `l` uses the `l`-th seed drawn from
/// `opts.leiden.seed`.
///
/// # Errors
/// Invalid graph or parameters, or resolutions not strictly increasing.
pub fn hierarchy(
    g: &Csr,
    resolutions: &[f64],
    opts: &ConsensusOptions,
) -> Result<Vec<HierarchyLevel>, CommunityError> {
    if resolutions.is_empty() {
        return Err(CommunityError::InvalidParameter(
            "a hierarchy needs at least one resolution",
        ));
    }
    if resolutions.windows(2).any(|w| w[0] >= w[1]) {
        return Err(CommunityError::InvalidParameter(
            "resolutions must increase strictly (coarse to fine)",
        ));
    }
    let mut seeds = Rng::new(opts.leiden.seed);
    let mut levels: Vec<HierarchyLevel> = Vec::with_capacity(resolutions.len());
    for &resolution in resolutions {
        let level_opts = ConsensusOptions {
            leiden: LeidenOptions {
                resolution,
                seed: seeds.next_u32(),
                ..opts.leiden
            },
            ..*opts
        };
        let c = consensus(g, &level_opts)?;
        let (parent, parent_overlap) = match levels.last() {
            Some(coarse) => parents(&c.communities, &coarse.consensus.communities),
            None => (Vec::new(), Vec::new()),
        };
        levels.push(HierarchyLevel {
            resolution,
            consensus: c,
            parent,
            parent_overlap,
        });
    }
    Ok(levels)
}

/// Parent of each fine cluster by maximal overlap (ties to the smallest coarse label), and the
/// overlap as a share of the fine cluster.
fn parents(fine: &Communities, coarse: &Communities) -> (Vec<u32>, Vec<f64>) {
    let mut parent = vec![0u32; fine.clusters];
    let mut best = vec![0u64; fine.clusters];
    let mut size = vec![0u64; fine.clusters];
    // Cells are sorted by (fine, coarse): the first maximum is the smallest coarse label.
    for (f, c, overlap) in pair_counts(&fine.membership, &coarse.membership) {
        size[f as usize] += overlap;
        if overlap > best[f as usize] {
            best[f as usize] = overlap;
            parent[f as usize] = c;
        }
    }
    let share = best
        .iter()
        .zip(&size)
        .map(|(&b, &s)| b as f64 / s as f64)
        .collect();
    (parent, share)
}
