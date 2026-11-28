//! Consensus of Leiden runs, stability scores and hierarchies.
#![allow(missing_docs, clippy::float_cmp)]

mod common;

use common::{lfr, planted, ring_of_cliques, same_partition, undirected};
use semantic_atlas_engine::consensus::{ConsensusOptions, consensus, hierarchy};
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::leiden::{LeidenOptions, Objective};
use semantic_atlas_engine::partition::{CommunityError, connected_components};
use semantic_atlas_engine::quality::{adjusted_rand_index as ari, modularity};

fn with(resolution: f64, seed: u32, runs: u32) -> ConsensusOptions {
    ConsensusOptions {
        leiden: LeidenOptions {
            resolution,
            seed,
            ..LeidenOptions::default()
        },
        runs,
    }
}

#[test]
fn agreeing_runs_give_their_partition_with_full_stability() {
    let (g, truth) = ring_of_cliques(&[6, 7, 8, 6, 9]);
    let c = consensus(&g, &with(1.0, 4, 10)).unwrap();
    assert!(same_partition(&c.communities.membership, &truth));
    assert!(c.cluster_stability.iter().all(|&s| s == 1.0));
    assert!(c.node_stability.iter().all(|&s| s == 1.0));
    assert_eq!(c.run_quality.len(), 10);
    assert_eq!(
        c.communities.quality,
        modularity(&g, &c.communities.membership, 1.0).unwrap()
    );
}

#[test]
fn consensus_recovers_lfr_mixing_0_5() {
    let (g, truth) = lfr("lfr-mu0.50.txt.gz");
    let c = consensus(&g, &with(1.0, 9, 10)).unwrap();
    let score = ari(&c.communities.membership, &truth).unwrap();
    eprintln!(
        "LFR mu 0.5 consensus: ARI {score}, {} clusters",
        c.communities.clusters
    );
    assert!(score >= 0.90);
}

/// On the hard nominal LFR graph (measured mixing 0.73) the runs disagree, so the scores vary.
#[test]
fn stability_scores_are_consistent() {
    let (g, truth) = lfr("lfr-nominal-mu0.5.txt.gz");
    let c = consensus(&g, &with(1.0, 9, 10)).unwrap();
    let m = &c.communities.membership;
    eprintln!(
        "LFR nominal mu 0.5 consensus: ARI {} ({} clusters), run quality {:?}, cluster stability {:?}",
        ari(m, &truth).unwrap(),
        c.communities.clusters,
        c.run_quality,
        c.cluster_stability
    );
    assert!(
        c.cluster_stability.iter().any(|&s| s < 0.99),
        "the runs disagree somewhere"
    );
    assert_eq!(c.cluster_stability.len(), c.communities.clusters);
    for k in 0..c.communities.clusters {
        let members: Vec<usize> = (0..g.n()).filter(|&i| m[i] as usize == k).collect();
        let s = c.cluster_stability[k];
        assert!((0.0..=1.0).contains(&s));
        if members.len() > 1 {
            let mean =
                members.iter().map(|&i| c.node_stability[i]).sum::<f64>() / members.len() as f64;
            assert!(
                (mean - s).abs() < 1e-12,
                "cluster {k}: mean node stability {mean} vs {s}"
            );
        }
    }
    assert!(c.node_stability.iter().all(|s| (0.0..=1.0).contains(s)));
    assert_eq!(
        c,
        consensus(&g, &with(1.0, 9, 10)).unwrap(),
        "deterministic"
    );
}

#[test]
fn consensus_is_connected_and_honours_min_size() {
    let (g, _) = planted(8, 25, 0.25, 0.04, 5);
    let mut o = with(1.5, 2, 6);
    o.leiden.min_size = 20;
    let c = consensus(&g, &o).unwrap();
    let sizes = semantic_atlas_engine::partition::cluster_sizes(&c.communities.membership).unwrap();
    assert!(sizes.iter().all(|&s| s >= 20), "{sizes:?}");
    for k in 0..c.communities.clusters as u32 {
        let (rows, cols): (Vec<u32>, Vec<u32>) = (0..g.n())
            .flat_map(|i| g.row(i).0.iter().map(move |&j| (i as u32, j)))
            .filter(|&(i, j)| {
                c.communities.membership[i as usize] == k
                    && c.communities.membership[j as usize] == k
            })
            .unzip();
        let inner = Csr::from_triplets(g.n(), &rows, &cols, &vec![1.0; rows.len()]).unwrap();
        let isolated = (0..g.n())
            .filter(|&i| c.communities.membership[i] != k)
            .count();
        assert_eq!(
            connected_components(&inner).unwrap().1,
            isolated + 1,
            "cluster {k} is connected"
        );
    }
}

#[test]
fn single_run_and_invalid_options() {
    let (g, _) = ring_of_cliques(&[5, 5, 5]);
    let one = consensus(&g, &with(1.0, 0, 1)).unwrap();
    assert!(
        one.cluster_stability
            .iter()
            .chain(&one.node_stability)
            .all(|&s| s == 1.0)
    );
    assert!(matches!(
        consensus(&g, &with(1.0, 0, 0)),
        Err(CommunityError::InvalidParameter(_))
    ));
    assert!(matches!(
        consensus(&g, &with(-1.0, 0, 3)),
        Err(CommunityError::InvalidParameter(_))
    ));
    let cpm = ConsensusOptions {
        leiden: LeidenOptions {
            objective: Objective::Cpm,
            resolution: 0.3,
            ..LeidenOptions::default()
        },
        runs: 4,
    };
    assert_eq!(consensus(&g, &cpm).unwrap().communities.clusters, 3);
    let edgeless = Csr::from_triplets(4, &[], &[], &[]).unwrap();
    assert_eq!(
        consensus(&edgeless, &with(1.0, 0, 3))
            .unwrap()
            .communities
            .clusters,
        4
    );
}

/// Two levels of planted structure: 4 groups of 4 subgroups of 25 nodes.
fn nested() -> (Csr, Vec<u32>, Vec<u32>) {
    let mut rng = semantic_atlas_engine::rng::Rng::new(77);
    let n = 400u32;
    let mut edges = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let p = if i / 25 == j / 25 {
                0.5
            } else if i / 100 == j / 100 {
                0.08
            } else {
                0.003
            };
            if rng.next_f64() < p {
                edges.push((i, j));
            }
        }
    }
    let g = undirected(n as usize, &edges, &vec![1.0; edges.len()]);
    (
        g,
        (0..n).map(|i| i / 100).collect(),
        (0..n).map(|i| i / 25).collect(),
    )
}

#[test]
fn hierarchy_links_fine_clusters_to_coarse_parents() {
    let (g, coarse, fine) = nested();
    let levels = hierarchy(&g, &[0.15, 4.0], &with(1.0, 3, 5)).unwrap();
    assert_eq!(levels.len(), 2);
    let (a, b) = (&levels[0], &levels[1]);
    assert!(a.parent.is_empty() && a.parent_overlap.is_empty());
    let (ma, mb) = (
        &a.consensus.communities.membership,
        &b.consensus.communities.membership,
    );
    eprintln!(
        "hierarchy: {} then {} clusters, ARI {} and {}, overlaps {:?}",
        a.consensus.communities.clusters,
        b.consensus.communities.clusters,
        ari(ma, &coarse).unwrap(),
        ari(mb, &fine).unwrap(),
        b.parent_overlap
    );
    assert!(ari(ma, &coarse).unwrap() >= 0.95);
    assert!(ari(mb, &fine).unwrap() >= 0.95);
    assert_eq!(b.parent.len(), b.consensus.communities.clusters);
    for (k, (&p, &share)) in b.parent.iter().zip(&b.parent_overlap).enumerate() {
        let members: Vec<usize> = (0..g.n()).filter(|&i| mb[i] as usize == k).collect();
        let inside = members.iter().filter(|&&i| ma[i] == p).count();
        assert_eq!(share, inside as f64 / members.len() as f64);
        // No other coarse cluster holds more of these nodes.
        for q in 0..a.consensus.communities.clusters as u32 {
            assert!(members.iter().filter(|&&i| ma[i] == q).count() <= inside);
        }
    }
    assert!(b.parent_overlap.iter().all(|&s| s >= 0.9));
    assert!(matches!(
        hierarchy(&g, &[1.0, 0.5], &with(1.0, 0, 2)),
        Err(CommunityError::InvalidParameter(_))
    ));
    assert!(matches!(
        hierarchy(&g, &[], &with(1.0, 0, 2)),
        Err(CommunityError::InvalidParameter(_))
    ));
}
