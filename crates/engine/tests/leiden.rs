//! Leiden: benchmarks with a ground truth, reference values and properties.
#![allow(missing_docs, clippy::float_cmp, clippy::many_single_char_names)]

mod common;

use common::{karate, lfr, planted, reference, ring_of_cliques, same_partition, u32s, undirected};
use proptest::prelude::*;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::leiden::{LeidenOptions, Objective, leiden, merge_small_clusters};
use semantic_atlas_engine::partition::{CommunityError, connected_components};
use semantic_atlas_engine::quality::{adjusted_rand_index as ari, cpm, modularity};

fn opts(seed: u32) -> LeidenOptions {
    LeidenOptions {
        seed,
        ..LeidenOptions::default()
    }
}

/// Every community induces a connected subgraph.
fn communities_connected(g: &Csr, membership: &[u32]) -> bool {
    let k = membership.iter().max().map_or(0, |&m| m as usize + 1);
    let n = g.n();
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    for i in 0..n {
        for &j in g.row(i).0 {
            if membership[i] == membership[j as usize] {
                rows.push(i as u32);
                cols.push(j);
            }
        }
    }
    let inner = Csr::from_triplets(n, &rows, &cols, &vec![1.0; rows.len()]).unwrap();
    connected_components(&inner).unwrap().1 == k
}

#[test]
fn karate_reaches_the_known_optimum() {
    let (g, _) = karate(false);
    let mut best = f64::NEG_INFINITY;
    for seed in 0..20 {
        let c = leiden(&g, &opts(seed), None, None).unwrap();
        assert!(c.quality >= 0.415, "seed {seed}: Q = {}", c.quality);
        assert_eq!(c.quality, modularity(&g, &c.membership, 1.0).unwrap());
        assert!(communities_connected(&g, &c.membership));
        assert_eq!(c.splits, 0);
        best = best.max(c.quality);
    }
    let optimum = u32s(&reference()["karate"]["partitions"]["optimum4"]);
    assert!(
        (best - modularity(&g, &optimum, 1.0).unwrap()).abs() < 1e-12,
        "best {best}"
    );
}

#[test]
fn karate_two_communities_match_the_factions() {
    let (g, factions) = karate(false);
    for seed in 0..20 {
        let c = leiden(
            &g,
            &LeidenOptions {
                resolution: 0.5,
                seed,
                ..LeidenOptions::default()
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(c.clusters, 2, "seed {seed}");
        let score = ari(&c.membership, &factions).unwrap();
        assert!(score >= 0.77, "seed {seed}: ARI {score}");
    }
}

#[test]
fn planted_partition_is_recovered() {
    let (g, truth) = planted(10, 100, 0.2, 0.01, 7);
    let c = leiden(&g, &opts(1), None, None).unwrap();
    let score = ari(&c.membership, &truth).unwrap();
    eprintln!(
        "planted: ARI {score}, {} clusters, Q {}",
        c.clusters, c.quality
    );
    assert!(score >= 0.95, "ARI {score}");
}

fn lfr_ari(file: &str, objective: Objective, resolution: f64) -> Vec<f64> {
    let (g, truth) = lfr(file);
    (0..5)
        .map(|seed| {
            let o = LeidenOptions {
                objective,
                resolution,
                seed,
                ..LeidenOptions::default()
            };
            let c = leiden(&g, &o, None, None).unwrap();
            assert!(communities_connected(&g, &c.membership));
            ari(&c.membership, &truth).unwrap()
        })
        .collect()
}

#[test]
fn lfr_mixing_0_3() {
    let scores = lfr_ari("lfr-mu0.30.txt.gz", Objective::Modularity, 1.0);
    eprintln!("LFR mu 0.3: ARI {scores:?}");
    assert!(scores.iter().all(|&s| s >= 0.90), "{scores:?}");
}

/// networkx 2.8.8 overshoots the requested mixing (upstream-bugs.md): asked for μ = 0.3 it gives a
/// measured mixing of 0.47, which Leiden still recovers.
#[test]
fn lfr_nominal_mixing_0_3() {
    let scores = lfr_ari("lfr-nominal-mu0.3.txt.gz", Objective::Modularity, 1.0);
    eprintln!("LFR nominal mu 0.3 (measured 0.47): ARI {scores:?}");
    assert!(scores.iter().all(|&s| s >= 0.90), "{scores:?}");
}

/// Asked for μ = 0.5, networkx gives a measured mixing of 0.73, beyond the regime where modularity
/// recovers LFR communities: the 0.70 target is **not** met (ARI 0.40 to 0.49 with seeds 0 to 4).
/// This test only guards the measured level against regressions.
#[test]
fn lfr_nominal_mixing_0_5_measured_floor() {
    let scores = lfr_ari("lfr-nominal-mu0.5.txt.gz", Objective::Modularity, 1.0);
    eprintln!("LFR nominal mu 0.5 (measured 0.73): ARI {scores:?}");
    assert!(scores.iter().all(|&s| s >= 0.35), "{scores:?}");
}

#[test]
fn lfr_mixing_0_5() {
    let scores = lfr_ari("lfr-mu0.50.txt.gz", Objective::Modularity, 1.0);
    eprintln!("LFR mu 0.5: ARI {scores:?}");
    assert!(scores.iter().all(|&s| s >= 0.70), "{scores:?}");
}

#[test]
fn cpm_finds_the_cliques_and_reports_its_quality() {
    let (g, truth) = ring_of_cliques(&[5, 6, 7, 5, 8]);
    let o = LeidenOptions {
        objective: Objective::Cpm,
        resolution: 0.5,
        ..LeidenOptions::default()
    };
    let c = leiden(&g, &o, None, None).unwrap();
    assert!(same_partition(&c.membership, &truth));
    assert_eq!(c.quality, cpm(&g, &c.membership, 0.5).unwrap());
    // Each clique of s nodes: 2 · C(s, 2) − 0.5 s² = s² / 2 − s.
    let expected: f64 = [5.0f64, 6.0, 7.0, 5.0, 8.0]
        .iter()
        .map(|s| s * s / 2.0 - s)
        .sum();
    assert!((c.quality - expected).abs() < 1e-12);
}

#[test]
fn deterministic_for_a_seed_and_seed_dependent_only_through_ties() {
    let (g, _) = lfr("lfr-mu0.50.txt.gz");
    let a = leiden(&g, &opts(11), None, None).unwrap();
    let b = leiden(&g, &opts(11), None, None).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.quality.to_bits(), b.quality.to_bits());
}

#[test]
fn warm_start_from_the_optimum_keeps_it() {
    let (g, _) = karate(false);
    let optimum = u32s(&reference()["karate"]["partitions"]["optimum4"]);
    for seed in 0..10 {
        let c = leiden(&g, &opts(seed), Some(&optimum), None).unwrap();
        assert!(same_partition(&c.membership, &optimum), "seed {seed}");
        assert_eq!(c.iterations, 1, "the first iteration changes nothing");
        assert!(c.stable);
    }
}

#[test]
fn warm_start_puts_new_nodes_alone_then_places_them() {
    let (g, truth) = planted(4, 30, 0.4, 0.01, 3);
    // The previous run knew the first 100 nodes; one is unlabelled.
    let mut previous: Vec<u32> = truth[..100].iter().map(|&c| c * 10 + 3).collect();
    previous[5] = u32::MAX;
    let c = leiden(&g, &opts(0), Some(&previous), None).unwrap();
    assert!(same_partition(&c.membership, &truth));
    let too_long = vec![0u32; 121];
    assert!(matches!(
        leiden(&g, &opts(0), Some(&too_long), None),
        Err(CommunityError::LengthMismatch { .. })
    ));
}

#[test]
fn fixed_nodes_keep_their_community() {
    let (g, truth) = ring_of_cliques(&[6, 6, 6]);
    // Node 12 (clique 2) is fixed with node 6 (clique 1), although they share no edge; node 0 is
    // fixed alone, apart from the rest of clique 0.
    let mut start = truth.clone();
    start[12] = truth[6];
    start[0] = 99;
    let mut fixed = vec![false; g.n()];
    for i in [0, 6, 12] {
        fixed[i] = true;
    }
    for seed in 0..10 {
        let c = leiden(&g, &opts(seed), Some(&start), Some(&fixed)).unwrap();
        let m = &c.membership;
        assert_eq!(m[12], m[6], "fixed together stay together");
        assert_ne!(m[0], m[6], "fixed apart stay apart");
        assert_ne!(m[12], m[13], "node 12 cannot follow its clique");
        assert_eq!(c.splits, 0);
    }
    let free = leiden(&g, &opts(0), Some(&start), None).unwrap();
    assert!(
        same_partition(&free.membership, &truth),
        "without fixed nodes the cliques come back"
    );
    assert!(matches!(
        leiden(&g, &opts(0), None, Some(&[true])),
        Err(CommunityError::LengthMismatch { .. })
    ));
}

#[test]
fn small_clusters_merge_into_their_strongest_neighbour_unless_isolated() {
    // Triangle 0-1-2 tied to node 3 (weight 3) and to node 4 (weight 1); 4 also tied to 5 by
    // weight 2. Nodes 6 and 7 form a separate component.
    let g = undirected(
        8,
        &[(0, 1), (1, 2), (0, 2), (2, 3), (1, 4), (4, 5), (6, 7)],
        &[1.0, 1.0, 1.0, 3.0, 1.0, 2.0, 1.0],
    );
    let m = merge_small_clusters(&g, &[0, 0, 0, 1, 2, 3, 4, 4], 2).unwrap();
    // {3} joins the triangle (only neighbour); {4} and {5} are the smallest: 4 (label 2) goes to
    // its strongest neighbour 5 (weight 2 > 1), giving {4, 5} of size 2; {6, 7} stays apart.
    assert_eq!(m, vec![0, 0, 0, 0, 1, 1, 2, 2]);
    let lonely = merge_small_clusters(&g, &[0, 0, 0, 0, 0, 0, 1, 1], 3).unwrap();
    assert_eq!(
        lonely,
        vec![0, 0, 0, 0, 0, 0, 1, 1],
        "a whole component stays, even if small"
    );
    let o = LeidenOptions {
        min_size: 10,
        ..LeidenOptions::default()
    };
    let (k, _) = karate(false);
    let c = leiden(&k, &o, None, None).unwrap();
    assert!(
        semantic_atlas_engine::partition::cluster_sizes(&c.membership)
            .unwrap()
            .iter()
            .all(|&s| s >= 10)
    );
}

#[test]
fn degenerate_graphs() {
    let empty = Csr::from_triplets(0, &[], &[], &[]).unwrap();
    let c = leiden(&empty, &opts(0), None, None).unwrap();
    assert!(c.membership.is_empty() && c.clusters == 0);
    let isolated = Csr::from_triplets(3, &[], &[], &[]).unwrap();
    let c = leiden(&isolated, &opts(0), None, None).unwrap();
    assert_eq!((c.clusters, c.quality), (3, 0.0));
    let cpm_o = LeidenOptions {
        objective: Objective::Cpm,
        ..LeidenOptions::default()
    };
    assert_eq!(leiden(&isolated, &cpm_o, None, None).unwrap().clusters, 3);
    let pair = undirected(2, &[(0, 1)], &[1.0]);
    assert_eq!(leiden(&pair, &opts(0), None, None).unwrap().clusters, 1);
    let zero = undirected(2, &[(0, 1)], &[0.0]);
    assert!(
        leiden(&zero, &opts(0), None, None)
            .unwrap()
            .quality
            .is_finite()
    );
}

#[test]
fn rejects_invalid_input() {
    let directed = Csr::from_triplets(2, &[0], &[1], &[1.0]).unwrap();
    assert!(matches!(
        leiden(&directed, &opts(0), None, None),
        Err(CommunityError::NotSymmetric { .. })
    ));
    let (g, _) = karate(false);
    for bad in [
        LeidenOptions {
            resolution: -1.0,
            ..LeidenOptions::default()
        },
        LeidenOptions {
            resolution: f64::INFINITY,
            ..LeidenOptions::default()
        },
        LeidenOptions {
            theta: f64::NAN,
            ..LeidenOptions::default()
        },
    ] {
        assert!(matches!(
            leiden(&g, &bad, None, None),
            Err(CommunityError::InvalidParameter(_))
        ));
    }
}

#[test]
fn greedy_refinement_and_iteration_limit() {
    let (g, _) = lfr("lfr-mu0.30.txt.gz");
    let greedy = leiden(
        &g,
        &LeidenOptions {
            theta: 0.0,
            ..LeidenOptions::default()
        },
        None,
        None,
    )
    .unwrap();
    assert!(greedy.quality > 0.64);
    let once = leiden(
        &g,
        &LeidenOptions {
            max_iterations: 1,
            ..LeidenOptions::default()
        },
        None,
        None,
    )
    .unwrap();
    assert_eq!(once.iterations, 1);
    assert_eq!(once.history.len(), 2);
}

/// Random graph with a weak planted structure, weights 1 to 4.
fn random_graph() -> impl Strategy<Value = Csr> {
    (2usize..60).prop_flat_map(|n| {
        proptest::collection::vec((0..n as u32, 0..n as u32, 1u8..5), 0..(4 * n)).prop_map(
            move |edges| {
                let pairs: Vec<(u32, u32)> = edges.iter().map(|e| (e.0, e.1)).collect();
                let w: Vec<f32> = edges.iter().map(|e| f32::from(e.2)).collect();
                undirected(n, &pairs, &w)
            },
        )
    })
}

fn objective() -> impl Strategy<Value = (Objective, f64)> {
    prop_oneof![
        (Just(Objective::Modularity), 0.1f64..3.0),
        (Just(Objective::Cpm), 0.01f64..2.0),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn communities_are_connected_quality_never_decreases_no_nan(
        g in random_graph(),
        (objective, resolution) in objective(),
        seed in any::<u32>(),
        theta in prop_oneof![Just(0.0), Just(0.01), Just(1.0)],
        warm in any::<bool>(),
    ) {
        let o = LeidenOptions { objective, resolution, theta, seed, ..LeidenOptions::default() };
        // A random warm start, possibly with disconnected communities.
        let start: Vec<u32> = (0..g.n() as u32).map(|i| (i.wrapping_mul(2_654_435_761) ^ seed) % 4).collect();
        let c = leiden(&g, &o, warm.then_some(&start[..]), None).unwrap();
        prop_assert_eq!(c.splits, 0, "the safeguard never had to split a community");
        prop_assert!(communities_connected(&g, &c.membership));
        prop_assert!(c.quality.is_finite());
        prop_assert!(c.history.iter().all(|q| q.is_finite()));
        for w in c.history.windows(2) {
            prop_assert!(w[1] >= w[0] - 1e-12 * (1.0 + w[0].abs()), "quality decreased: {:?}", c.history);
        }
        prop_assert!(c.stable);
        let again = leiden(&g, &o, warm.then_some(&start[..]), None).unwrap();
        prop_assert_eq!(&c, &again);
    }

    #[test]
    /// With cliques of 5 nodes or more and at most 7 of them, the cliques are the unique modularity
    /// optimum (merging two would need K_A K_B < 2m), so every run should find them.
    fn invariant_to_node_relabelling_on_clear_structures(
        sizes in proptest::collection::vec(5u32..10, 2..8),
        shuffle_seed in any::<u32>(),
        seed in any::<u32>(),
    ) {
        let (g, truth) = ring_of_cliques(&sizes);
        let n = g.n();
        let mut perm: Vec<u32> = (0..n as u32).collect();
        semantic_atlas_engine::rng::Rng::new(shuffle_seed).shuffle(&mut perm);
        // Relabelled graph: node i becomes perm[i].
        let (mut r, mut c, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for &j in g.row(i).0 {
                r.push(perm[i]);
                c.push(perm[j as usize]);
                w.push(1.0);
            }
        }
        let h = Csr::from_triplets(n, &r, &c, &w).unwrap();
        let a = leiden(&g, &opts(seed), None, None).unwrap();
        let b = leiden(&h, &opts(seed), None, None).unwrap();
        let back: Vec<u32> = (0..n).map(|i| b.membership[perm[i] as usize]).collect();
        prop_assert!(same_partition(&a.membership, &back));
        prop_assert!(same_partition(&a.membership, &truth));
        prop_assert!((a.quality - b.quality).abs() < 1e-12);
    }
}
