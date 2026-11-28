//! Quality and agreement measures against networkx and scikit-learn (tests/fixtures).
#![allow(missing_docs, clippy::float_cmp, clippy::many_single_char_names)]

mod common;

use common::{karate, reference, u32s, undirected};
use proptest::prelude::*;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::partition::{
    CommunityError, canonical, cluster_sizes, connected_components, dense_labels,
};
use semantic_atlas_engine::quality::{
    AmiNormalization, adjusted_mutual_information as ami, adjusted_rand_index as ari, conductance,
    cpm, modularity,
};

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

#[test]
fn modularity_and_cpm_match_networkx_and_the_definition() {
    let r = reference();
    let k = &r["karate"];
    let mut checked = 0;
    for case in k["quality"].as_array().unwrap() {
        let weighted = case["weighted"].as_bool().unwrap();
        let (g, _) = karate(weighted);
        let p = u32s(&k["partitions"][case["partition"].as_str().unwrap()]);
        let gamma = case["resolution"].as_f64().unwrap();
        let q = modularity(&g, &p, gamma).unwrap();
        let expected = case["modularity"].as_f64().unwrap();
        assert!(
            close(q, expected, 1e-14),
            "{case}: modularity {q} vs {expected}"
        );
        let c = cpm(&g, &p, case["cpm_resolution"].as_f64().unwrap()).unwrap();
        let expected = case["cpm"].as_f64().unwrap();
        assert!(close(c, expected, 1e-12), "{case}: cpm {c} vs {expected}");
        checked += 1;
    }
    assert_eq!(checked, 24);
}

#[test]
fn karate_optimum_has_the_known_modularity() {
    let (g, _) = karate(false);
    let p = u32s(&reference()["karate"]["partitions"]["optimum4"]);
    assert!((modularity(&g, &p, 1.0).unwrap() - 0.419_789_612_097_304_4).abs() < 1e-15);
}

#[test]
fn conductance_matches_networkx() {
    let r = reference();
    let k = &r["karate"];
    for (name, expected) in k["conductance"].as_object().unwrap() {
        for (weighted, key) in [(false, "unweighted"), (true, "weighted")] {
            let (g, _) = karate(weighted);
            let p = u32s(&k["partitions"][name]);
            let (dense, _) = dense_labels(&p);
            // networkx lists the communities by label; the dense labels follow first appearance,
            // so map them back to the original labels.
            let mut by_label: Vec<(u32, f64)> = Vec::new();
            let phi = conductance(&g, &dense).unwrap();
            for (i, &d) in dense.iter().enumerate() {
                if !by_label.iter().any(|x| x.0 == p[i]) {
                    by_label.push((p[i], phi[d as usize]));
                }
            }
            by_label.sort_by_key(|x| x.0);
            let want: Vec<f64> = expected[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            assert_eq!(by_label.len(), want.len());
            for ((_, a), b) in by_label.iter().zip(&want) {
                assert!(close(*a, *b, 1e-14), "{name} {key}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn ari_and_ami_match_scikit_learn() {
    let r = reference();
    let mut checked = 0;
    for case in r["partition_agreement"].as_array().unwrap() {
        let (a, b) = (u32s(&case["a"]), u32s(&case["b"]));
        let name = case["name"].as_str().unwrap();
        let got = ari(&a, &b).unwrap();
        let want = case["ari"].as_f64().unwrap();
        assert!((got - want).abs() <= 1e-15, "{name}: ARI {got} vs {want}");
        for (norm, key) in [
            (AmiNormalization::Arithmetic, "ami_arithmetic"),
            (AmiNormalization::Max, "ami_max"),
        ] {
            let got = ami(&a, &b, norm).unwrap();
            let want = case[key].as_f64().unwrap();
            assert!((got - want).abs() <= 1e-12, "{name}: {key} {got} vs {want}");
        }
        checked += 1;
    }
    assert_eq!(checked, 13);
}

#[test]
fn agreement_edge_cases() {
    assert_eq!(ari(&[], &[]).unwrap(), 1.0);
    assert_eq!(ami(&[], &[], AmiNormalization::Arithmetic).unwrap(), 1.0);
    let singletons: Vec<u32> = (0..10).collect();
    assert_eq!(ari(&singletons, &singletons).unwrap(), 1.0);
    assert_eq!(
        ami(&singletons, &singletons, AmiNormalization::Max).unwrap(),
        1.0
    );
    assert_eq!(ari(&[0, 0, 0], &[7, 7, 7]).unwrap(), 1.0);
    assert!(matches!(
        ari(&[0, 1], &[0]),
        Err(CommunityError::LengthMismatch { .. })
    ));
}

#[test]
fn measures_validate_the_graph() {
    let directed = Csr::from_triplets(2, &[0], &[1], &[1.0]).unwrap();
    assert!(matches!(
        modularity(&directed, &[0, 0], 1.0),
        Err(CommunityError::NotSymmetric { .. })
    ));
    let looped = Csr::from_triplets(2, &[0, 0, 1], &[0, 1, 0], &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(cpm(&looped, &[0, 0], 1.0), Err(CommunityError::SelfLoop(0)));
    let negative = Csr::from_triplets(2, &[0, 1], &[1, 0], &[-1.0, -1.0]).unwrap();
    assert_eq!(
        modularity(&negative, &[0, 0], 1.0),
        Err(CommunityError::NegativeWeight)
    );
    let (g, _) = karate(false);
    assert!(matches!(
        modularity(&g, &[0; 3], 1.0),
        Err(CommunityError::LengthMismatch { .. })
    ));
    assert!(matches!(
        modularity(&g, &[0; 34], f64::NAN),
        Err(CommunityError::InvalidParameter(_))
    ));
    assert!(matches!(
        conductance(&g, &[40; 34]),
        Err(CommunityError::LabelOutOfRange { .. })
    ));
}

#[test]
fn graph_without_edges() {
    let g = Csr::from_triplets(3, &[], &[], &[]).unwrap();
    assert_eq!(modularity(&g, &[0, 1, 2], 1.0).unwrap(), 0.0);
    assert_eq!(cpm(&g, &[0, 0, 1], 1.0).unwrap(), -5.0);
    assert_eq!(conductance(&g, &[0, 0, 2]).unwrap()[..1], [0.0]);
    assert!(
        conductance(&g, &[0, 0, 2]).unwrap()[1].is_nan(),
        "label 1 has no node"
    );
    assert_eq!(connected_components(&g).unwrap(), (vec![0, 1, 2], 3));
}

#[test]
fn components_are_numbered_by_smallest_node() {
    let g = undirected(6, &[(4, 5), (0, 3), (3, 1)], &[1.0, 1.0, 0.0]);
    assert_eq!(
        connected_components(&g).unwrap(),
        (vec![0, 0, 1, 0, 2, 2], 3)
    );
}

#[test]
fn canonical_labels_follow_size_then_smallest_node() {
    assert_eq!(canonical(&[9, 4, 4, 9, 4, 1]), (vec![1, 0, 0, 1, 0, 2], 3));
    assert_eq!(canonical(&[3, 3, 5, 5]), (vec![0, 0, 1, 1], 2));
    assert_eq!(dense_labels(&[u32::MAX, 0, u32::MAX]), (vec![0, 1, 0], 2));
    assert_eq!(cluster_sizes(&[0, 2, 2]).unwrap(), vec![1, 0, 2]);
}

fn partition(n: usize, k: u32) -> impl Strategy<Value = Vec<u32>> {
    proptest::collection::vec(0..k, n)
}

proptest! {
    #[test]
    fn self_agreement_is_one(p in (1usize..80, 1u32..30).prop_flat_map(|(n, k)| partition(n, k))) {
        prop_assert_eq!(ari(&p, &p).unwrap(), 1.0);
        prop_assert_eq!(ami(&p, &p, AmiNormalization::Arithmetic).unwrap(), 1.0);
        prop_assert_eq!(ami(&p, &p, AmiNormalization::Max).unwrap(), 1.0);
    }

    #[test]
    fn agreement_is_symmetric_label_free_and_finite(
        (a, b) in (2usize..120, 1u32..12, 1u32..12).prop_flat_map(|(n, ka, kb)| (partition(n, ka), partition(n, kb))),
        shift in 1u32..1000,
    ) {
        let relabelled: Vec<u32> = b.iter().map(|&x| x * 7 + shift).collect();
        let x = ari(&a, &b).unwrap();
        prop_assert!(x.is_finite() && x <= 1.0);
        prop_assert_eq!(x, ari(&b, &a).unwrap());
        prop_assert_eq!(x, ari(&a, &relabelled).unwrap());
        for norm in [AmiNormalization::Arithmetic, AmiNormalization::Max] {
            let y = ami(&a, &b, norm).unwrap();
            prop_assert!(y.is_finite() && y <= 1.0 + 1e-12);
            prop_assert!((y - ami(&b, &a, norm).unwrap()).abs() < 1e-12);
            prop_assert_eq!(y, ami(&a, &relabelled, norm).unwrap());
        }
    }

    #[test]
    fn modularity_is_label_free_and_bounded(
        (n, edges, p) in (2usize..40).prop_flat_map(|n| (
            Just(n),
            proptest::collection::vec((0..n as u32, 0..n as u32, 1u8..5), 0..120),
            partition(n, 6),
        )),
        gamma in 0.0f64..3.0,
    ) {
        let pairs: Vec<(u32, u32)> = edges.iter().map(|e| (e.0, e.1)).collect();
        let w: Vec<f32> = edges.iter().map(|e| f32::from(e.2)).collect();
        let g = undirected(n, &pairs, &w);
        let q = modularity(&g, &p, gamma).unwrap();
        prop_assert!(q.is_finite() && q <= 1.0 + 1e-12);
        let relabelled: Vec<u32> = p.iter().map(|&x| 100 - x).collect();
        prop_assert!((q - modularity(&g, &relabelled, gamma).unwrap()).abs() < 1e-12);
        let c = cpm(&g, &p, gamma).unwrap();
        prop_assert!(c.is_finite());
        for phi in conductance(&g, &dense_labels(&p).0).unwrap() {
            prop_assert!((0.0..=1.0 + 1e-12).contains(&phi));
        }
    }
}
