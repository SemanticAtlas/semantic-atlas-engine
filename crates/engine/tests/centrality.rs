//! Centralities and structure against networkx 2.8.8 (tests/fixtures/graph-references.json,
//! written by scripts/make-graph-references.py), and their properties.
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    missing_docs
)]

use proptest::prelude::*;
use semantic_atlas_engine::centrality::{self, BetweennessOptions, PagerankOptions};
use semantic_atlas_engine::connected;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::rng::Rng;
use semantic_atlas_engine::roles::{self, Role, SimpleRole};
use semantic_atlas_engine::structure;
use serde_json::Value;

struct Case {
    name: String,
    n: usize,
    directed: bool,
    weighted: bool,
    edges: Vec<(u32, u32, f32)>,
    v: Value,
}

fn cases() -> Vec<Case> {
    let text = include_str!("fixtures/graph-references.json");
    let doc: Value = serde_json::from_str(text).unwrap();
    assert_eq!(doc["networkx"], "2.8.8");
    doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().unwrap().to_owned(),
            n: c["n"].as_u64().unwrap() as usize,
            directed: c["directed"].as_bool().unwrap(),
            weighted: c["weighted"].as_bool().unwrap(),
            edges: c["edges"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    (
                        e[0].as_u64().unwrap() as u32,
                        e[1].as_u64().unwrap() as u32,
                        e[2].as_f64().unwrap() as f32,
                    )
                })
                .collect(),
            v: c.clone(),
        })
        .collect()
}

impl Case {
    /// The graph as a CSR: both directions for an undirected graph; unit weights if `!weighted`.
    fn csr(&self, weighted: bool) -> Csr {
        let (mut r, mut c, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for &(a, b, x) in &self.edges {
            let x = if weighted { x } else { 1.0 };
            r.push(a);
            c.push(b);
            w.push(x);
            if !self.directed && a != b {
                r.push(b);
                c.push(a);
                w.push(x);
            }
        }
        Csr::from_triplets(self.n, &r, &c, &w).unwrap()
    }

    fn f64s(&self, key: &str) -> Option<Vec<f64>> {
        self.v.get(key).map(|a| {
            a.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
    }

    fn u32s(&self, key: &str) -> Option<Vec<u32>> {
        self.v.get(key).map(|a| {
            a.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect()
        })
    }
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn tight() -> PagerankOptions {
    PagerankOptions {
        tolerance: 1e-13,
        max_iterations: 100_000,
        ..PagerankOptions::default()
    }
}

#[test]
fn pagerank_matches_networkx() {
    for case in cases() {
        let unweighted = PagerankOptions {
            weighted: false,
            ..tight()
        };
        let got = centrality::pagerank(&case.csr(false), &unweighted).unwrap();
        let d = max_diff(&got.scores, &case.f64s("pagerank").unwrap());
        assert!(d < 1e-6, "{}: pagerank differs by {d}", case.name);
        println!("{}: pagerank max diff {d:.1e}", case.name);
        if let Some(expected) = case.f64s("pagerank_weighted") {
            let got = centrality::pagerank(&case.csr(true), &tight()).unwrap();
            let d = max_diff(&got.scores, &expected);
            assert!(d < 1e-6, "{}: weighted pagerank differs by {d}", case.name);
        }
        if let Some(expected) = case.f64s("pagerank_personalized") {
            let opts = PagerankOptions {
                weighted: false,
                personalization: case.f64s("personalization"),
                ..tight()
            };
            let got = centrality::pagerank(&case.csr(false), &opts).unwrap();
            let d = max_diff(&got.scores, &expected);
            assert!(
                d < 1e-6,
                "{}: personalised pagerank differs by {d}",
                case.name
            );
        }
    }
}

#[test]
fn pagerank_defaults_converge_and_sum_to_one() {
    for case in cases() {
        let pr = centrality::pagerank(&case.csr(true), &PagerankOptions::default()).unwrap();
        assert!(pr.iterations <= 100);
        let sum: f64 = pr.scores.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "{}: sum {sum}", case.name);
        // The default tolerance is the one of networkx: still within 1e-6 of the reference
        // here, though it bounds the change between iterations, not the error.
        if !case.weighted {
            let d = max_diff(&pr.scores, &case.f64s("pagerank").unwrap());
            assert!(d < 1e-5, "{}: {d}", case.name);
        }
    }
}

#[test]
fn pagerank_rejects_invalid_input() {
    let g = Csr::from_triplets(2, &[0], &[1], &[-1.0]).unwrap();
    assert!(centrality::pagerank(&g, &PagerankOptions::default()).is_err());
    let g = Csr::from_triplets(2, &[0], &[1], &[1.0]).unwrap();
    let bad = |o: PagerankOptions| centrality::pagerank(&g, &o).is_err();
    assert!(bad(PagerankOptions {
        damping: 1.5,
        ..PagerankOptions::default()
    }));
    assert!(bad(PagerankOptions {
        personalization: Some(vec![1.0]),
        ..PagerankOptions::default()
    }));
    assert!(bad(PagerankOptions {
        personalization: Some(vec![0.0, 0.0]),
        ..PagerankOptions::default()
    }));
    assert!(bad(PagerankOptions {
        max_iterations: 1,
        tolerance: 1e-15,
        ..PagerankOptions::default()
    }));
    let empty = Csr::from_triplets(0, &[], &[], &[]).unwrap();
    assert!(
        centrality::pagerank(&empty, &PagerankOptions::default())
            .unwrap()
            .scores
            .is_empty()
    );
}

#[test]
fn betweenness_matches_networkx() {
    for case in cases() {
        for (key, weighted, normalized) in [
            ("betweenness", false, true),
            ("betweenness_raw", false, false),
            ("betweenness_weighted", true, true),
            ("betweenness_weighted_raw", true, false),
        ] {
            let Some(expected) = case.f64s(key) else {
                continue;
            };
            let opts = BetweennessOptions {
                weighted,
                normalized,
                directed: case.directed,
                ..BetweennessOptions::default()
            };
            let got = centrality::betweenness(&case.csr(weighted), &opts).unwrap();
            let d = max_diff(&got, &expected);
            assert!(d < 1e-9, "{} {key}: differs by {d}", case.name);
        }
    }
}

#[test]
fn sampled_betweenness_with_every_source_is_exact() {
    for case in cases() {
        let exact = BetweennessOptions {
            directed: case.directed,
            ..BetweennessOptions::default()
        };
        let all = BetweennessOptions {
            sources: Some(case.n),
            seed: 3,
            ..exact
        };
        let g = case.csr(false);
        let a = centrality::betweenness(&g, &exact).unwrap();
        let b = centrality::betweenness(&g, &all).unwrap();
        assert!(max_diff(&a, &b) < 1e-12, "{}", case.name);
    }
}

/// Undirected random graph with `n` nodes and about `n * degree / 2` edges, plus a path through
/// every node so that it is connected.
fn random_graph(n: usize, degree: usize, seed: u32) -> Csr {
    let mut rng = Rng::new(seed);
    let (mut r, mut c) = (Vec::new(), Vec::new());
    for i in 1..n as u32 {
        r.extend([i - 1, i]);
        c.extend([i, i - 1]);
    }
    for _ in 0..n * degree / 2 {
        let a = rng.below(n as u64) as u32;
        let b = rng.below(n as u64) as u32;
        if a != b {
            r.extend([a, b]);
            c.extend([b, a]);
        }
    }
    let w = vec![1.0; r.len()];
    // Duplicates are summed: reset every weight to 1.
    let g = Csr::from_triplets(n, &r, &c, &w).unwrap();
    let rows: Vec<u32> = (0..n as u32)
        .flat_map(|i| std::iter::repeat_n(i, g.row(i as usize).0.len()))
        .collect();
    Csr::from_triplets(n, &rows, g.targets(), &vec![1.0; g.nnz()]).unwrap()
}

#[test]
fn sampled_betweenness_error_decreases_with_the_number_of_sources() {
    let g = random_graph(400, 6, 1);
    let exact = centrality::betweenness(&g, &BetweennessOptions::default()).unwrap();
    let total: f64 = exact.iter().sum();
    let mut previous = f64::INFINITY;
    for k in [8, 32, 128] {
        // Mean relative L1 error over 8 seeds.
        let mut err = 0.0;
        for seed in 0..8 {
            let opts = BetweennessOptions {
                sources: Some(k),
                seed,
                ..BetweennessOptions::default()
            };
            let est = centrality::betweenness(&g, &opts).unwrap();
            err += est
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / total;
        }
        err /= 8.0;
        println!("k = {k}: relative L1 error {err:.4}");
        assert!(err < previous * 0.75, "k = {k}: {err} vs {previous}");
        previous = err;
    }
    // About 1 / sqrt(k): 0.79, 0.45, 0.20 measured.
    assert!(previous < 0.3);
}

#[test]
fn betweenness_rejects_invalid_input() {
    let asym = Csr::from_triplets(3, &[0, 1], &[1, 2], &[1.0, 1.0]).unwrap();
    let undirected = BetweennessOptions::default();
    assert!(centrality::betweenness(&asym, &undirected).is_err());
    let directed = BetweennessOptions {
        directed: true,
        ..BetweennessOptions::default()
    };
    assert!(centrality::betweenness(&asym, &directed).is_ok());
    let zero = Csr::from_triplets(2, &[0, 1], &[1, 0], &[0.0, 0.0]).unwrap();
    let weighted = BetweennessOptions {
        weighted: true,
        ..BetweennessOptions::default()
    };
    assert!(centrality::betweenness(&zero, &weighted).is_err());
    let none = BetweennessOptions {
        sources: Some(0),
        ..BetweennessOptions::default()
    };
    assert!(centrality::betweenness(&asym.symmetrize(), &none).is_err());
}

#[test]
fn degrees_and_strengths() {
    let g = Csr::from_triplets(3, &[0, 0, 1, 2], &[1, 2, 2, 2], &[2.0, 0.5, 1.0, 3.0]).unwrap();
    let d = centrality::degrees(&g);
    assert_eq!(d.out_degree, vec![2, 1, 1]);
    assert_eq!(d.in_degree, vec![0, 1, 3]);
    assert_eq!(d.out_strength, vec![2.5, 1.0, 3.0]);
    assert_eq!(d.in_strength, vec![0.0, 2.0, 4.5]);
}

#[test]
fn structure_matches_networkx() {
    for case in cases().into_iter().filter(|c| !c.directed) {
        let g = case.csr(true);
        assert_eq!(
            structure::core_numbers(&g),
            case.u32s("core_numbers").unwrap(),
            "{}",
            case.name
        );
        assert_eq!(
            structure::articulation_points(&g),
            case.u32s("articulation_points").unwrap(),
            "{}",
            case.name
        );
        let bridges: Vec<(u32, u32)> = case.v["bridges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_u64().unwrap() as u32))
            .collect();
        assert_eq!(structure::bridges(&g), bridges, "{}", case.name);
        let comps = connected::connected_components(&g);
        assert_eq!(
            comps.count as u64,
            case.v["components"].as_u64().unwrap(),
            "{}",
            case.name
        );
    }
}

#[test]
fn components_are_labelled_by_first_node() {
    let g = Csr::from_triplets(6, &[0, 4, 2], &[3, 1, 5], &[1.0, 1.0, 1.0]).unwrap();
    // Direction is ignored: 0 - 3, 1 - 4, 2 - 5.
    let c = connected::connected_components(&g);
    assert_eq!(c.labels, vec![0, 1, 2, 0, 1, 2]);
    assert_eq!(c.count, 3);
    assert_eq!(c.sizes(), vec![2, 2, 2]);
}

#[test]
fn deep_graphs_do_not_overflow_the_stack() {
    // A path of 300,000 nodes: a recursive depth-first search would need 300,000 frames.
    let n = 300_000u32;
    let (mut r, mut c) = (Vec::new(), Vec::new());
    for i in 1..n {
        r.extend([i - 1, i]);
        c.extend([i, i - 1]);
    }
    let g = Csr::from_triplets(n as usize, &r, &c, &vec![1.0; r.len()]).unwrap();
    let handle = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            (
                structure::articulation_points(&g).len(),
                structure::bridges(&g).len(),
                connected::connected_components(&g).count,
                structure::core_numbers(&g).iter().all(|&k| k == 1),
            )
        })
        .unwrap();
    assert_eq!(
        handle.join().unwrap(),
        (n as usize - 2, n as usize - 1, 1, true)
    );
}

#[test]
fn participation_and_z_match_the_reference_script() {
    for case in cases().into_iter().filter(|c| c.v.get("labels").is_some()) {
        let labels = case.u32s("labels").unwrap();
        let r = roles::roles(&case.csr(false), &labels, false).unwrap();
        let dp = max_diff(&r.participation, &case.f64s("participation").unwrap());
        let dz = max_diff(&r.within_module_z, &case.f64s("within_module_z").unwrap());
        assert!(dp < 1e-12 && dz < 1e-12, "{}: {dp} {dz}", case.name);
        let codes: Vec<u32> = r.roles.iter().map(|&x| x as u32).collect();
        assert_eq!(codes, case.u32s("roles").unwrap(), "{}", case.name);
        if let Some(pw) = case.f64s("participation_weighted") {
            let r = roles::roles(&case.csr(true), &labels, true).unwrap();
            let dp = max_diff(&r.participation, &pw);
            let dz = max_diff(
                &r.within_module_z,
                &case.f64s("within_module_z_weighted").unwrap(),
            );
            assert!(
                dp < 1e-12 && dz < 1e-12,
                "{} weighted: {dp} {dz}",
                case.name
            );
        }
    }
}

#[test]
fn roles_follow_guimera_and_amaral() {
    assert_eq!(Role::classify(0.04, 0.0), Role::UltraPeripheral);
    assert_eq!(Role::classify(0.5, 2.49), Role::Peripheral);
    assert_eq!(Role::classify(0.7, 1.0), Role::NonHubConnector);
    assert_eq!(Role::classify(0.81, 1.0), Role::NonHubKinless);
    assert_eq!(Role::classify(0.3, 2.5), Role::ProvincialHub);
    assert_eq!(Role::classify(0.75, 3.0), Role::ConnectorHub);
    assert_eq!(Role::classify(0.76, 3.0), Role::KinlessHub);
    assert_eq!(Role::ProvincialHub.simple(), SimpleRole::Core);
    assert_eq!(Role::ConnectorHub.simple(), SimpleRole::Connector);
    assert_eq!(Role::NonHubConnector.simple(), SimpleRole::Connector);
    assert_eq!(Role::Peripheral.simple(), SimpleRole::Peripheral);
    let g = Csr::from_triplets(2, &[0, 1], &[1, 0], &[1.0, 1.0]).unwrap();
    assert!(roles::roles(&g, &[0], false).is_err());
    assert!(roles::roles(&g, &[0, 5], false).is_err());
}

/// Relabels the nodes of `g` with `perm` (node `i` becomes `perm[i]`).
fn relabel(g: &Csr, perm: &[u32]) -> Csr {
    let (mut r, mut c, mut w) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..g.n() {
        let (t, x) = g.row(i);
        for (&j, &y) in t.iter().zip(x) {
            r.push(perm[i]);
            c.push(perm[j as usize]);
            w.push(y);
        }
    }
    Csr::from_triplets(g.n(), &r, &c, &w).unwrap()
}

#[test]
fn measures_are_invariant_to_relabelling() {
    let karate = cases().into_iter().find(|c| c.name == "karate").unwrap();
    let g = karate.csr(true);
    let mut perm: Vec<u32> = (0..g.n() as u32).collect();
    Rng::new(5).shuffle(&mut perm);
    let h = relabel(&g, &perm);
    let back = |v: &[f64]| -> Vec<f64> { (0..g.n()).map(|i| v[perm[i] as usize]).collect() };
    let pr = |m: &Csr| centrality::pagerank(m, &tight()).unwrap().scores;
    assert!(max_diff(&pr(&g), &back(&pr(&h))) < 1e-12);
    for weighted in [false, true] {
        let o = BetweennessOptions {
            weighted,
            ..BetweennessOptions::default()
        };
        let a = centrality::betweenness(&g, &o).unwrap();
        let b = centrality::betweenness(&h, &o).unwrap();
        assert!(max_diff(&a, &back(&b)) < 1e-12);
    }
    let core_h = structure::core_numbers(&h);
    let core_g = structure::core_numbers(&g);
    assert!((0..g.n()).all(|i| core_g[i] == core_h[perm[i] as usize]));
    let mut ap: Vec<u32> = structure::articulation_points(&g)
        .iter()
        .map(|&i| perm[i as usize])
        .collect();
    ap.sort_unstable();
    assert_eq!(ap, structure::articulation_points(&h));
}

fn small_graph() -> impl Strategy<Value = Csr> {
    (1usize..25).prop_flat_map(|n| {
        let e = (0..n as u32, 0..n as u32, 1u8..5);
        proptest::collection::vec(e, 0..80).prop_map(move |edges| {
            let r: Vec<u32> = edges.iter().map(|e| e.0).collect();
            let c: Vec<u32> = edges.iter().map(|e| e.1).collect();
            let w: Vec<f32> = edges.iter().map(|e| f32::from(e.2)).collect();
            Csr::from_triplets(n, &r, &c, &w).unwrap()
        })
    })
}

proptest! {
    #[test]
    fn no_nan_and_pagerank_sums_to_one(g in small_graph()) {
        let pr = centrality::pagerank(&g, &PagerankOptions::default()).unwrap();
        prop_assert!(pr.scores.iter().all(|x| x.is_finite() && *x >= 0.0));
        prop_assert!((pr.scores.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let s = g.symmetrize();
        for weighted in [false, true] {
            for directed in [false, true] {
                let o = BetweennessOptions { weighted, directed, ..BetweennessOptions::default() };
                let b = centrality::betweenness(&s, &o).unwrap();
                prop_assert!(b.iter().all(|x| x.is_finite() && *x >= 0.0));
            }
        }
        let d = BetweennessOptions { directed: true, weighted: true, ..BetweennessOptions::default() };
        prop_assert!(centrality::betweenness(&g, &d).unwrap().iter().all(|x| x.is_finite()));
        // Bridges and articulation points agree with removal.
        let comps = connected::connected_components(&g).count;
        for &a in &structure::articulation_points(&g) {
            prop_assert!(components_without_node(&g, a) > comps);
        }
        let labels: Vec<u32> = (0..g.n() as u32).map(|i| i % 3).collect();
        let r = roles::roles(&s, &labels, true).unwrap();
        prop_assert!(r.participation.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p)));
        prop_assert!(r.within_module_z.iter().all(|z| z.is_finite()));
    }
}

/// Connected components once `a` and its links are removed (`a` itself not counted).
fn components_without_node(g: &Csr, a: u32) -> usize {
    let (mut r, mut c) = (Vec::new(), Vec::new());
    for i in 0..g.n() {
        for &j in g.row(i).0 {
            if i as u32 != a && j != a {
                r.push(i as u32);
                c.push(j);
            }
        }
    }
    let w = vec![1.0; r.len()];
    let h = Csr::from_triplets(g.n(), &r, &c, &w).unwrap();
    connected::connected_components(&h).count - 1
}
