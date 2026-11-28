//! Tests of the 2D force simulation.
#![allow(clippy::many_single_char_names, clippy::float_cmp, missing_docs)]

use proptest::prelude::*;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::physics::{ForceParams, Simulation};

fn undirected(n: usize, pairs: &[(u32, u32)]) -> Csr {
    let r: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    let c: Vec<u32> = pairs.iter().map(|p| p.1).collect();
    let v = vec![1.0; pairs.len()];
    Csr::from_triplets(n, &r, &c, &v).unwrap().symmetrize()
}

fn ring(n: u32) -> Csr {
    let pairs: Vec<_> = (0..n).map(|i| (i, (i + 1) % n)).collect();
    undirected(n as usize, &pairs)
}

fn dist(sim: &Simulation, i: usize, j: usize) -> f32 {
    let (x, y) = (sim.x(), sim.y());
    ((x[i] - x[j]).powi(2) + (y[i] - y[j]).powi(2)).sqrt()
}

#[test]
fn is_deterministic_bit_for_bit() {
    let g = ring(40);
    let mut a = Simulation::new(&g, ForceParams::default(), 7);
    let mut b = Simulation::new(&g, ForceParams::default(), 7);
    a.step(200);
    b.step(200);
    assert_eq!(a.x(), b.x());
    assert_eq!(a.y(), b.y());
}

#[test]
fn cools_down_and_stops_within_300_ticks() {
    let mut sim = Simulation::new(&ring(30), ForceParams::default(), 1);
    let mut ticks = 0;
    while !sim.is_stable() {
        sim.step(1);
        ticks += 1;
        assert!(ticks <= 300, "still hot after 300 ticks");
    }
    let before = (sim.x().to_vec(), sim.y().to_vec());
    sim.step(10); // a stable simulation does not move any more
    assert_eq!((sim.x().to_vec(), sim.y().to_vec()), before);
}

#[test]
fn kinetic_energy_decreases_once_cool() {
    let mut sim = Simulation::new(&ring(60), ForceParams::default(), 3);
    while sim.alpha() > 0.3 {
        sim.step(1);
    }
    let mut energies = vec![sim.kinetic_energy()];
    while !sim.is_stable() {
        sim.step(1);
        energies.push(sim.kinetic_energy());
    }
    let decreasing = energies.windows(2).filter(|w| w[1] <= w[0]).count();
    let share = decreasing as f64 / (energies.len() - 1) as f64;
    assert!(
        share >= 0.95,
        "energy decreased on only {share:.2} of the ticks"
    );
}

#[test]
fn a_linked_pair_settles_at_the_link_distance_without_repulsion() {
    let params = ForceParams {
        charge: 0.0,
        link_distance: 40.0,
        ..ForceParams::default()
    };
    let mut sim = Simulation::new(&undirected(2, &[(0, 1)]), params, 0);
    sim.step(300);
    let d = dist(&sim, 0, 1);
    assert!((d - 40.0).abs() < 2.0, "distance {d}");
}

#[test]
fn unlinked_nodes_repel_each_other() {
    let mut sim = Simulation::new(
        &undirected(2, &[]),
        ForceParams {
            center: 0.0,
            ..ForceParams::default()
        },
        0,
    );
    let start = dist(&sim, 0, 1);
    sim.step(50);
    assert!(dist(&sim, 0, 1) > start);
}

#[test]
fn barnes_hut_with_theta_zero_matches_the_exact_forces() {
    let g = ring(25);
    let exact = ForceParams {
        theta: 0.0,
        ..ForceParams::default()
    };
    let mut a = Simulation::new(&g, exact, 5);
    let mut b = Simulation::new(&g, exact, 5);
    a.step(1);
    b.step_exact_for_tests(1);
    for i in 0..25 {
        assert!(
            (a.x()[i] - b.x()[i]).abs() < 1e-3 && (a.y()[i] - b.y()[i]).abs() < 1e-3,
            "node {i}"
        );
    }
}

#[test]
fn barnes_hut_approximates_the_exact_layout() {
    let g = ring(80);
    let mut approx = Simulation::new(&g, ForceParams::default(), 9);
    let mut exact = Simulation::new(&g, ForceParams::default(), 9);
    approx.step(1);
    exact.step_exact_for_tests(1);
    let err: f32 = (0..80)
        .map(|i| (approx.x()[i] - exact.x()[i]).abs() + (approx.y()[i] - exact.y()[i]).abs())
        .sum::<f32>()
        / 80.0;
    assert!(err < 0.5, "mean error {err}");
}

#[test]
fn a_pinned_node_does_not_move_and_reheating_restarts() {
    let mut sim = Simulation::new(&ring(10), ForceParams::default(), 2);
    sim.pin(3, 100.0, -50.0);
    sim.step(300);
    assert_eq!((sim.x()[3], sim.y()[3]), (100.0, -50.0));
    assert!(sim.is_stable());
    sim.unpin(3);
    sim.reheat(0.5);
    assert!(!sim.is_stable());
    sim.step(5);
    assert_ne!((sim.x()[3], sim.y()[3]), (100.0, -50.0));
}

#[test]
fn the_centre_force_keeps_the_layout_around_the_origin() {
    let mut sim = Simulation::new(&ring(50), ForceParams::default(), 4);
    sim.step(300);
    let cx: f32 = sim.x().iter().sum::<f32>() / 50.0;
    let cy: f32 = sim.y().iter().sum::<f32>() / 50.0;
    assert!(cx.abs() < 5.0 && cy.abs() < 5.0, "centroid ({cx}, {cy})");
}

#[test]
fn handles_empty_and_single_node_graphs() {
    let mut empty = Simulation::new(&undirected(0, &[]), ForceParams::default(), 0);
    empty.step(10);
    assert!(empty.x().is_empty());
    let mut one = Simulation::new(&undirected(1, &[]), ForceParams::default(), 0);
    one.step(10);
    assert!(one.x()[0].is_finite() && one.y()[0].is_finite());
}

proptest! {
    #[test]
    fn never_produces_nan_or_infinity(n in 1usize..40, pairs in proptest::collection::vec((0u32..40, 0u32..40), 0..80), seed: u32) {
        let pairs: Vec<_> = pairs.into_iter().filter(|p| (p.0 as usize) < n && (p.1 as usize) < n).collect();
        let mut sim = Simulation::new(&undirected(n, &pairs), ForceParams::default(), seed);
        // coincident starting points stress the repulsion
        for i in 0..n { sim.pin(i, 0.0, 0.0); sim.unpin(i); }
        sim.step(120);
        prop_assert!(sim.x().iter().chain(sim.y()).all(|v| v.is_finite()));
    }
}
