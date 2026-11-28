//! Tests of the 3D force simulation (octree Barnes-Hut), with the specification's thresholds
//! (section 8.4) and the forces of the free physics view.
#![allow(
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    missing_docs
)]

use proptest::prelude::*;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::physics::ForceParams;
use semantic_atlas_engine::physics3d::Simulation3;
use semantic_atlas_engine::rng::Rng;

fn graph(n: usize, pairs: &[(u32, u32, f32)]) -> Csr {
    let r: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    let c: Vec<u32> = pairs.iter().map(|p| p.1).collect();
    let v: Vec<f32> = pairs.iter().map(|p| p.2).collect();
    Csr::from_triplets(n, &r, &c, &v).unwrap().symmetrize()
}

fn ring(n: u32) -> Csr {
    let pairs: Vec<_> = (0..n).map(|i| (i, (i + 1) % n, 1.0)).collect();
    graph(n as usize, &pairs)
}

/// Four groups of 30 nodes, linked inside their group at random and a little across.
fn groups(seed: u32) -> (Csr, Vec<u32>) {
    let n = 120;
    let group: Vec<u32> = (0..n).map(|i| (i % 4) as u32).collect();
    let mut rng = Rng::new(seed);
    let mut pairs = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let p = if group[i] == group[j] { 0.08 } else { 0.01 };
            if rng.next_f64() < p {
                pairs.push((i as u32, j as u32, 1.0));
            }
        }
    }
    (graph(n, &pairs), group)
}

fn dist(s: &Simulation3, i: usize, j: usize) -> f32 {
    ((s.x()[i] - s.x()[j]).powi(2) + (s.y()[i] - s.y()[j]).powi(2) + (s.z()[i] - s.z()[j]).powi(2))
        .sqrt()
}

fn intra_over_inter(s: &Simulation3, group: &[u32]) -> f64 {
    let (mut intra, mut ni, mut inter, mut ne) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..group.len() {
        for j in (i + 1)..group.len() {
            let d = f64::from(dist(s, i, j));
            if group[i] == group[j] {
                intra += d;
                ni += 1.0;
            } else {
                inter += d;
                ne += 1.0;
            }
        }
    }
    (intra / ni) / (inter / ne)
}

#[test]
fn default_3d_parameters_use_a_finer_barnes_hut() {
    assert_eq!(ForceParams::default_3d().theta, 0.6);
    assert_eq!(
        ForceParams::default_3d().charge,
        ForceParams::default().charge
    );
}

#[test]
fn starts_on_a_sphere_spiral_in_three_dimensions_and_is_deterministic() {
    let g = ring(40);
    let a = Simulation3::new(&g, ForceParams::default_3d(), 7);
    assert!(a.z().iter().any(|&z| z != 0.0));
    let mut b = Simulation3::new(&g, ForceParams::default_3d(), 7);
    let mut c = Simulation3::new(&g, ForceParams::default_3d(), 7);
    b.step(200);
    c.step(200);
    assert_eq!(b.x(), c.x());
    assert_eq!(b.y(), c.y());
    assert_eq!(b.z(), c.z());
}

#[test]
fn energy_decreases_and_stops_within_300_ticks_with_every_force() {
    let (g, group) = groups(5);
    let n = g.n();
    let mut sim = Simulation3::with_weights(&g, ForceParams::default_3d(), 2);
    sim.set_groups(&group).unwrap();
    sim.set_cohesion(0.5);
    let ax: Vec<f32> = (0..n).map(|i| (i as f32 * 7.0) % 200.0 - 100.0).collect();
    let ay: Vec<f32> = ax.iter().rev().copied().collect();
    let az: Vec<f32> = (0..n).map(|i| (i as f32 * 13.0) % 200.0 - 100.0).collect();
    sim.set_anchors(&ax, &ay, &az).unwrap();
    sim.set_anchor(0.3);
    sim.set_collide(3.0);
    let (mut ticks, mut down, mut cool) = (0, 0, 0);
    let mut last = f64::INFINITY;
    while !sim.is_stable() {
        sim.step(1);
        ticks += 1;
        let e = sim.kinetic_energy();
        if sim.alpha() < 0.3 {
            cool += 1;
            if e <= last {
                down += 1;
            }
        }
        last = e;
        assert!(ticks <= 300);
    }
    assert!(
        f64::from(down) >= 0.95 * f64::from(cool),
        "{down} of {cool}"
    );
}

#[test]
fn cohesion_pulls_the_groups_together() {
    let (g, group) = groups(3);
    let mut loose = Simulation3::new(&g, ForceParams::default_3d(), 1);
    loose.step(1000);
    let mut tight = Simulation3::new(&g, ForceParams::default_3d(), 1);
    tight.set_groups(&group).unwrap();
    tight.set_cohesion(1.0);
    tight.step(1000);
    let (a, b) = (
        intra_over_inter(&loose, &group),
        intra_over_inter(&tight, &group),
    );
    assert!(b < 0.7 * a, "ratio {a} -> {b}");
}

#[test]
fn anchoring_at_one_keeps_the_nodes_at_their_targets() {
    let (g, _) = groups(4);
    let n = g.n();
    let mut rng = Rng::new(9);
    let mut coord = || -> Vec<f32> {
        (0..n)
            .map(|_| (rng.next_f64() as f32 - 0.5) * 400.0)
            .collect()
    };
    let (ax, ay, az) = (coord(), coord(), coord());
    let mut sim = Simulation3::new(&g, ForceParams::default_3d(), 1);
    sim.set_positions(&ax, &ay, &az).unwrap();
    sim.set_anchors(&ax, &ay, &az).unwrap();
    sim.set_anchor(1.0);
    sim.step(1000);
    let diameter = 400.0 * 3.0_f64.sqrt();
    let mean: f64 = (0..n)
        .map(|i| {
            f64::from(
                ((sim.x()[i] - ax[i]).powi(2)
                    + (sim.y()[i] - ay[i]).powi(2)
                    + (sim.z()[i] - az[i]).powi(2))
                .sqrt(),
            )
        })
        .sum::<f64>()
        / n as f64;
    assert!(
        mean <= 0.02 * diameter,
        "mean deviation {mean}, diameter {diameter}"
    );
}

#[test]
fn octree_with_theta_zero_matches_the_exact_forces() {
    let (g, _) = groups(8);
    let params = ForceParams {
        theta: 0.0,
        ..ForceParams::default_3d()
    };
    let mut bh = Simulation3::new(&g, params, 3);
    let mut exact = Simulation3::new(&g, params, 3);
    bh.step(50);
    exact.step_exact_for_tests(50);
    for i in 0..g.n() {
        assert!(
            (bh.x()[i] - exact.x()[i]).abs() < 1e-2,
            "x {i}: {} vs {}",
            bh.x()[i],
            exact.x()[i]
        );
        assert!((bh.z()[i] - exact.z()[i]).abs() < 1e-2, "z {i}");
    }
}

#[test]
fn barnes_hut_approximates_the_exact_layout() {
    let (g, _) = groups(10);
    let mut bh = Simulation3::new(&g, ForceParams::default_3d(), 3);
    let mut exact = Simulation3::new(&g, ForceParams::default_3d(), 3);
    bh.step(300);
    exact.step_exact_for_tests(300);
    // Same overall size within 10 %.
    let spread = |s: &Simulation3| {
        (0..g.n())
            .map(|i| f64::from(s.x()[i].hypot(s.y()[i]).hypot(s.z()[i])))
            .sum::<f64>()
    };
    let (a, b) = (spread(&bh), spread(&exact));
    assert!((a - b).abs() < 0.1 * b, "{a} vs {b}");
}

#[test]
fn a_linked_pair_settles_at_the_link_distance() {
    let g = graph(2, &[(0, 1, 1.0)]);
    let params = ForceParams {
        charge: 0.0,
        center: 0.0,
        ..ForceParams::default_3d()
    };
    let mut sim = Simulation3::new(&g, params, 1);
    sim.step(1000);
    assert!(
        (dist(&sim, 0, 1) - params.link_distance).abs() < 0.5,
        "{}",
        dist(&sim, 0, 1)
    );
}

#[test]
fn a_pinned_node_stays_and_collision_keeps_nodes_apart() {
    let g = graph(20, &[]);
    let params = ForceParams {
        charge: 0.0,
        center: 0.5,
        ..ForceParams::default_3d()
    };
    let mut sim = Simulation3::new(&g, params, 1);
    sim.set_collide(5.0);
    sim.pin(0, 3.0, 4.0, 5.0);
    sim.step(1000);
    assert_eq!((sim.x()[0], sim.y()[0], sim.z()[0]), (3.0, 4.0, 5.0));
    let mut m = f32::INFINITY;
    for i in 0..20 {
        for j in (i + 1)..20 {
            m = m.min(dist(&sim, i, j));
        }
    }
    assert!(m > 2.0 * 5.0 * 0.8, "min distance {m}");
    sim.unpin(0);
    sim.reheat(0.5);
    sim.step(10);
    assert!(!sim.is_stable());
}

#[test]
fn rejects_inputs_of_the_wrong_length_and_handles_tiny_graphs() {
    let mut s = Simulation3::new(&graph(3, &[(0, 1, 1.0)]), ForceParams::default_3d(), 1);
    assert!(s.set_positions(&[1.0], &[1.0], &[1.0]).is_err());
    assert!(s.set_anchors(&[1.0; 3], &[1.0; 3], &[1.0; 2]).is_err());
    assert!(s.set_groups(&[0, 1]).is_err());
    s.set_positions(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &[7.0, 8.0, 9.0])
        .unwrap();
    assert_eq!(s.z(), &[7.0, 8.0, 9.0]);
    let mut empty = Simulation3::new(&graph(0, &[]), ForceParams::default_3d(), 1);
    empty.step(10);
    let mut one = Simulation3::new(&graph(1, &[]), ForceParams::default_3d(), 1);
    one.step(10);
    assert!(one.x()[0].is_finite());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn never_produces_nan_or_infinity(n in 1usize..40, pairs in proptest::collection::vec((0u32..40, 0u32..40), 0..80), seed: u32, collide in 0.0f32..5.0) {
        let pairs: Vec<(u32, u32, f32)> = pairs.into_iter().filter(|&(a, b)| (a as usize) < n && (b as usize) < n).map(|(a, b)| (a, b, 1.0)).collect();
        let g = graph(n, &pairs);
        let mut sim = Simulation3::new(&g, ForceParams::default_3d(), seed);
        // Coincident nodes.
        sim.set_positions(&vec![1.0; n], &vec![1.0; n], &vec![1.0; n]).unwrap();
        sim.set_collide(collide);
        sim.step(100);
        prop_assert!(sim.x().iter().chain(sim.y()).chain(sim.z()).all(|v| v.is_finite()));
    }
}
