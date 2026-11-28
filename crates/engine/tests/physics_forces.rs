//! Tests of the forces added for the free physics view: weighted springs, cluster cohesion,
//! semantic anchoring, collision and starting positions (spec, section 8.4).
#![allow(
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    missing_docs
)]

use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::physics::{ForceParams, Simulation};
use semantic_atlas_engine::rng::Rng;

fn graph(n: usize, pairs: &[(u32, u32, f32)]) -> Csr {
    let r: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    let c: Vec<u32> = pairs.iter().map(|p| p.1).collect();
    let v: Vec<f32> = pairs.iter().map(|p| p.2).collect();
    Csr::from_triplets(n, &r, &c, &v).unwrap().symmetrize()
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

/// Mean distance between nodes of the same group, divided by the mean between different groups.
fn intra_over_inter(sim: &Simulation, group: &[u32]) -> f64 {
    let (x, y) = (sim.x(), sim.y());
    let (mut intra, mut ni, mut inter, mut ne) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..group.len() {
        for j in (i + 1)..group.len() {
            let d = f64::from(((x[i] - x[j]).powi(2) + (y[i] - y[j]).powi(2)).sqrt());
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

fn settle(sim: &mut Simulation) {
    sim.step(1000);
}

#[test]
fn cohesion_pulls_the_groups_together() {
    let (g, group) = groups(3);
    let mut loose = Simulation::new(&g, ForceParams::default(), 1);
    settle(&mut loose);
    let mut tight = Simulation::new(&g, ForceParams::default(), 1);
    tight.set_groups(&group).unwrap();
    tight.set_cohesion(1.0);
    settle(&mut tight);
    let (a, b) = (
        intra_over_inter(&loose, &group),
        intra_over_inter(&tight, &group),
    );
    // Spec: the intra / inter ratio drops by at least 30 % from cohesion 0 to 1.
    assert!(b < 0.7 * a, "ratio {a} -> {b}");
}

#[test]
fn anchoring_at_one_keeps_the_nodes_at_their_projection() {
    let (g, _) = groups(4);
    let n = g.n();
    // Anchors: a spread-out map, about the size the layout would take.
    let mut rng = Rng::new(9);
    let ax: Vec<f32> = (0..n)
        .map(|_| (rng.next_f64() as f32 - 0.5) * 400.0)
        .collect();
    let ay: Vec<f32> = (0..n)
        .map(|_| (rng.next_f64() as f32 - 0.5) * 400.0)
        .collect();
    let mut sim = Simulation::new(&g, ForceParams::default(), 1);
    sim.set_positions(&ax, &ay).unwrap();
    sim.set_anchors(&ax, &ay).unwrap();
    sim.set_anchor(1.0);
    settle(&mut sim);
    let diameter = 400.0 * 2.0_f64.sqrt();
    let mean: f64 = (0..n)
        .map(|i| f64::from(((sim.x()[i] - ax[i]).powi(2) + (sim.y()[i] - ay[i]).powi(2)).sqrt()))
        .sum::<f64>()
        / n as f64;
    // Spec: mean deviation from the projection at most 2 % of its diameter.
    assert!(
        mean <= 0.02 * diameter,
        "mean deviation {mean}, diameter {diameter}"
    );

    // At 0, the physics alone moves the nodes far from the anchors.
    let mut free = Simulation::new(&g, ForceParams::default(), 1);
    free.set_positions(&ax, &ay).unwrap();
    free.set_anchors(&ax, &ay).unwrap();
    free.set_anchor(0.0);
    settle(&mut free);
    let moved: f64 = (0..n)
        .map(|i| f64::from(((free.x()[i] - ax[i]).powi(2) + (free.y()[i] - ay[i]).powi(2)).sqrt()))
        .sum::<f64>()
        / n as f64;
    assert!(moved > 5.0 * mean);
}

#[test]
fn starts_from_the_given_positions() {
    let g = graph(3, &[(0, 1, 1.0)]);
    let mut sim = Simulation::new(&g, ForceParams::default(), 1);
    sim.set_positions(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
        .unwrap();
    assert_eq!(sim.x(), &[1.0, 2.0, 3.0]);
    assert_eq!(sim.y(), &[4.0, 5.0, 6.0]);
    assert!(sim.set_positions(&[1.0], &[1.0]).is_err());
    assert!(sim.set_groups(&[0, 1]).is_err());
}

#[test]
fn collision_keeps_nodes_apart() {
    // Twenty unlinked nodes, no repulsion, pulled to the centre: they would pile up.
    let g = graph(20, &[]);
    let params = ForceParams {
        charge: 0.0,
        center: 0.5,
        ..ForceParams::default()
    };
    let mut piled = Simulation::new(&g, params, 1);
    settle(&mut piled);
    let mut apart = Simulation::new(&g, params, 1);
    apart.set_collide(5.0);
    settle(&mut apart);
    let min_dist = |s: &Simulation| {
        let mut m = f32::INFINITY;
        for i in 0..20 {
            for j in (i + 1)..20 {
                m = m.min(((s.x()[i] - s.x()[j]).powi(2) + (s.y()[i] - s.y()[j]).powi(2)).sqrt());
            }
        }
        m
    };
    assert!(min_dist(&piled) < 2.0);
    assert!(
        min_dist(&apart) > 2.0 * 5.0 * 0.8,
        "min distance {}",
        min_dist(&apart)
    );
}

#[test]
fn heavier_links_pull_harder() {
    // A star: node 0 linked to 1 (weight 1) and 2 (weight 0.1), the leaves repelling.
    let g = graph(3, &[(0, 1, 1.0), (0, 2, 0.1)]);
    let params = ForceParams {
        link_distance: 10.0,
        ..ForceParams::default()
    };
    let mut sim = Simulation::with_weights(&g, params, 1);
    sim.step(1000);
    let d = |i: usize, j: usize| {
        ((sim.x()[i] - sim.x()[j]).powi(2) + (sim.y()[i] - sim.y()[j]).powi(2)).sqrt()
    };
    assert!(d(0, 1) < d(0, 2), "{} vs {}", d(0, 1), d(0, 2));
}

#[test]
fn the_energy_still_decreases_and_stops_with_every_force() {
    let (g, group) = groups(5);
    let n = g.n();
    let mut sim = Simulation::with_weights(&g, ForceParams::default(), 2);
    sim.set_groups(&group).unwrap();
    sim.set_cohesion(0.5);
    let anchors: Vec<f32> = (0..n).map(|i| (i as f32 * 7.0) % 200.0 - 100.0).collect();
    sim.set_anchors(&anchors, &anchors.iter().rev().copied().collect::<Vec<_>>())
        .unwrap();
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
    // Spec: energy decreasing on at least 95 % of the ticks once alpha < 0.3.
    assert!(
        f64::from(down) >= 0.95 * f64::from(cool),
        "{down} of {cool}"
    );
}

#[test]
fn every_force_is_deterministic() {
    let (g, group) = groups(6);
    let run = || {
        let mut s = Simulation::with_weights(&g, ForceParams::default(), 3);
        s.set_groups(&group).unwrap();
        s.set_cohesion(0.7);
        s.set_collide(2.0);
        s.step(300);
        (s.x().to_vec(), s.y().to_vec())
    };
    assert_eq!(run(), run());
}
