//! Native force simulations (2D and 3D, every force on) saved in
//! `tests/fixtures/physics-native.json`. The loader tests (npm/tests/simulation.test.ts) check
//! that engine.wasm gives the same bits.
//!
//! The test fails when the native results change; regenerate the file with
//! `SA_UPDATE_FIXTURES=1 cargo test -p semantic-atlas-engine --test physics_reference`.
#![allow(missing_docs, clippy::cast_precision_loss)]

use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::physics::{ForceParams, Simulation};
use semantic_atlas_engine::physics3d::Simulation3;
use semantic_atlas_engine::rng::Rng;
use serde_json::json;

const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/physics-native.json"
);

#[test]
fn native_simulations_are_stable() {
    let n = 60usize;
    let mut rng = Rng::new(17);
    let (mut rows, mut cols, mut vals) = (vec![], vec![], vec![]);
    for i in 0..n {
        for j in (i + 1)..n {
            let p = if i % 3 == j % 3 { 0.12 } else { 0.02 };
            if rng.next_f64() < p {
                rows.push(i as u32);
                cols.push(j as u32);
                vals.push(0.5 + (rng.next_f64() as f32) * 0.5);
            }
        }
    }
    let g = Csr::from_triplets(n, &rows, &cols, &vals)
        .unwrap()
        .symmetrize();
    let groups: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
    let ax: Vec<f32> = (0..n).map(|i| ((i * 37) % 100) as f32 - 50.0).collect();
    let ay: Vec<f32> = (0..n).map(|i| ((i * 53) % 100) as f32 - 50.0).collect();
    let az: Vec<f32> = (0..n).map(|i| ((i * 71) % 100) as f32 - 50.0).collect();

    let mut two = Simulation::with_weights(&g, ForceParams::default(), 5);
    two.set_groups(&groups).unwrap();
    two.set_cohesion(0.4);
    two.set_anchors(&ax, &ay).unwrap();
    two.set_anchor(0.3);
    two.set_collide(2.0);
    two.step(120);

    let mut three = Simulation3::with_weights(&g, ForceParams::default_3d(), 5);
    three.set_groups(&groups).unwrap();
    three.set_cohesion(0.4);
    three.set_anchors(&ax, &ay, &az).unwrap();
    three.set_anchor(0.3);
    three.set_collide(2.0);
    three.step(120);

    let got = json!({
        "inputs": { "n": n, "rows": rows, "cols": cols, "vals": vals, "groups": groups, "ax": ax, "ay": ay, "az": az, "seed": 5, "ticks": 120,
                    "cohesion": 0.4, "anchor": 0.3, "collide": 2.0 },
        "two": { "x": two.x(), "y": two.y(), "alpha": two.alpha() },
        "three": { "x": three.x(), "y": three.y(), "z": three.z(), "alpha": three.alpha() },
    });
    let text = serde_json::to_string(&got).unwrap() + "\n";
    if std::env::var_os("SA_UPDATE_FIXTURES").is_some() {
        std::fs::write(PATH, &text).unwrap();
    }
    let expected = std::fs::read_to_string(PATH).expect("run with SA_UPDATE_FIXTURES=1 once");
    assert!(
        text == expected,
        "native results changed: regenerate {PATH}"
    );
}
