//! Native results recorded in tests/fixtures/native-results.json, which the loader tests compare
//! bit for bit with engine.wasm (npm/tests/communities.test.ts). Regenerate the file with
//! `UPDATE_FIXTURES=1 cargo test --test native_results` after an intended change of results.
#![allow(missing_docs, clippy::too_many_lines)]

mod common;

use common::{fixture, karate, lfr, reference, u32s};
use semantic_atlas_engine::consensus::{ConsensusOptions, consensus, hierarchy};
use semantic_atlas_engine::leiden::{LeidenOptions, Objective, leiden};
use semantic_atlas_engine::quality::{
    AmiNormalization, adjusted_mutual_information, adjusted_rand_index,
};
use serde_json::{Value, json};

fn results() -> Value {
    let (k, factions) = karate(false);
    let (kw, _) = karate(true);
    let (g, truth) = lfr("lfr-mu0.50.txt.gz");
    let (hard, _) = lfr("lfr-nominal-mu0.5.txt.gz");
    let mut cases = Vec::new();
    for (name, graph, o) in [
        ("karate seed 0", &k, LeidenOptions::default()),
        (
            "karate seed 5 gamma 0.5",
            &k,
            LeidenOptions {
                seed: 5,
                resolution: 0.5,
                ..LeidenOptions::default()
            },
        ),
        (
            "weighted karate cpm",
            &kw,
            LeidenOptions {
                objective: Objective::Cpm,
                resolution: 0.8,
                seed: 3,
                ..LeidenOptions::default()
            },
        ),
        (
            "lfr 0.5 seed 7",
            &g,
            LeidenOptions {
                seed: 7,
                ..LeidenOptions::default()
            },
        ),
        (
            "hard lfr seed 2 theta 0.5",
            &hard,
            LeidenOptions {
                seed: 2,
                theta: 0.5,
                ..LeidenOptions::default()
            },
        ),
        (
            "hard lfr min size 40",
            &hard,
            LeidenOptions {
                seed: 4,
                min_size: 40,
                ..LeidenOptions::default()
            },
        ),
    ] {
        let c = leiden(graph, &o, None, None).unwrap();
        cases.push(json!({"name": name, "membership": c.membership, "quality": c.quality, "iterations": c.iterations}));
    }
    let optimum = u32s(&reference()["karate"]["partitions"]["optimum4"]);
    let warm = leiden(
        &k,
        &LeidenOptions {
            seed: 1,
            ..LeidenOptions::default()
        },
        Some(&optimum[..30]),
        None,
    )
    .unwrap();
    let c = consensus(
        &hard,
        &ConsensusOptions {
            leiden: LeidenOptions {
                seed: 9,
                ..LeidenOptions::default()
            },
            runs: 10,
        },
    )
    .unwrap();
    let h = hierarchy(
        &k,
        &[0.5, 1.0, 2.0],
        &ConsensusOptions {
            runs: 5,
            ..ConsensusOptions::default()
        },
    )
    .unwrap();
    let lfr_leiden = leiden(&g, &LeidenOptions::default(), None, None).unwrap();
    json!({
        "leiden": cases,
        "warm": {"membership": warm.membership, "quality": warm.quality},
        "consensus": {
            "membership": c.communities.membership,
            "quality": c.communities.quality,
            "clusterStability": c.cluster_stability,
            "nodeStability": c.node_stability,
        },
        "hierarchy": h.iter().map(|l| json!({
            "membership": l.consensus.communities.membership,
            "quality": l.consensus.communities.quality,
            "clusterStability": l.consensus.cluster_stability,
            "parent": l.parent,
            "parentOverlap": l.parent_overlap,
        })).collect::<Vec<_>>(),
        "agreement": {
            "ariKarate": adjusted_rand_index(&factions, &optimum).unwrap(),
            "amiKarate": adjusted_mutual_information(&factions, &optimum, AmiNormalization::Arithmetic).unwrap(),
            "ariLfr": adjusted_rand_index(&lfr_leiden.membership, &truth).unwrap(),
            "amiLfrMax": adjusted_mutual_information(&lfr_leiden.membership, &truth, AmiNormalization::Max).unwrap(),
        },
    })
}

#[test]
fn native_results_match_the_recorded_fixture() {
    let path = fixture("native-results.json");
    let got = results();
    if std::env::var_os("UPDATE_FIXTURES").is_some() {
        std::fs::write(&path, format!("{}\n", serde_json::to_string(&got).unwrap())).unwrap();
    }
    let recorded: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(
        got, recorded,
        "native results changed: rerun with UPDATE_FIXTURES=1 if intended"
    );
}
