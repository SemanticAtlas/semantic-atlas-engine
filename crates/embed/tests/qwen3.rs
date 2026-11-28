//! Qwen3-Embedding-0.6B read from Qwen's official GGUF (Q8_0), against the `transformers`
//! float32 reference of the official safetensors (12 FR/EN inputs, a query with its instruction,
//! a 457-token text). Needs the GGUF file: `SEMANTIC_ATLAS_QWEN3_GGUF`, or the spike cache
//! `~/.cache/semantic-atlas-spikes/hf/qwen3-embedding-0.6b/`; skipped when it is absent, as in
//! CI, and in debug builds (`cargo test --release --test qwen3`). Spike S5.
#![allow(missing_docs, clippy::doc_markdown)]

use semantic_atlas_embed::{Embedder, Linear, Options, Pooling};
use serde_json::Value;
use std::path::PathBuf;

fn gguf() -> Option<PathBuf> {
    if cfg!(debug_assertions) {
        eprintln!("skipping Qwen3 in a debug build (run `cargo test --release --test qwen3`)");
        return None;
    }
    let path = std::env::var_os("SEMANTIC_ATLAS_QWEN3_GGUF").map_or_else(
        || {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                .join(".cache/semantic-atlas-spikes/hf/qwen3-embedding-0.6b/Qwen3-Embedding-0.6B-Q8_0.gguf")
        },
        PathBuf::from,
    );
    if path.exists() {
        Some(path)
    } else {
        eprintln!("skipping Qwen3: {} is absent", path.display());
        None
    }
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * y).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    dot / (na * nb)
}

#[test]
fn official_gguf_matches_the_transformers_reference() {
    let Some(path) = gguf() else { return };
    let reference: Value = serde_json::from_str(
        &std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3/reference.json"),
        )
        .unwrap(),
    )
    .unwrap();
    for linear in [Linear::Q8, Linear::F32] {
        let opts = Options {
            linear,
            ..Options::default()
        };
        let mut model = Embedder::load(std::fs::read(&path).unwrap(), "", &opts).unwrap();
        assert_eq!(model.info().model_type, "qwen3");
        assert_eq!(model.dims(), 1024);
        assert_eq!(model.pooling(), Pooling::Last);
        let mut worst = (f64::INFINITY, String::new());
        for item in reference["items"].as_array().unwrap() {
            let ids: Vec<u32> = item["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let want: Vec<f64> = item["embedding"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let got = model.embed(&ids).unwrap();
            let c = cosine(&got, &want);
            eprintln!(
                "{linear:?} {} ({} tokens): cosine {c:.5}",
                item["id"].as_str().unwrap(),
                ids.len()
            );
            if c < worst.0 {
                worst = (c, item["id"].as_str().unwrap().to_owned());
            }
        }
        assert!(
            worst.0 >= 0.99,
            "{linear:?}: cosine {:.4} on {}",
            worst.0,
            worst.1
        );
    }
}
