//! Parity of the real models with the fp32 ONNX Runtime reference (spike S1), on the 30 fixed
//! inputs. Needs the files made by `node scripts/prepare-models.mjs` (in target/models, or in
//! `SEMANTIC_ATLAS_MODELS`); skipped with a message when they are absent, as in CI, and in debug
//! builds, where they take minutes (`cargo test --release --test real`, run by `just test-rust`).
#![allow(missing_docs)]

use semantic_atlas_embed::{Embedder, Linear, Options};
use serde_json::Value;
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/real")
}

fn models_dir() -> PathBuf {
    if cfg!(debug_assertions) {
        eprintln!(
            "skipping the real models in a debug build (run `cargo test --release --test real`)"
        );
        return PathBuf::from("/nonexistent");
    }
    std::env::var_os("SEMANTIC_ATLAS_MODELS").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/models"),
        PathBuf::from,
    )
}

fn read_json(path: PathBuf) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Minimum cosine over the inputs, and the id of the worst one.
fn min_cosine(model: &mut Embedder, key: &str) -> (f64, String) {
    let ids = read_json(fixtures().join(format!("ids-{key}.json")));
    let reference = read_json(fixtures().join(format!("{key}-fp32.json")));
    let mut worst = (f64::INFINITY, String::new());
    for item in ids["items"].as_array().unwrap() {
        let id = item["id"].as_str().unwrap();
        let tokens: Vec<u32> = item["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let r = reference["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == id)
            .unwrap();
        let v = model.embed(&tokens).unwrap();
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (a, b) in v.iter().zip(r["embedding"].as_array().unwrap()) {
            let (a, b) = (f64::from(*a), b.as_f64().unwrap());
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let c = dot / (na * nb).sqrt();
        if c < worst.0 {
            worst = (c, id.to_owned());
        }
    }
    worst
}

fn check(key: &str) {
    let dir = models_dir().join(key);
    let gguf = dir.join("model-q8_0.gguf");
    if !gguf.exists() {
        eprintln!(
            "skipping {key}: {} is absent (run `node scripts/prepare-models.mjs`)",
            gguf.display()
        );
        return;
    }
    for (linear, q8_attention, bound) in [
        (Linear::Q8, true, 0.9995),
        (Linear::Q8, false, 0.9995),
        (Linear::F32, false, 0.9998),
    ] {
        let opts = Options {
            linear,
            q8_attention,
            ..Options::default()
        };
        let mut m = Embedder::load(std::fs::read(&gguf).unwrap(), "", &opts).unwrap();
        let (c, worst) = min_cosine(&mut m, key);
        eprintln!("{key} gguf {linear:?} q8 attention {q8_attention}: min cosine {c:.7} ({worst})");
        assert!(
            c >= bound,
            "{key} {linear:?} {q8_attention}: min cosine {c} ({worst})"
        );
    }
}

#[test]
fn e5_small_matches_the_reference() {
    check("e5-small");
}

#[test]
fn granite_r2_matches_the_reference() {
    check("granite-r2");
}

#[test]
fn f32_safetensors_are_exact() {
    for key in ["e5-small", "granite-r2"] {
        let dir = models_dir().join(key);
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping {key}: no model.safetensors in {}", dir.display());
            continue;
        }
        let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let opts = Options {
            linear: Linear::F32,
            q8_attention: false,
            quantize: false,
            ..Options::default()
        };
        let mut m = Embedder::load(
            std::fs::read(dir.join("model.safetensors")).unwrap(),
            &config,
            &opts,
        )
        .unwrap();
        let (c, worst) = min_cosine(&mut m, key);
        eprintln!("{key} safetensors f32: min cosine {c:.9} ({worst})");
        assert!(c >= 0.99999, "{key}: min cosine {c} ({worst})");
    }
}
