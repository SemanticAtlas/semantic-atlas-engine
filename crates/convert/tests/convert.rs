//! safetensors -> GGUF `Q8_0` conversion: deterministic, records its source, and loads as the same
//! model as quantizing at load time.
#![allow(clippy::float_cmp, missing_docs)]

use semantic_atlas_convert::{Source, convert_safetensors, sha256_hex};
use semantic_atlas_embed::{Embedder, Linear, Options, Pooling, gguf};
use serde_json::Value;
use std::path::PathBuf;

const KEYS: [&str; 3] = ["tiny-bert", "tiny-modernbert", "tiny-modernbert-gelu"];

struct Fixture {
    weights: Vec<u8>,
    config: String,
    pooling: Pooling,
    cases: Vec<Vec<u32>>,
}

fn fixture(key: &str) -> Fixture {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../embed/tests/fixtures");
    let reference: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("reference.json")).unwrap())
            .unwrap();
    let m = &reference["models"][key];
    let dir = root.join(m["dir"].as_str().unwrap());
    Fixture {
        weights: std::fs::read(dir.join("model.safetensors")).unwrap(),
        config: std::fs::read_to_string(dir.join(m["config"].as_str().unwrap())).unwrap(),
        pooling: if m["pooling"] == "cls" {
            Pooling::Cls
        } else {
            Pooling::Mean
        },
        cases: m["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                c["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect()
            })
            .collect(),
    }
}

#[test]
fn gguf_conversion_gives_the_same_model_as_quantizing_at_load() {
    for key in KEYS {
        let f = fixture(key);
        let source = Source {
            repo: "test/tiny".into(),
            revision: "0".repeat(40),
            file: "model.safetensors".into(),
        };
        let file = convert_safetensors(&f.weights, &f.config, Some(f.pooling), &source).unwrap();
        assert_eq!(
            file,
            convert_safetensors(&f.weights, &f.config, Some(f.pooling), &source).unwrap()
        );
        for linear in [Linear::Q8, Linear::F32] {
            let opts = Options {
                linear,
                quantize: true,
                ..Options::default()
            };
            let mut from_st = Embedder::load(f.weights.clone(), &f.config, &opts).unwrap();
            // The configuration and the pooling are read from the file when not given.
            let mut from_gguf = Embedder::load(
                file.clone(),
                "",
                &Options {
                    linear,
                    ..Options::default()
                },
            )
            .unwrap();
            assert_eq!(from_gguf.pooling(), f.pooling);
            for ids in &f.cases {
                assert_eq!(
                    from_st.embed(ids).unwrap(),
                    from_gguf.embed(ids).unwrap(),
                    "{key}"
                );
            }
        }
    }
}

#[test]
fn gguf_records_its_source() {
    let f = fixture("tiny-bert");
    let source = Source {
        repo: "org/model".into(),
        revision: "abc123".into(),
        file: "model.safetensors".into(),
    };
    let file = convert_safetensors(&f.weights, &f.config, Some(Pooling::Mean), &source).unwrap();
    let meta = gguf::metadata(&file).unwrap();
    let get = |k: &str| meta.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    assert_eq!(
        get("semantic_atlas.source.repo").as_deref(),
        Some("org/model")
    );
    assert_eq!(
        get("semantic_atlas.source.revision").as_deref(),
        Some("abc123")
    );
    assert_eq!(
        get("semantic_atlas.source.file").as_deref(),
        Some("model.safetensors")
    );
    let sha = get("semantic_atlas.source.sha256").unwrap();
    assert_eq!(sha.len(), 64);
    assert_eq!(sha, sha256_hex(&f.weights));
    assert_eq!(get("semantic_atlas.pooling").as_deref(), Some("mean"));
    assert_eq!(get("semantic_atlas.model_type").as_deref(), Some("bert"));
    let e = Embedder::load(file, "", &Options::default()).unwrap();
    assert_eq!(e.info().source_revision.as_deref(), Some("abc123"));
}
