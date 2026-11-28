//! Embeds token ids read as JSON lines (`{"key": ..., "ids": [...]}`) from stdin and writes
//! `{"key": ..., "vector": [...], "tokens": n}` lines to stdout, with a model from a GGUF file.
//! One thread; run several processes to use more cores. Spike S5.
//!
//!   cargo run --release -p semantic-atlas-embed --example embed_jsonl -- model.gguf < in.jsonl > out.jsonl
#![allow(missing_docs, clippy::doc_markdown)]

use semantic_atlas_embed::{Embedder, Options};
use std::io::{BufRead, Write};
use std::time::Instant;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: embed_jsonl <model.gguf>");
    let t = Instant::now();
    let mut model = Embedder::load(
        std::fs::read(&path).expect("read the model"),
        "",
        &Options::default(),
    )
    .expect("load the model");
    eprintln!(
        "loaded {} in {:.2} s",
        model.info().model_type,
        t.elapsed().as_secs_f64()
    );
    let (mut tokens, t) = (0usize, Instant::now());
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("read stdin");
        if line.trim().is_empty() {
            continue;
        }
        let item: serde_json::Value = serde_json::from_str(&line).expect("JSON line");
        let ids: Vec<u32> = item["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect();
        let e = model.embed_truncating(&ids).expect("embed");
        tokens += e.used_tokens;
        let rounded: Vec<f64> = e
            .vector
            .iter()
            .map(|&x| (f64::from(x) * 1e6).round() / 1e6)
            .collect();
        writeln!(
            out,
            "{}",
            serde_json::json!({ "key": item["key"], "vector": rounded, "tokens": e.used_tokens })
        )
        .expect("write");
    }
    out.flush().expect("flush");
    let s = t.elapsed().as_secs_f64();
    eprintln!(
        "{tokens} tokens in {s:.1} s: {:.1} tok/s",
        tokens as f64 / s
    );
}
