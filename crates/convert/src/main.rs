//! `semantic-atlas-convert`: safetensors encoder -> GGUF with `Q8_0` weights.
//!
//! ```text
//! semantic-atlas-convert <model.safetensors> <config.json> <out.gguf>
//!     [--repo <org/name>] [--revision <commit>] [--pooling cls|mean] [--expect-sha256 <hex>]
//! ```
//! The output is deterministic. `--expect-sha256` refuses an input with another hash.

use semantic_atlas_convert::{Source, convert_safetensors, sha256_hex};
use semantic_atlas_embed::Pooling;
use std::process::ExitCode;

const USAGE: &str = "usage: semantic-atlas-convert <model.safetensors> <config.json> <out.gguf> \
[--repo <org/name>] [--revision <commit>] [--pooling cls|mean] [--expect-sha256 <hex>]";

fn run(args: &[String]) -> Result<String, String> {
    let mut positional = Vec::new();
    let mut source = Source::default();
    let mut pooling = None;
    let mut expect = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value\n{USAGE}"))
        };
        match a.as_str() {
            "--repo" => source.repo = value()?,
            "--revision" => source.revision = value()?,
            "--pooling" => {
                pooling = Some(match value()?.as_str() {
                    "cls" => Pooling::Cls,
                    "mean" => Pooling::Mean,
                    other => return Err(format!("unknown pooling {other}")),
                });
            }
            "--expect-sha256" => expect = Some(value()?.to_lowercase()),
            "-h" | "--help" => return Err(USAGE.into()),
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n{USAGE}")),
            _ => positional.push(a.clone()),
        }
    }
    let [input, config, output] = positional.as_slice() else {
        return Err(USAGE.into());
    };
    let bytes = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let sha = sha256_hex(&bytes);
    if let Some(expected) = expect
        && expected != sha
    {
        return Err(format!("{input}: SHA-256 {sha}, expected {expected}"));
    }
    let config_json = std::fs::read_to_string(config).map_err(|e| format!("{config}: {e}"))?;
    source.file = std::path::Path::new(input)
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default();
    let gguf =
        convert_safetensors(&bytes, &config_json, pooling, &source).map_err(|e| e.to_string())?;
    std::fs::write(output, &gguf).map_err(|e| format!("{output}: {e}"))?;
    Ok(format!(
        "{output}: {} bytes, sha256 {} (source sha256 {sha})",
        gguf.len(),
        sha256_hex(&gguf)
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(msg) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}
