//! Conversion of a Hugging Face safetensors encoder (F32, F16 or BF16) to GGUF: `Q8_0` for the
//! matrices chosen by [`gguf::should_quantize`], F32 for everything else. The output depends only
//! on the input bytes, the configuration and the [`Source`] given: tensors are written in name
//! order and no time or path is recorded. The SHA-256 of the input is stored in the metadata.

use semantic_atlas_embed::gguf::{self, Tensor, TensorType, Value, should_quantize};
use semantic_atlas_embed::{Error, Pooling, Result, decode_f32, q8};
use sha2::{Digest, Sha256};

/// Where the weights come from (recorded in the file).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Source {
    /// Repository, e.g. `intfloat/multilingual-e5-small`.
    pub repo: String,
    /// Pinned revision (commit hash).
    pub revision: String,
    /// File name inside the repository.
    pub file: String,
}

/// Lowercase hexadecimal SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// Name and version of this converter, as recorded in the files.
pub const CONVERTER: &str = concat!("semantic-atlas-convert ", env!("CARGO_PKG_VERSION"));

/// Converts safetensors bytes and the model's `config.json` to a GGUF file.
///
/// # Errors
/// If the safetensors bytes or the configuration cannot be read.
pub fn convert_safetensors(
    safetensors_bytes: &[u8],
    config_json: &str,
    pooling: Option<Pooling>,
    source: &Source,
) -> Result<Vec<u8>> {
    let config: serde_json::Value =
        serde_json::from_str(config_json).map_err(|e| Error::new(format!("config.json: {e}")))?;
    let model_type = config["model_type"]
        .as_str()
        .ok_or_else(|| Error::new("config.json has no model_type"))?
        .to_owned();
    let st = safetensors::SafeTensors::deserialize(safetensors_bytes)
        .map_err(|e| Error::new(format!("safetensors: {e}")))?;
    let mut names: Vec<String> = st.names().into_iter().map(str::to_owned).collect();
    names.sort();
    let mut encoded = Vec::new();
    for name in names {
        let view = st
            .tensor(&name)
            .map_err(|e| Error::new(format!("safetensors: {e}")))?;
        let Some(values) = decode_f32(view.dtype(), view.data()) else {
            continue; // integer buffers such as BERT's position_ids
        };
        let dims = view.shape().to_vec();
        let (kind, data) = if should_quantize(&name, &dims) {
            let mut out = Vec::with_capacity(q8::bytes_for(dims[0], dims[1]));
            for row in values.chunks_exact(dims[1]) {
                q8::quantize_row(row, &mut out);
            }
            (TensorType::Q8_0, out)
        } else {
            (
                TensorType::F32,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
        };
        encoded.push((name, kind, dims, data));
    }
    let mut metadata = vec![
        (
            "general.architecture",
            Value::Str(gguf::ARCHITECTURE.into()),
        ),
        ("general.alignment", Value::U32(gguf::ALIGNMENT as u32)),
        ("semantic_atlas.format_version", Value::U32(1)),
        ("semantic_atlas.model_type", Value::Str(model_type)),
    ];
    if let Some(p) = pooling {
        metadata.push(("semantic_atlas.pooling", Value::Str(p.as_str().into())));
    }
    metadata.extend([
        ("semantic_atlas.config", Value::Str(config_json.to_owned())),
        (
            "semantic_atlas.source.repo",
            Value::Str(source.repo.clone()),
        ),
        (
            "semantic_atlas.source.revision",
            Value::Str(source.revision.clone()),
        ),
        (
            "semantic_atlas.source.file",
            Value::Str(source.file.clone()),
        ),
        (
            "semantic_atlas.source.sha256",
            Value::Str(sha256_hex(safetensors_bytes)),
        ),
        (
            "semantic_atlas.source.size",
            Value::U64(safetensors_bytes.len() as u64),
        ),
        ("semantic_atlas.converter", Value::Str(CONVERTER.into())),
    ]);
    let tensors: Vec<Tensor<'_>> = encoded
        .iter()
        .map(|(name, kind, dims, data)| Tensor {
            name,
            kind: *kind,
            dims,
            data,
        })
        .collect();
    let mut out = Vec::new();
    gguf::write(&mut out, &metadata, &tensors)?;
    Ok(out)
}
