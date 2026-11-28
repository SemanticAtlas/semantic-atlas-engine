//! The subset of GGUF used for embedding models: a deterministic writer, and a metadata reader.
//!
//! Files hold the tensors under their Hugging Face names, in Q8_0 or F32, and the metadata keys
//! below. Tensors are read with candle's GGUF reader (see `weights`).
//!
//! | key | value |
//! |---|---|
//! | `general.architecture` | `semantic-atlas-embed` |
//! | `semantic_atlas.format_version` | `1` (u32) |
//! | `semantic_atlas.model_type` | `bert` or `modernbert` |
//! | `semantic_atlas.config` | the model's `config.json`, verbatim |
//! | `semantic_atlas.pooling` | `cls` or `mean` (optional) |
//! | `semantic_atlas.source.repo`, `.revision`, `.file` | where the weights come from |
//! | `semantic_atlas.source.sha256`, `.size` | SHA-256 (hex) and size of the source file |
//! | `semantic_atlas.converter` | name and version of the tool |

use crate::Result;
use std::io::Write;

/// Architecture name written in `general.architecture`.
pub const ARCHITECTURE: &str = "semantic-atlas-embed";
/// Data alignment (the GGUF default).
pub const ALIGNMENT: usize = 32;

/// GGML tensor types written by [`write`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorType {
    /// 32-bit floats.
    F32,
    /// Q8_0 blocks (see [`crate::q8`]).
    Q8_0,
}

impl TensorType {
    fn code(self) -> u32 {
        match self {
            TensorType::F32 => 0,
            TensorType::Q8_0 => 8,
        }
    }
}

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// UTF-8 string.
    Str(String),
    /// Unsigned 32-bit integer.
    U32(u32),
    /// Unsigned 64-bit integer.
    U64(u64),
}

/// A tensor to write: `dims` in row-major order (rows first), `data` already encoded.
pub struct Tensor<'a> {
    /// Name.
    pub name: &'a str,
    /// Element type.
    pub kind: TensorType,
    /// Shape, outermost dimension first.
    pub dims: &'a [usize],
    /// Encoded bytes.
    pub data: &'a [u8],
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn pad(out: &mut Vec<u8>) {
    out.resize(out.len().div_ceil(ALIGNMENT) * ALIGNMENT, 0);
}

/// Writes a GGUF version 3 file. The bytes depend only on the arguments, in their order.
///
/// # Errors
/// If writing fails.
pub fn write(w: &mut impl Write, metadata: &[(&str, Value)], tensors: &[Tensor<'_>]) -> Result<()> {
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    h.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        string(&mut h, key);
        match value {
            Value::Str(s) => {
                h.extend_from_slice(&8u32.to_le_bytes());
                string(&mut h, s);
            }
            Value::U32(v) => {
                h.extend_from_slice(&4u32.to_le_bytes());
                h.extend_from_slice(&v.to_le_bytes());
            }
            Value::U64(v) => {
                h.extend_from_slice(&10u32.to_le_bytes());
                h.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let mut offset = 0usize;
    for t in tensors {
        string(&mut h, t.name);
        h.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in t.dims.iter().rev() {
            h.extend_from_slice(&(d as u64).to_le_bytes());
        }
        h.extend_from_slice(&t.kind.code().to_le_bytes());
        h.extend_from_slice(&(offset as u64).to_le_bytes());
        offset += t.data.len().div_ceil(ALIGNMENT) * ALIGNMENT;
    }
    pad(&mut h);
    w.write_all(&h)?;
    for t in tensors {
        w.write_all(t.data)?;
        let padding = t.data.len().div_ceil(ALIGNMENT) * ALIGNMENT - t.data.len();
        w.write_all(&[0u8; ALIGNMENT][..padding])?;
    }
    Ok(())
}

/// Metadata of a GGUF file as `(key, value)` strings, in key order (numbers in decimal; arrays
/// and other types are summarised).
///
/// # Errors
/// If the bytes are not a GGUF file.
pub fn metadata(bytes: &[u8]) -> Result<Vec<(String, String)>> {
    let content =
        candle_core::quantized::gguf_file::Content::read(&mut std::io::Cursor::new(bytes))?;
    Ok(metadata_of(&content))
}

pub(crate) fn metadata_of(
    content: &candle_core::quantized::gguf_file::Content,
) -> Vec<(String, String)> {
    use candle_core::quantized::gguf_file::Value as V;
    let mut out: Vec<(String, String)> = content
        .metadata
        .iter()
        .map(|(k, v)| {
            let s = match v {
                V::String(s) => s.clone(),
                V::U8(x) => x.to_string(),
                V::I8(x) => x.to_string(),
                V::U16(x) => x.to_string(),
                V::I16(x) => x.to_string(),
                V::U32(x) => x.to_string(),
                V::I32(x) => x.to_string(),
                V::U64(x) => x.to_string(),
                V::I64(x) => x.to_string(),
                V::F32(x) => x.to_string(),
                V::F64(x) => x.to_string(),
                V::Bool(x) => x.to_string(),
                V::Array(a) => format!("[{} values]", a.len()),
            };
            (k.clone(), s)
        })
        .collect();
    out.sort();
    out
}

/// Whether a weight is stored in Q8_0 (by the converter and when quantizing at load): every 2-D
/// `.weight` whose rows are a multiple of 32 values, except the small position and token-type
/// embeddings. Everything else stays in `f32`.
#[must_use]
pub fn should_quantize(name: &str, dims: &[usize]) -> bool {
    dims.len() == 2
        && name.ends_with(".weight")
        && dims[1] > 0
        && dims[1].is_multiple_of(crate::q8::BLOCK)
        && !name.contains("position_embeddings")
        && !name.contains("token_type_embeddings")
}
