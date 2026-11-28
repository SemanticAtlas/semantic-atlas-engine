//! Sentence-embedding inference: BERT and ModernBERT encoders, and Qwen3 embedding decoders, on candle, with Q8_0 weights and
//! a fast Q8_0 x Q8 matrix product for WebAssembly `simd128` ([`kernel`]).
//!
//! Tokenization is done by the caller (the token ids include the special tokens, and the
//! caller adds any task prefix such as `"query: "`). [`Embedder::embed`] returns the pooled,
//! L2-normalised vector of one sequence.
//!
//! ```no_run
//! use semantic_atlas_embed::{Embedder, Options};
//! let bytes = std::fs::read("model-q8_0.gguf").unwrap();
//! let mut model = Embedder::load(bytes, "", &Options::default()).unwrap();
//! let v = model.embed(&[0, 1234, 2]).unwrap();
//! assert_eq!(v.len(), model.dims());
//! ```

// Numeric code: short mathematical names (x, w, q, k, v, d), explicitly inlined SIMD helpers,
// index loops over vector lanes, and format names such as Q8_0 in the documentation.
#![allow(
    clippy::doc_markdown,
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::chunks_exact_to_as_chunks,
    clippy::too_many_arguments
)]

mod bert;
pub mod gguf;
pub mod kernel;
mod modernbert;
mod nn;
pub mod ops;
pub mod par;
pub mod q8;
mod qwen3;
mod weights;

pub use weights::{Format, decode_f32};

use serde::{Deserialize, Serialize};
use weights::Weights;

/// Error of this crate: a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    /// An error with this message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<candle_core::Error> for Error {
    fn from(e: candle_core::Error) -> Self {
        Self(e.to_string())
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self(e.to_string())
    }
}

/// Result of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// How the token vectors become one sentence vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pooling {
    /// First token (`[CLS]`).
    Cls,
    /// Mean over all tokens.
    Mean,
    /// Last token (decoder embedding models such as Qwen3).
    Last,
}

impl Pooling {
    /// `"cls"` or `"mean"`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Pooling::Cls => "cls",
            Pooling::Mean => "mean",
            Pooling::Last => "last",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "cls" => Some(Pooling::Cls),
            "mean" => Some(Pooling::Mean),
            "last" => Some(Pooling::Last),
            _ => None,
        }
    }
}

/// How the matrix products of the linear layers are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Linear {
    /// Q8_0 weights times activations quantized to 8 bits ([`kernel`]): fastest, least memory.
    #[default]
    Q8,
    /// `f32` weights (Q8_0 weights are dequantized at load) and `f32` products.
    F32,
}

/// Loading options.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct Options {
    /// Pooling; by default the one recorded in the GGUF file, else `mean` for BERT and `cls`
    /// for ModernBERT.
    pub pooling: Option<Pooling>,
    /// Products of the linear layers.
    pub linear: Linear,
    /// Products of attention (`QK^T` and `PV`) in 8 bits for sequences of 64 tokens or more
    /// (layers without sliding window); otherwise in `f32`.
    pub q8_attention: bool,
    /// safetensors only: store the matrices in Q8_0 while loading (as the converter does).
    /// Required by [`Linear::Q8`]. GGUF files are used as they are.
    pub quantize: bool,
    /// Longest accepted sequence, capped by the model's positions.
    pub max_tokens: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            pooling: None,
            linear: Linear::Q8,
            q8_attention: true,
            quantize: true,
            max_tokens: 512,
        }
    }
}

/// Description of a loaded model.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Info {
    /// `bert`, `modernbert` or `qwen3`.
    pub model_type: String,
    /// Size of the vectors.
    pub dims: usize,
    /// Longest accepted sequence.
    pub max_tokens: usize,
    /// Number of layers.
    pub layers: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Pooling.
    pub pooling: Pooling,
    /// Products of the linear layers.
    pub linear: Linear,
    /// Whether attention products run in 8 bits for long sequences.
    pub q8_attention: bool,
    /// `gguf` or `safetensors`.
    pub format: String,
    /// Bytes held by the weights.
    pub weight_bytes: usize,
    /// Source repository, from the GGUF metadata.
    pub source_repo: Option<String>,
    /// Source revision, from the GGUF metadata.
    pub source_revision: Option<String>,
    /// SHA-256 of the source file, from the GGUF metadata.
    pub source_sha256: Option<String>,
}

/// An embedding with its truncation report.
#[derive(Clone, Debug, PartialEq)]
pub struct Embedding {
    /// Pooled, L2-normalised vector.
    pub vector: Vec<f32>,
    /// Number of ids given.
    pub input_tokens: usize,
    /// Number of ids used.
    pub used_tokens: usize,
    /// Whether ids were dropped.
    pub truncated: bool,
}

/// Keeps the first `max - 1` ids and the last one (the final special token), as tokenizers do.
#[must_use]
pub fn truncate(ids: &[u32], max: usize) -> Vec<u32> {
    if ids.len() <= max || max == 0 {
        return ids[..ids.len().min(max)].to_vec();
    }
    let mut out = ids[..max - 1].to_vec();
    out.push(ids[ids.len() - 1]);
    out
}

enum Model {
    Bert(bert::Bert),
    ModernBert(modernbert::ModernBert),
    Qwen3(qwen3::Qwen3),
}

/// A loaded encoder.
pub struct Embedder {
    model: Model,
    store: weights::Store,
    scratch: kernel::Scratch,
    attention: ops::AttentionScratch,
    q8_attention: ops::Q8AttentionScratch,
    info: Info,
}

#[derive(Deserialize)]
struct ModelType {
    model_type: String,
}

fn json<T: for<'de> Deserialize<'de>>(s: &str) -> Result<T> {
    serde_json::from_str(s).map_err(|e| Error::new(format!("model configuration: {e}")))
}

impl Embedder {
    /// Loads a model from GGUF or safetensors bytes (detected from the content) and its
    /// `config.json`. With GGUF, an empty `config_json` takes the configuration stored in the file.
    ///
    /// # Errors
    /// If the bytes or the configuration are invalid or do not match, or the architecture is
    /// not supported.
    pub fn load<B: AsRef<[u8]> + 'static>(
        weights: B,
        config_json: &str,
        opts: &Options,
    ) -> Result<Self> {
        let mut w = Weights::load(Box::new(weights), opts.quantize, opts.linear == Linear::F32)?;
        if opts.linear == Linear::Q8 && w.format == Format::Safetensors && !opts.quantize {
            return Err(Error::new(
                "Q8 products need Q8_0 weights: use a GGUF file or set quantize",
            ));
        }
        // Official llama.cpp GGUF of a Qwen3 embedding model: configuration in the metadata.
        if config_json.trim().is_empty() && w.meta("general.architecture") == Some("qwen3") {
            let cfg = qwen3::Config::from_metadata(&w)?;
            let model = Model::Qwen3(qwen3::Qwen3::load(&mut w, cfg, opts.max_tokens)?);
            return Self::finish(w, model, "qwen3".into(), Pooling::Last, opts);
        }
        let config = if config_json.trim().is_empty() {
            w.meta("semantic_atlas.config")
                .ok_or_else(|| Error::new("no model configuration given or stored in the file"))?
                .to_owned()
        } else {
            config_json.to_owned()
        };
        let model_type = json::<ModelType>(&config)?.model_type;
        let (model, default_pooling) = match model_type.as_str() {
            "bert" => (
                Model::Bert(bert::Bert::load(&mut w, json(&config)?)?),
                Pooling::Mean,
            ),
            "modernbert" => (
                Model::ModernBert(modernbert::ModernBert::load(
                    &mut w,
                    json(&config)?,
                    opts.max_tokens,
                )?),
                Pooling::Cls,
            ),
            other => return Err(Error::new(format!("unsupported model_type {other}"))),
        };
        Self::finish(w, model, model_type, default_pooling, opts)
    }

    fn finish(
        w: Weights,
        model: Model,
        model_type: String,
        default_pooling: Pooling,
        opts: &Options,
    ) -> Result<Self> {
        let pooling = opts
            .pooling
            .or_else(|| w.meta("semantic_atlas.pooling").and_then(Pooling::parse))
            .unwrap_or(default_pooling);
        let (dims, layers, vocab_size, max_tokens) = match &model {
            Model::Bert(m) => (
                m.cfg.hidden_size,
                m.cfg.num_hidden_layers,
                m.vocab(),
                m.cfg.max_position_embeddings.min(opts.max_tokens),
            ),
            Model::ModernBert(m) => (
                m.cfg.hidden_size,
                m.cfg.num_hidden_layers,
                m.vocab(),
                m.max_len,
            ),
            Model::Qwen3(m) => (
                m.cfg.hidden_size,
                m.cfg.num_hidden_layers,
                m.vocab(),
                m.max_len,
            ),
        };
        if max_tokens == 0 {
            return Err(Error::new("max_tokens must be positive"));
        }
        let info = Info {
            model_type,
            dims,
            max_tokens,
            layers,
            vocab_size,
            pooling,
            linear: opts.linear,
            q8_attention: opts.q8_attention,
            format: match w.format {
                Format::Gguf => "gguf".into(),
                Format::Safetensors => "safetensors".into(),
            },
            weight_bytes: w.store_bytes() + w.dense_taken,
            source_repo: w.meta("semantic_atlas.source.repo").map(str::to_owned),
            source_revision: w.meta("semantic_atlas.source.revision").map(str::to_owned),
            source_sha256: w.meta("semantic_atlas.source.sha256").map(str::to_owned),
        };
        Ok(Self {
            model,
            store: w.store,
            scratch: kernel::Scratch::default(),
            attention: ops::AttentionScratch::default(),
            q8_attention: ops::Q8AttentionScratch::default(),
            info,
        })
    }

    /// Size of the vectors.
    #[must_use]
    pub fn dims(&self) -> usize {
        self.info.dims
    }

    /// Longest accepted sequence.
    #[must_use]
    pub fn max_tokens(&self) -> usize {
        self.info.max_tokens
    }

    /// Pooling in use.
    #[must_use]
    pub fn pooling(&self) -> Pooling {
        self.info.pooling
    }

    /// Description of the model.
    #[must_use]
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Bytes held by the weights (Q8_0 store and dense tensors).
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.info.weight_bytes
    }

    /// Bytes held by reusable work buffers.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        self.scratch.capacity_bytes()
            + self.attention.capacity_bytes()
            + self.q8_attention.capacity_bytes()
    }

    /// Embeds one sequence of token ids (special tokens included).
    ///
    /// # Errors
    /// If `ids` is empty, longer than [`Embedder::max_tokens`], or holds an id outside the
    /// vocabulary. Use [`Embedder::embed_truncating`] to cut long inputs.
    pub fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            return Err(Error::new("no token ids"));
        }
        if ids.len() > self.info.max_tokens {
            return Err(Error::new(format!(
                "{} token ids, more than the {} this model accepts (truncate them)",
                ids.len(),
                self.info.max_tokens
            )));
        }
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= self.info.vocab_size) {
            return Err(Error::new(format!(
                "token id {bad} is outside the vocabulary ({})",
                self.info.vocab_size
            )));
        }
        let mut ctx = nn::Ctx {
            store: (*self.store).as_ref(),
            scratch: &mut self.scratch,
            attention: &mut self.attention,
            q8_attention: self.info.q8_attention.then_some(&mut self.q8_attention),
        };
        let hidden = match &self.model {
            Model::Bert(m) => m.forward(ids, &mut ctx)?,
            Model::ModernBert(m) => m.forward(ids, &mut ctx)?,
            Model::Qwen3(m) => m.forward(ids, &mut ctx)?,
        };
        Ok(nn::pool(&hidden, self.info.dims, self.info.pooling))
    }

    /// Embeds one sequence, truncating it to [`Embedder::max_tokens`] with [`truncate`], and
    /// reports whether it did.
    ///
    /// # Errors
    /// As [`Embedder::embed`], except for the length.
    pub fn embed_truncating(&mut self, ids: &[u32]) -> Result<Embedding> {
        let kept = truncate(ids, self.info.max_tokens);
        Ok(Embedding {
            vector: self.embed(&kept)?,
            input_tokens: ids.len(),
            used_tokens: kept.len(),
            truncated: kept.len() < ids.len(),
        })
    }
}
