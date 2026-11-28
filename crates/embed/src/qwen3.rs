//! Qwen3 embedding models (e.g. Qwen3-Embedding-0.6B), read from the official llama.cpp GGUF
//! files as they are (tensor names `token_embd`, `blk.N.attn_q`, ...; configuration from the
//! `qwen3.*` metadata): a decoder with causal attention, grouped key and value heads, rotary
//! positions (`rotate_half`), RMS normalisation of the queries and keys per head, a SwiGLU MLP,
//! and the last token's hidden state as the sentence vector. The caller's token ids must end
//! with `<|endoftext|>` (the tokenizer adds it).

use crate::nn::{Ctx, Lin, Table};
use crate::ops::{self, RopeTable};
use crate::weights::Weights;
use crate::{Error, Result};

/// Configuration, from the GGUF metadata.
#[derive(Debug, Clone)]
pub(crate) struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub context_length: usize,
}

impl Config {
    /// Reads the `qwen3.*` keys of the file.
    pub fn from_metadata(w: &Weights) -> Result<Self> {
        let num = |key: &str| -> Result<f64> {
            w.meta(&format!("qwen3.{key}"))
                .ok_or_else(|| Error::new(format!("Qwen3: missing metadata qwen3.{key}")))?
                .parse::<f64>()
                .map_err(|_| Error::new(format!("Qwen3: qwen3.{key} is not a number")))
        };
        let int = |key: &str| -> Result<usize> {
            let v = num(key)?;
            if v < 1.0 || v.fract() != 0.0 {
                return Err(Error::new(format!(
                    "Qwen3: qwen3.{key} must be a positive integer"
                )));
            }
            Ok(v as usize)
        };
        let heads = int("attention.head_count")?;
        Ok(Self {
            hidden_size: int("embedding_length")?,
            num_hidden_layers: int("block_count")?,
            num_attention_heads: heads,
            num_key_value_heads: int("attention.head_count_kv")?,
            head_dim: int("attention.key_length")?,
            intermediate_size: int("feed_forward_length")?,
            rms_norm_eps: num("attention.layer_norm_rms_epsilon")?,
            rope_theta: num("rope.freq_base")?,
            context_length: int("context_length")?,
        })
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wo: Lin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Lin,
    up: Lin,
    down: Lin,
}

pub(crate) struct Qwen3 {
    pub cfg: Config,
    tok: Table,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    rope: RopeTable,
    eps: f32,
    /// Positions covered by the rotary table.
    pub max_len: usize,
}

fn vector(w: &mut Weights, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = w.tensor(name)?.flatten_all()?.to_vec1::<f32>()?;
    if v.len() != len {
        return Err(Error::new(format!("{name} does not have {len} values")));
    }
    Ok(v)
}

impl Qwen3 {
    pub fn load(w: &mut Weights, cfg: Config, max_tokens: usize) -> Result<Self> {
        let (h, nh, nkv, d, i) = (
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.intermediate_size,
        );
        if !nh.is_multiple_of(nkv) || !d.is_multiple_of(2) {
            return Err(Error::new(
                "Qwen3: the key heads must divide the query heads, and the head size must be even",
            ));
        }
        let vocab = w
            .dims("token_embd.weight")
            .ok_or_else(|| Error::new("missing tensor token_embd.weight"))?
            .0;
        let tok = Table::load(w, "token_embd.weight", vocab, h)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            layers.push(Layer {
                attn_norm: vector(w, &format!("{p}.attn_norm.weight"), h)?,
                wq: Lin::load(w, &format!("{p}.attn_q"), nh * d, h, false)?,
                wk: Lin::load(w, &format!("{p}.attn_k"), nkv * d, h, false)?,
                wv: Lin::load(w, &format!("{p}.attn_v"), nkv * d, h, false)?,
                wo: Lin::load(w, &format!("{p}.attn_output"), h, nh * d, false)?,
                q_norm: vector(w, &format!("{p}.attn_q_norm.weight"), d)?,
                k_norm: vector(w, &format!("{p}.attn_k_norm.weight"), d)?,
                ffn_norm: vector(w, &format!("{p}.ffn_norm.weight"), h)?,
                gate: Lin::load(w, &format!("{p}.ffn_gate"), i, h, false)?,
                up: Lin::load(w, &format!("{p}.ffn_up"), i, h, false)?,
                down: Lin::load(w, &format!("{p}.ffn_down"), h, i, false)?,
            });
        }
        let output_norm = vector(w, "output_norm.weight", h)?;
        let max_len = max_tokens.min(cfg.context_length);
        Ok(Self {
            rope: RopeTable::new(cfg.rope_theta, d, max_len),
            eps: cfg.rms_norm_eps as f32,
            cfg,
            tok,
            layers,
            output_norm,
            max_len,
        })
    }

    pub fn vocab(&self) -> usize {
        self.tok.rows()
    }

    /// Hidden states `(seq, hidden)` of the last layer, after the output normalisation.
    pub fn forward(&self, ids: &[u32], ctx: &mut Ctx<'_>) -> Result<Vec<f32>> {
        let seq = ids.len();
        let c = &self.cfg;
        let (h, nh, nkv, d) = (
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
        );
        let mut x = self.tok.lookup(ids, ctx)?;
        let (mut hn, mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut att, mut o) = (vec![0f32; seq * nh * d], Vec::new());
        let (mut g, mut u, mut m) = (
            Vec::new(),
            Vec::new(),
            vec![0f32; seq * c.intermediate_size],
        );
        for layer in &self.layers {
            hn.clone_from(&x);
            ops::rms_norm(&mut hn, h, &layer.attn_norm, self.eps);
            layer.wq.forward(&hn, seq, &mut q, ctx)?;
            layer.wk.forward(&hn, seq, &mut k, ctx)?;
            layer.wv.forward(&hn, seq, &mut v, ctx)?;
            ops::rms_norm(&mut q, d, &layer.q_norm, self.eps);
            ops::rms_norm(&mut k, d, &layer.k_norm, self.eps);
            self.rope.apply(&mut q, nh * d, seq, nh);
            self.rope.apply(&mut k, nkv * d, seq, nkv);
            ops::causal_attention(&q, &k, &v, seq, nh, nkv, d, &mut att, ctx.attention);
            layer.wo.forward(&att, seq, &mut o, ctx)?;
            ops::add_assign(&mut x, &o);
            hn.clone_from(&x);
            ops::rms_norm(&mut hn, h, &layer.ffn_norm, self.eps);
            layer.gate.forward(&hn, seq, &mut g, ctx)?;
            layer.up.forward(&hn, seq, &mut u, ctx)?;
            ops::silu_mul(&g, &u, &mut m);
            layer.down.forward(&m, seq, &mut o, ctx)?;
            ops::add_assign(&mut x, &o);
        }
        ops::rms_norm(&mut x, h, &self.output_norm, self.eps);
        Ok(x)
    }
}
