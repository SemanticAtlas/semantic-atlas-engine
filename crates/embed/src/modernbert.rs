//! ModernBERT encoder (Hugging Face `ModernBertModel`, e.g. granite-embedding r2): pre-layer
//! normalisation without bias, rotary positions with a global and a local base, global layers
//! every `global_attn_every_n_layers` and sliding-window layers in between, gated MLP with the
//! configured `hidden_activation`.

use crate::nn::{Act, Ctx, Lin, Norm, Table};
use crate::ops::{self, RopeTable};
use crate::weights::Weights;
use crate::{Error, Result};
use serde::Deserialize;

fn default_eps() -> f64 {
    1e-5
}

fn default_act() -> String {
    "gelu".into()
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_eps")]
    pub norm_eps: f64,
    #[serde(default)]
    pub norm_bias: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    pub global_attn_every_n_layers: usize,
    pub global_rope_theta: f64,
    pub local_attention: usize,
    pub local_rope_theta: f64,
    #[serde(default = "default_act")]
    pub hidden_activation: String,
}

struct Layer {
    attn_norm: Option<Norm>,
    wqkv: Lin,
    wo: Lin,
    mlp_norm: Norm,
    wi: Lin,
    mlp_wo: Lin,
    local: bool,
}

pub(crate) struct ModernBert {
    pub cfg: Config,
    act: Act,
    tok: Table,
    emb_norm: Norm,
    layers: Vec<Layer>,
    final_norm: Norm,
    rope_global: RopeTable,
    rope_local: RopeTable,
    /// Positions covered by the rotary tables.
    pub max_len: usize,
}

impl ModernBert {
    pub fn load(w: &mut Weights, cfg: Config, max_tokens: usize) -> Result<Self> {
        let nh = cfg.num_attention_heads;
        if nh == 0
            || !cfg.hidden_size.is_multiple_of(nh)
            || !(cfg.hidden_size / nh).is_multiple_of(2)
        {
            return Err(Error::new(
                "ModernBERT: the head size must be a whole, even number",
            ));
        }
        if cfg.global_attn_every_n_layers == 0 {
            return Err(Error::new(
                "ModernBERT: global_attn_every_n_layers must be positive",
            ));
        }
        let act = Act::parse(&cfg.hidden_activation)?;
        let (h, i, eps) = (cfg.hidden_size, cfg.intermediate_size, cfg.norm_eps);
        let tok = Table::load(w, "embeddings.tok_embeddings.weight", cfg.vocab_size, h)?;
        let emb_norm = Norm::load(w, "embeddings.norm", cfg.norm_bias, h, eps)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            // Layer 0 has no attention norm (an identity in transformers).
            let attn_norm = if w.has(&format!("{p}.attn_norm.weight")) {
                Some(Norm::load(
                    w,
                    &format!("{p}.attn_norm"),
                    cfg.norm_bias,
                    h,
                    eps,
                )?)
            } else {
                None
            };
            layers.push(Layer {
                attn_norm,
                wqkv: Lin::load(w, &format!("{p}.attn.Wqkv"), 3 * h, h, cfg.attention_bias)?,
                wo: Lin::load(w, &format!("{p}.attn.Wo"), h, h, cfg.attention_bias)?,
                mlp_norm: Norm::load(w, &format!("{p}.mlp_norm"), cfg.norm_bias, h, eps)?,
                wi: Lin::load(w, &format!("{p}.mlp.Wi"), 2 * i, h, cfg.mlp_bias)?,
                mlp_wo: Lin::load(w, &format!("{p}.mlp.Wo"), h, i, cfg.mlp_bias)?,
                local: l % cfg.global_attn_every_n_layers != 0,
            });
        }
        let final_norm = Norm::load(w, "final_norm", cfg.norm_bias, h, eps)?;
        let max_len = max_tokens.min(cfg.max_position_embeddings);
        let d = h / nh;
        Ok(Self {
            rope_global: RopeTable::new(cfg.global_rope_theta, d, max_len),
            rope_local: RopeTable::new(cfg.local_rope_theta, d, max_len),
            cfg,
            act,
            tok,
            emb_norm,
            layers,
            final_norm,
            max_len,
        })
    }

    pub fn vocab(&self) -> usize {
        self.tok.rows()
    }

    /// Hidden states `(seq, hidden)` of the last layer.
    pub fn forward(&self, ids: &[u32], ctx: &mut Ctx<'_>) -> Result<Vec<f32>> {
        let seq = ids.len();
        let h = self.cfg.hidden_size;
        let i = self.cfg.intermediate_size;
        let nh = self.cfg.num_attention_heads;
        let d = h / nh;
        // Sliding window: token i sees j when |i - j| <= local_attention / 2.
        let half = self.cfg.local_attention / 2;
        let mut x = self.tok.lookup(ids, ctx)?;
        self.emb_norm.apply(&mut x);
        let (mut hn, mut qkv, mut c) = (Vec::new(), Vec::new(), vec![0f32; seq * h]);
        let (mut o, mut m, mut g) = (Vec::new(), Vec::new(), vec![0f32; seq * i]);
        for layer in &self.layers {
            let input = match &layer.attn_norm {
                Some(n) => {
                    hn.clone_from(&x);
                    n.apply(&mut hn);
                    &hn
                }
                None => &x,
            };
            layer.wqkv.forward(input, seq, &mut qkv, ctx)?;
            let rope = if layer.local {
                &self.rope_local
            } else {
                &self.rope_global
            };
            rope.apply(&mut qkv, 3 * h, seq, nh);
            rope.apply(&mut qkv[h..], 3 * h, seq, nh);
            let window = layer.local.then_some(half);
            ctx.attend(
                &qkv,
                &qkv[h..],
                &qkv[2 * h..],
                3 * h,
                seq,
                nh,
                d,
                window,
                &mut c,
            );
            layer.wo.forward(&c, seq, &mut o, ctx)?;
            ops::add_assign(&mut x, &o);
            hn.clone_from(&x);
            layer.mlp_norm.apply(&mut hn);
            layer.wi.forward(&hn, seq, &mut m, ctx)?;
            for (row, out) in m.chunks_exact(2 * i).zip(g.chunks_exact_mut(i)) {
                let (inp, gate) = row.split_at(i);
                self.act.gated(inp, gate, out);
            }
            layer.mlp_wo.forward(&g, seq, &mut o, ctx)?;
            ops::add_assign(&mut x, &o);
        }
        self.final_norm.apply(&mut x);
        Ok(x)
    }
}
