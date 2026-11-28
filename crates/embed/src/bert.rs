//! BERT encoder (Hugging Face `BertModel`, e.g. multilingual-e5): absolute positions, token
//! type 0, post-layer normalisation, GELU.

use crate::nn::{Act, Ctx, Lin, Norm, Table};
use crate::ops;
use crate::weights::Weights;
use crate::{Error, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub hidden_act: String,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub position_embedding_type: Option<String>,
}

struct Layer {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    ln1: Norm,
    inter: Lin,
    out: Lin,
    ln2: Norm,
}

pub(crate) struct Bert {
    pub cfg: Config,
    act: Act,
    word: Table,
    pos: Vec<f32>,
    type0: Vec<f32>,
    ln: Norm,
    layers: Vec<Layer>,
}

impl Bert {
    pub fn load(w: &mut Weights, cfg: Config) -> Result<Self> {
        if cfg
            .position_embedding_type
            .as_deref()
            .is_some_and(|t| t != "absolute")
        {
            return Err(Error::new(
                "BERT: only absolute position embeddings are supported",
            ));
        }
        if cfg.num_attention_heads == 0 || !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads)
        {
            return Err(Error::new(
                "BERT: hidden_size must be a multiple of num_attention_heads",
            ));
        }
        let act = Act::parse(&cfg.hidden_act)?;
        let (h, i, eps) = (cfg.hidden_size, cfg.intermediate_size, cfg.layer_norm_eps);
        let word = Table::load(w, "embeddings.word_embeddings.weight", cfg.vocab_size, h)?;
        let pos = w.tensor("embeddings.position_embeddings.weight")?;
        if pos.dims() != [cfg.max_position_embeddings, h] {
            return Err(Error::new(
                "BERT: position embeddings do not match the configuration",
            ));
        }
        let pos = pos.flatten_all()?.to_vec1::<f32>()?;
        let type0 = w
            .tensor("embeddings.token_type_embeddings.weight")?
            .get(0)?
            .to_vec1::<f32>()?;
        if type0.len() != h {
            return Err(Error::new(
                "BERT: token type embeddings do not match the configuration",
            ));
        }
        let ln = Norm::load(w, "embeddings.LayerNorm", true, h, eps)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("encoder.layer.{l}");
            layers.push(Layer {
                q: Lin::load(w, &format!("{p}.attention.self.query"), h, h, true)?,
                k: Lin::load(w, &format!("{p}.attention.self.key"), h, h, true)?,
                v: Lin::load(w, &format!("{p}.attention.self.value"), h, h, true)?,
                o: Lin::load(w, &format!("{p}.attention.output.dense"), h, h, true)?,
                ln1: Norm::load(w, &format!("{p}.attention.output.LayerNorm"), true, h, eps)?,
                inter: Lin::load(w, &format!("{p}.intermediate.dense"), i, h, true)?,
                out: Lin::load(w, &format!("{p}.output.dense"), h, i, true)?,
                ln2: Norm::load(w, &format!("{p}.output.LayerNorm"), true, h, eps)?,
            });
        }
        Ok(Self {
            cfg,
            act,
            word,
            pos,
            type0,
            ln,
            layers,
        })
    }

    pub fn vocab(&self) -> usize {
        self.word.rows()
    }

    /// Hidden states `(seq, hidden)` of the last layer.
    pub fn forward(&self, ids: &[u32], ctx: &mut Ctx<'_>) -> Result<Vec<f32>> {
        let seq = ids.len();
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let mut x = self.word.lookup(ids, ctx)?;
        for (t, row) in x.chunks_exact_mut(h).enumerate() {
            ops::add_assign(row, &self.pos[t * h..(t + 1) * h]);
            ops::add_assign(row, &self.type0);
        }
        self.ln.apply(&mut x);
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        let (mut c, mut a, mut m) = (vec![0f32; seq * h], Vec::new(), Vec::new());
        for layer in &self.layers {
            layer.q.forward(&x, seq, &mut q, ctx)?;
            layer.k.forward(&x, seq, &mut k, ctx)?;
            layer.v.forward(&x, seq, &mut v, ctx)?;
            ctx.attend(&q, &k, &v, h, seq, nh, h / nh, None, &mut c);
            layer.o.forward(&c, seq, &mut a, ctx)?;
            ops::add_assign(&mut a, &x);
            layer.ln1.apply(&mut a);
            layer.inter.forward(&a, seq, &mut m, ctx)?;
            self.act.apply(&mut m);
            layer.out.forward(&m, seq, &mut x, ctx)?;
            ops::add_assign(&mut x, &a);
            layer.ln2.apply(&mut x);
        }
        Ok(x)
    }
}
