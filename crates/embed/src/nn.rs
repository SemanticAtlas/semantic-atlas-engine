//! Building blocks shared by the encoders. Hidden states are row-major `(seq, hidden)` `f32`
//! buffers (one sequence, no padding).

use crate::kernel::{self, Scratch};
use crate::ops::{self, AttentionScratch, Q8AttentionScratch};
use crate::q8;
use crate::weights::{Mat, Weights};
use crate::{Error, Result};
use candle_core::{Device, Tensor};

/// What a forward pass needs besides the model: the bytes of the Q8_0 weights and buffers.
pub(crate) struct Ctx<'a> {
    pub store: &'a [u8],
    pub scratch: &'a mut Scratch,
    pub attention: &'a mut AttentionScratch,
    /// `Some` when attention products may run in 8 bits.
    pub q8_attention: Option<&'a mut Q8AttentionScratch>,
}

/// Shortest sequence for which 8-bit attention is used (below, `f32` is as fast).
pub(crate) const Q8_ATTENTION_MIN: usize = 64;

impl Ctx<'_> {
    /// Attention (see [`ops::attention`]): in 8 bits for long sequences without window when
    /// enabled, in `f32` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        stride: usize,
        seq: usize,
        heads: usize,
        d: usize,
        window: Option<usize>,
        out: &mut [f32],
    ) {
        match &mut self.q8_attention {
            Some(sc)
                if window.is_none() && seq >= Q8_ATTENTION_MIN && d.is_multiple_of(q8::BLOCK) =>
            {
                ops::attention_q8(q, k, v, stride, seq, heads, d, out, sc);
            }
            _ => ops::attention(q, k, v, stride, seq, heads, d, window, out, self.attention),
        }
    }
}

fn to_vec(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.flatten_all()?.to_vec1::<f32>()?)
}

enum LinW {
    Q8(crate::weights::QMat),
    /// Transposed weights `(in, out)`, contiguous, for candle's matrix product.
    F32(Tensor),
}

/// `y = x w^T + b`.
pub(crate) struct Lin {
    w: LinW,
    b: Option<Vec<f32>>,
    inp: usize,
    out: usize,
}

impl Lin {
    pub fn load(w: &mut Weights, prefix: &str, out: usize, inp: usize, bias: bool) -> Result<Self> {
        let m = match w.matrix(&format!("{prefix}.weight"), out, inp, false)? {
            Mat::Q8(q) => LinW::Q8(q),
            Mat::F32(t) => LinW::F32(t.t()?.contiguous()?),
        };
        let b = if bias {
            Some(to_vec(&w.tensor(&format!("{prefix}.bias"))?)?)
        } else {
            None
        };
        if b.as_ref().is_some_and(|b| b.len() != out) {
            return Err(Error::new(format!(
                "{prefix}.bias does not have {out} values"
            )));
        }
        Ok(Self { w: m, b, inp, out })
    }

    /// `out` receives `m x self.out` values.
    pub fn forward(
        &self,
        x: &[f32],
        m: usize,
        out: &mut Vec<f32>,
        ctx: &mut Ctx<'_>,
    ) -> Result<()> {
        out.resize(m * self.out, 0.0);
        match &self.w {
            LinW::Q8(q) => kernel::matmul(x, m, q.view(ctx.store), out, ctx.scratch),
            LinW::F32(wt) => {
                let y = Tensor::from_slice(x, (m, self.inp), &Device::Cpu)?.matmul(wt)?;
                out.copy_from_slice(&to_vec(&y)?);
            }
        }
        if let Some(b) = &self.b {
            ops::add_rows(out, b);
        }
        Ok(())
    }
}

/// A token-embedding table.
pub(crate) struct Table {
    m: Mat,
}

impl Table {
    pub fn load(w: &mut Weights, name: &str, rows: usize, cols: usize) -> Result<Self> {
        Ok(Self {
            m: w.matrix(name, rows, cols, true)?,
        })
    }

    pub fn rows(&self) -> usize {
        self.m.rows()
    }

    /// Rows `ids` as a `(ids.len(), cols)` buffer. Ids are checked by the caller.
    pub fn lookup(&self, ids: &[u32], ctx: &Ctx<'_>) -> Result<Vec<f32>> {
        let cols = self.m.cols();
        let mut out = vec![0f32; ids.len() * cols];
        match &self.m {
            Mat::Q8(q) => {
                let view = q.view(ctx.store);
                for (dst, &id) in out.chunks_exact_mut(cols).zip(ids) {
                    q8::dequantize_row(view.row(id as usize), dst);
                }
            }
            Mat::F32(t) => {
                for (dst, &id) in out.chunks_exact_mut(cols).zip(ids) {
                    dst.copy_from_slice(&t.get(id as usize)?.to_vec1::<f32>()?);
                }
            }
        }
        Ok(out)
    }
}

/// Layer normalisation over rows of `h` values.
pub(crate) struct Norm {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    eps: f32,
}

impl Norm {
    pub fn load(w: &mut Weights, prefix: &str, bias: bool, h: usize, eps: f64) -> Result<Self> {
        let weight = to_vec(&w.tensor(&format!("{prefix}.weight"))?)?;
        let b = if bias {
            Some(to_vec(&w.tensor(&format!("{prefix}.bias"))?)?)
        } else {
            None
        };
        if weight.len() != h || b.as_ref().is_some_and(|b| b.len() != h) {
            return Err(Error::new(format!("{prefix} does not have {h} values")));
        }
        Ok(Self {
            w: weight,
            b,
            eps: eps as f32,
        })
    }

    pub fn apply(&self, x: &mut [f32]) {
        ops::layer_norm(x, self.w.len(), &self.w, self.b.as_deref(), self.eps);
    }
}

/// Activation functions named in Hugging Face configurations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Act {
    /// Exact GELU (`erf`): `gelu`.
    Gelu,
    /// Tanh approximation: `gelu_new`, `gelu_pytorch_tanh`.
    GeluTanh,
    /// `silu` (`swish`).
    Silu,
}

impl Act {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "gelu" => Ok(Act::Gelu),
            "gelu_new" | "gelu_pytorch_tanh" => Ok(Act::GeluTanh),
            "silu" | "swish" => Ok(Act::Silu),
            other => Err(Error::new(format!("unsupported activation {other}"))),
        }
    }

    pub fn apply(self, x: &mut [f32]) {
        match self {
            Act::Gelu => ops::gelu(x),
            Act::GeluTanh => ops::gelu_tanh(x),
            Act::Silu => {
                for v in x {
                    *v /= 1.0 + ops::exp(-*v);
                }
            }
        }
    }

    /// `out = act(x) * gate`.
    pub fn gated(self, x: &[f32], gate: &[f32], out: &mut [f32]) {
        match self {
            Act::Silu => ops::silu_mul(x, gate, out),
            Act::Gelu => ops::act_mul(x, gate, out, ops::gelu),
            Act::GeluTanh => ops::act_mul(x, gate, out, ops::gelu_tanh),
        }
    }
}

/// Pooled, L2-normalised vector of `(seq, h)` hidden states.
pub(crate) fn pool(x: &[f32], h: usize, pooling: crate::Pooling) -> Vec<f32> {
    let mut v = if pooling == crate::Pooling::Cls {
        x[..h].to_vec()
    } else if pooling == crate::Pooling::Last {
        x[x.len() - h..].to_vec()
    } else {
        let mut acc = vec![0f32; h];
        for row in x.chunks_exact(h) {
            ops::add_assign(&mut acc, row);
        }
        let n = (x.len() / h) as f32;
        for a in &mut acc {
            *a /= n;
        }
        acc
    };
    let norm = v
        .iter()
        .map(|a| f64::from(*a) * f64::from(*a))
        .sum::<f64>()
        .sqrt() as f32;
    if norm > 0.0 {
        for a in &mut v {
            *a /= norm;
        }
    }
    v
}
