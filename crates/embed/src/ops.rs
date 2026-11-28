//! Elementwise functions, layer normalisation, rotary positions and attention on `f32` slices.
//!
//! Written as plain loops without branches, so that LLVM vectorizes them (WebAssembly `simd128`,
//! SSE/AVX natively). Every sum runs in a fixed order and no fused multiply-add is used, so the
//! results are the same bits on every target. Accuracy is checked against float64 in the tests:
//! [`exp`] within 3e-7 (relative), [`erf`] within 4e-7 (absolute).

const LOG2E: f32 = std::f32::consts::LOG2_E;

#[inline(always)]
fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    let x = if x < lo { lo } else { x };
    if x > hi { hi } else { x }
}

/// `e^x` (Cephes polynomial, range reduction by powers of 2). Below -87.3 the result is 0 or
/// tiny; above 88 it saturates at `e^88`.
#[inline(always)]
#[must_use]
#[allow(clippy::excessive_precision)] // the published coefficients
pub fn exp(x: f32) -> f32 {
    let x = clamp(x, -88.0, 88.0);
    let n = (x * LOG2E).round_ties_even();
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let r2 = r * r;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
        + 1.666_666_5e-1)
        * r
        + 5.000_000_1e-1;
    let y = p * r2 + r + 1.0;
    // 2^n built from its exponent bits; n = -127 gives 0.
    y * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// Error function (Numerical Recipes `erfc` Chebyshev fit, fractional error below 1.2e-7).
#[inline(always)]
#[must_use]
#[allow(clippy::excessive_precision)] // the published coefficients
pub fn erf(x: f32) -> f32 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_2
        + t * (1.000_023_7
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_9
                                + t * (1.488_515_9 + t * (-0.822_152_2 + t * 0.170_872_77))))))));
    let erfc = t * exp(poly);
    let y = 1.0 - erfc;
    if x < 0.0 { -y } else { y }
}

/// Exact GELU, `x * (1 + erf(x / sqrt 2)) / 2`, in place.
pub fn gelu(xs: &mut [f32]) {
    for v in xs {
        let x = *v;
        *v = 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2));
    }
}

/// GELU with the tanh approximation (`gelu_new`, `gelu_pytorch_tanh`), in place.
pub fn gelu_tanh(xs: &mut [f32]) {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    for v in xs {
        let x = *v;
        let y = C * (x + 0.044_715 * x * x * x);
        let tanh = 1.0 - 2.0 / (exp(2.0 * y) + 1.0);
        *v = 0.5 * x * (1.0 + tanh);
    }
}

/// `out = silu(x) * gate` (gated MLP).
///
/// # Panics
/// If the lengths differ.
pub fn silu_mul(x: &[f32], gate: &[f32], out: &mut [f32]) {
    assert!(x.len() == gate.len() && x.len() == out.len());
    for ((o, &a), &g) in out.iter_mut().zip(x).zip(gate) {
        *o = a / (1.0 + exp(-a)) * g;
    }
}

/// `out = act(x) * gate` for the GELU activations (gated MLP).
///
/// # Panics
/// If the lengths differ.
pub fn act_mul(x: &[f32], gate: &[f32], out: &mut [f32], act: fn(&mut [f32])) {
    out.copy_from_slice(x);
    act(out);
    assert_eq!(gate.len(), out.len());
    for (o, &g) in out.iter_mut().zip(gate) {
        *o *= g;
    }
}

/// Sum in 4 interleaved lanes, then the lanes in order (vectorizable and deterministic).
#[inline(always)]
fn sum(xs: &[f32]) -> f32 {
    let mut l = [0f32; 4];
    let chunks = xs.chunks_exact(4);
    let rest = chunks.remainder();
    for c in chunks {
        for i in 0..4 {
            l[i] += c[i];
        }
    }
    let mut s = (l[0] + l[1]) + (l[2] + l[3]);
    for &v in rest {
        s += v;
    }
    s
}

#[inline(always)]
fn max(xs: &[f32]) -> f32 {
    let mut l = [f32::NEG_INFINITY; 4];
    let chunks = xs.chunks_exact(4);
    let rest = chunks.remainder();
    for c in chunks {
        for i in 0..4 {
            l[i] = if c[i] > l[i] { c[i] } else { l[i] };
        }
    }
    let mut m = l[0].max(l[1]).max(l[2].max(l[3]));
    for &v in rest {
        m = m.max(v);
    }
    m
}

/// Softmax in place (entries at minus infinity get 0).
pub fn softmax(s: &mut [f32]) {
    let m = max(s);
    for v in s.iter_mut() {
        *v = exp(*v - m);
    }
    let inv = 1.0 / sum(s);
    for v in s.iter_mut() {
        *v *= inv;
    }
}

/// Layer normalisation of each row of `h` values, in place: `(x - mean) / sqrt(var + eps) * w + b`.
///
/// # Panics
/// If `x.len()` is not a multiple of `h` or `w` (`b`) does not hold `h` values.
pub fn layer_norm(x: &mut [f32], h: usize, w: &[f32], b: Option<&[f32]>, eps: f32) {
    assert!(x.len().is_multiple_of(h) && w.len() == h && b.is_none_or(|b| b.len() == h));
    let n = h as f32;
    for row in x.chunks_exact_mut(h) {
        let mean = sum(row) / n;
        for v in row.iter_mut() {
            *v -= mean;
        }
        let mut l = [0f32; 4];
        let chunks = row.chunks_exact(4);
        let rest = chunks.remainder();
        for c in chunks {
            for i in 0..4 {
                l[i] += c[i] * c[i];
            }
        }
        let mut ss = (l[0] + l[1]) + (l[2] + l[3]);
        for &v in rest {
            ss += v * v;
        }
        let inv = 1.0 / (ss / n + eps).sqrt();
        match b {
            Some(b) => {
                for ((v, &wi), &bi) in row.iter_mut().zip(w).zip(b) {
                    *v = *v * inv * wi + bi;
                }
            }
            None => {
                for (v, &wi) in row.iter_mut().zip(w) {
                    *v = *v * inv * wi;
                }
            }
        }
    }
}

/// Root-mean-square normalisation of each row of `h` values, in place: `x / sqrt(mean(x^2) + eps) * w`.
///
/// # Panics
/// If `x.len()` is not a multiple of `h` or `w` does not hold `h` values.
pub fn rms_norm(x: &mut [f32], h: usize, w: &[f32], eps: f32) {
    assert!(x.len().is_multiple_of(h) && w.len() == h);
    let n = h as f32;
    for row in x.chunks_exact_mut(h) {
        let mut l = [0f32; 4];
        let chunks = row.chunks_exact(4);
        let rest = chunks.remainder();
        for c in chunks {
            for i in 0..4 {
                l[i] += c[i] * c[i];
            }
        }
        let mut ss = (l[0] + l[1]) + (l[2] + l[3]);
        for &v in rest {
            ss += v * v;
        }
        let inv = 1.0 / (ss / n + eps).sqrt();
        for (v, &wi) in row.iter_mut().zip(w) {
            *v = *v * inv * wi;
        }
    }
}

/// `x += y`, elementwise.
pub fn add_assign(x: &mut [f32], y: &[f32]) {
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Adds `bias` (`cols` values) to every row of `x`.
pub fn add_rows(x: &mut [f32], bias: &[f32]) {
    for row in x.chunks_exact_mut(bias.len()) {
        add_assign(row, bias);
    }
}

/// Rotary position tables (`rotate_half` convention of `transformers`).
#[derive(Debug, Clone)]
pub struct RopeTable {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
    len: usize,
}

impl RopeTable {
    /// Tables for heads of size `d` (even) and positions `0..len`, computed in `f64`.
    #[must_use]
    pub fn new(theta: f64, d: usize, len: usize) -> Self {
        let half = d / 2;
        let mut cos = Vec::with_capacity(len * half);
        let mut sin = Vec::with_capacity(len * half);
        for t in 0..len {
            for i in 0..half {
                let f = t as f64 / theta.powf((2 * i) as f64 / d as f64);
                cos.push(f.cos() as f32);
                sin.push(f.sin() as f32);
            }
        }
        Self {
            cos,
            sin,
            half,
            len,
        }
    }

    /// Rotates `heads` heads of each of the `seq` rows of `x` (row stride `stride`, heads first).
    ///
    /// # Panics
    /// If `seq` exceeds the table length or `x` is too short.
    pub fn apply(&self, x: &mut [f32], stride: usize, seq: usize, heads: usize) {
        assert!(seq <= self.len, "sequence longer than the rotary table");
        let (half, d) = (self.half, 2 * self.half);
        for t in 0..seq {
            let (c, s) = (
                &self.cos[t * half..(t + 1) * half],
                &self.sin[t * half..(t + 1) * half],
            );
            for h in 0..heads {
                let head = &mut x[t * stride + h * d..t * stride + (h + 1) * d];
                let (a, b) = head.split_at_mut(half);
                for i in 0..half {
                    let (x1, x2) = (a[i], b[i]);
                    a[i] = x1 * c[i] - x2 * s[i];
                    b[i] = x2 * c[i] + x1 * s[i];
                }
            }
        }
    }
}

/// Buffers reused by [`attention`].
#[derive(Default, Debug)]
pub struct AttentionScratch {
    kh: Vec<f32>,
    vh: Vec<f32>,
    s: Vec<f32>,
    acc: Vec<f32>,
}

impl AttentionScratch {
    /// Bytes currently reserved.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        (self.kh.capacity() + self.vh.capacity() + self.s.capacity() + self.acc.capacity()) * 4
    }
}

/// `sum_e a[e] * b[e]` in 4 interleaved lanes (vectorizable, fixed order).
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut l = [0f32; 4];
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for i in 0..4 {
            l[i] += x[i] * y[i];
        }
    }
    let mut s = (l[0] + l[1]) + (l[2] + l[3]);
    let r = a.len() / 4 * 4;
    for (x, y) in a[r..].iter().zip(&b[r..]) {
        s += x * y;
    }
    s
}

/// Softmax weights of the scores (unnormalised, in place) and the inverse of their sum.
#[inline(always)]
fn exp_scores(s: &mut [f32]) -> f32 {
    let m = max(s);
    for x in s.iter_mut() {
        *x = exp(*x - m);
    }
    1.0 / sum(s)
}

/// One query against the keys and values of one head, for a head size known at compile time
/// (the accumulator stays in registers).
#[inline(always)]
fn attend_fixed<const D: usize>(
    qi: &[f32],
    kh: &[f32],
    vh: &[f32],
    lo: usize,
    hi: usize,
    s: &mut [f32],
    out: &mut [f32],
    scale: f32,
) {
    let mut q = [0f32; D];
    for (x, &y) in q.iter_mut().zip(qi) {
        *x = y * scale;
    }
    for (sj, k) in s.iter_mut().zip(kh[lo * D..hi * D].chunks_exact(D)) {
        *sj = dot(&q, k);
    }
    let inv = exp_scores(s);
    let mut acc = [0f32; D];
    for (&p, v) in s.iter().zip(vh[lo * D..hi * D].chunks_exact(D)) {
        for (a, &x) in acc.iter_mut().zip(v) {
            *a += p * x;
        }
    }
    for (o, &a) in out.iter_mut().zip(&acc) {
        *o = a * inv;
    }
}

/// Same as [`attend_fixed`] for any head size.
#[allow(clippy::too_many_arguments)]
fn attend_any(
    qi: &[f32],
    kh: &[f32],
    vh: &[f32],
    lo: usize,
    hi: usize,
    s: &mut [f32],
    out: &mut [f32],
    scale: f32,
    acc: &mut Vec<f32>,
) {
    let d = qi.len();
    acc.clear();
    acc.extend(qi.iter().map(|&x| x * scale));
    for (sj, k) in s.iter_mut().zip(kh[lo * d..hi * d].chunks_exact(d)) {
        *sj = dot(acc, k);
    }
    let inv = exp_scores(s);
    acc.fill(0.0);
    for (&p, v) in s.iter().zip(vh[lo * d..hi * d].chunks_exact(d)) {
        for (a, &x) in acc.iter_mut().zip(v) {
            *a += p * x;
        }
    }
    for (o, &a) in out.iter_mut().zip(acc.iter()) {
        *o = a * inv;
    }
}

/// Scaled dot-product attention of one sequence. Query, key and value of token `t`, head `h`,
/// component `e` are at `q[t * stride + h * d + e]` (same for `k`, `v`). With `window = Some(w)`,
/// token `i` only sees tokens `j` with `|i - j| <= w` (only those scores are computed). Writes
/// `out[t * heads * d + h * d + e]`.
///
/// # Panics
/// If a slice is too short.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    stride: usize,
    seq: usize,
    heads: usize,
    d: usize,
    window: Option<usize>,
    out: &mut [f32],
    sc: &mut AttentionScratch,
) {
    let hd = heads * d;
    assert!(out.len() >= seq * hd && seq > 0);
    let last = (seq - 1) * stride + hd;
    assert!(q.len() >= last && k.len() >= last && v.len() >= last);
    let scale = 1.0 / (d as f32).sqrt();
    sc.kh.resize(seq * d, 0.0);
    sc.vh.resize(seq * d, 0.0);
    sc.s.resize(seq, 0.0);
    for h in 0..heads {
        // Keys and values of this head, contiguous.
        for j in 0..seq {
            let at = j * stride + h * d;
            sc.kh[j * d..(j + 1) * d].copy_from_slice(&k[at..at + d]);
            sc.vh[j * d..(j + 1) * d].copy_from_slice(&v[at..at + d]);
        }
        for i in 0..seq {
            let (lo, hi) = window.map_or((0, seq), |w| (i.saturating_sub(w), (i + w + 1).min(seq)));
            let qi = &q[i * stride + h * d..i * stride + h * d + d];
            let o = &mut out[i * hd + h * d..i * hd + h * d + d];
            let s = &mut sc.s[..hi - lo];
            match d {
                32 => attend_fixed::<32>(qi, &sc.kh, &sc.vh, lo, hi, s, o, scale),
                64 => attend_fixed::<64>(qi, &sc.kh, &sc.vh, lo, hi, s, o, scale),
                _ => attend_any(qi, &sc.kh, &sc.vh, lo, hi, s, o, scale, &mut sc.acc),
            }
        }
    }
}

/// Causal attention of one sequence with grouped key and value heads (decoder models such as
/// Qwen3): `q` is `(seq, heads * d)`, `k` and `v` are `(seq, kv_heads * d)`; query head `h` uses
/// key head `h / (heads / kv_heads)`, and token `i` sees tokens `0..=i`. Writes
/// `out[t * heads * d + h * d + e]`.
///
/// # Panics
/// If `kv_heads` does not divide `heads` or a slice is too short.
#[allow(clippy::too_many_arguments)]
pub fn causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
    out: &mut [f32],
    sc: &mut AttentionScratch,
) {
    assert!(kv_heads > 0 && heads.is_multiple_of(kv_heads) && seq > 0);
    let (hd, kvd) = (heads * d, kv_heads * d);
    assert!(
        q.len() >= seq * hd
            && k.len() >= seq * kvd
            && v.len() >= seq * kvd
            && out.len() >= seq * hd
    );
    let group = heads / kv_heads;
    let scale = 1.0 / (d as f32).sqrt();
    let threads = crate::par::threads();
    if threads > 1 && heads > 1 && seq >= CAUSAL_PARALLEL_MIN {
        let dst = crate::par::Shared(out.as_mut_ptr());
        crate::par::for_each(heads, &|h| {
            let mut own = AttentionScratch::default();
            // SAFETY: task `h` writes only the values of head `h` of every token, and `out`
            // outlives the call.
            unsafe {
                causal_head(
                    q,
                    k,
                    v,
                    seq,
                    heads,
                    kv_heads,
                    d,
                    h / group,
                    h..h + 1,
                    scale,
                    dst,
                    &mut own,
                );
            }
        });
        return;
    }
    let dst = crate::par::Shared(out.as_mut_ptr());
    for g in 0..kv_heads {
        // SAFETY: one caller writes every head.
        unsafe {
            causal_head(
                q,
                k,
                v,
                seq,
                heads,
                kv_heads,
                d,
                g,
                g * group..(g + 1) * group,
                scale,
                dst,
                sc,
            );
        }
    }
}

/// Shortest sequence for which [`causal_attention`] is shared among threads, one head per task.
const CAUSAL_PARALLEL_MIN: usize = 16;

/// Causal attention of the query heads `hs`, which all read key head `g`.
///
/// Safety: `out` points to `seq * heads * d` values, and no one else writes these heads.
#[allow(clippy::too_many_arguments)]
unsafe fn causal_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
    g: usize,
    hs: std::ops::Range<usize>,
    scale: f32,
    out: crate::par::Shared<f32>,
    sc: &mut AttentionScratch,
) {
    let (hd, kvd) = (heads * d, kv_heads * d);
    sc.kh.resize(seq * d, 0.0);
    sc.vh.resize(seq * d, 0.0);
    sc.s.resize(seq, 0.0);
    for j in 0..seq {
        let at = j * kvd + g * d;
        sc.kh[j * d..(j + 1) * d].copy_from_slice(&k[at..at + d]);
        sc.vh[j * d..(j + 1) * d].copy_from_slice(&v[at..at + d]);
    }
    for h in hs {
        for i in 0..seq {
            let qi = &q[i * hd + h * d..i * hd + h * d + d];
            // SAFETY: see above; head h of token i is ours.
            let o = unsafe { std::slice::from_raw_parts_mut(out.0.add(i * hd + h * d), d) };
            let s = &mut sc.s[..=i];
            match d {
                64 => attend_fixed::<64>(qi, &sc.kh, &sc.vh, 0, i + 1, s, o, scale),
                128 => attend_fixed::<128>(qi, &sc.kh, &sc.vh, 0, i + 1, s, o, scale),
                _ => attend_any(qi, &sc.kh, &sc.vh, 0, i + 1, s, o, scale, &mut sc.acc),
            }
        }
    }
}

/// Buffers of [`attention_q8`].
#[derive(Default, Debug)]
pub struct Q8AttentionScratch {
    qh: Vec<f32>,
    s: Vec<f32>,
    kq: Vec<u8>,
    p: Vec<f32>,
    vt: Vec<f32>,
    vq: Vec<u8>,
    oh: Vec<f32>,
    kernel: crate::kernel::Scratch,
}

impl Q8AttentionScratch {
    /// Bytes currently reserved.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        (self.qh.capacity()
            + self.s.capacity()
            + self.p.capacity()
            + self.vt.capacity()
            + self.oh.capacity())
            * 4
            + self.kq.capacity()
            + self.vq.capacity()
            + self.kernel.capacity_bytes()
    }
}

/// [`attention`] without window, with both products in 8 bits ([`crate::kernel`]): keys and
/// transposed values are quantized to Q8_0 (values along the sequence, padded with zeros to a
/// multiple of 32), queries and probabilities per block of 32 by the kernel. The softmax stays
/// in `f32`. `d` must be a multiple of 32.
///
/// # Panics
/// If a slice is too short or `d` is not a multiple of 32.
#[allow(clippy::too_many_arguments)]
pub fn attention_q8(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    stride: usize,
    seq: usize,
    heads: usize,
    d: usize,
    out: &mut [f32],
    sc: &mut Q8AttentionScratch,
) {
    use crate::{kernel, q8};
    assert!(d.is_multiple_of(q8::BLOCK) && seq > 0);
    let hd = heads * d;
    let sp = seq.div_ceil(q8::BLOCK) * q8::BLOCK;
    let scale = 1.0 / (d as f32).sqrt();
    sc.qh.resize(seq * d, 0.0);
    sc.p.resize(seq * sp, 0.0);
    sc.vt.resize(d * sp, 0.0);
    sc.oh.resize(seq * d, 0.0);
    for h in 0..heads {
        sc.kq.clear();
        for t in 0..seq {
            let at = t * stride + h * d;
            for (x, &y) in sc.qh[t * d..(t + 1) * d].iter_mut().zip(&q[at..at + d]) {
                *x = y * scale;
            }
            q8::quantize_row(&k[at..at + d], &mut sc.kq);
            for e in 0..d {
                sc.vt[e * sp + t] = v[at + e];
            }
        }
        let keys = q8::Q8View::new(&sc.kq, seq, d).expect("sizes match");
        sc.s.resize(seq * seq, 0.0);
        kernel::matmul(&sc.qh, seq, keys, &mut sc.s, &mut sc.kernel);
        for (row, prow) in sc.s.chunks_exact_mut(seq).zip(sc.p.chunks_exact_mut(sp)) {
            softmax(row);
            prow[..seq].copy_from_slice(row);
        }
        sc.vq.clear();
        for e in 0..d {
            q8::quantize_row(&sc.vt[e * sp..(e + 1) * sp], &mut sc.vq);
        }
        let values = q8::Q8View::new(&sc.vq, d, sp).expect("sizes match");
        kernel::matmul(&sc.p, seq, values, &mut sc.oh, &mut sc.kernel);
        for t in 0..seq {
            out[t * hd + h * d..t * hd + h * d + d].copy_from_slice(&sc.oh[t * d..(t + 1) * d]);
        }
    }
}
