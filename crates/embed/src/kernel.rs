//! Matrix product `out = x * w^T` with Q8_0 weights and activations quantized to 8 bits.
//!
//! Activations are quantized on the fly per block of 32 values: scale `d = max|x| / 127` kept
//! in `f32`, values `round_ties_even(x / d)` in `[-127, 127]`. A block product is an exact integer
//! sum, scaled by `d_w * d_x`, and the blocks are accumulated in `f32` in order. Every code path
//! (portable, WebAssembly `simd128`, `x86_64` SSE2) computes exactly these operations, so they
//! give the same bits as [`matmul_reference`] (checked by property tests).
//!
//! Layout of the fast paths: the weights of 4 output columns are unpacked to `i16` once per
//! chunk of [`CHUNK`] tokens (they stay in L1), and a tile of 2 tokens x 4 columns is computed with
//! `i32x4.dot_i16x8_s` (8 multiply-adds per instruction). The 4 block sums of a token are
//! reduced with one transpose, so a single `f32x4` accumulator holds the 4 outputs.
#![allow(clippy::many_single_char_names, clippy::similar_names)]

use crate::par::{self, Shared};
use crate::q8::{BLOCK, BLOCK_BYTES, Q8View, scale};

/// Tokens per chunk: their quantized activations (`CHUNK * k * 2` bytes) stay in cache while
/// all the weights stream through once.
pub const CHUNK: usize = 64;
const NR: usize = 4;

/// Implementation of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// Plain Rust emulating the vector lanes (any target).
    Portable,
    /// WebAssembly `simd128`.
    Simd128,
    /// `x86_64` SSE2 (baseline on every `x86_64` CPU).
    Sse2,
}

impl Path {
    /// The paths compiled for this target.
    #[must_use]
    pub fn all() -> &'static [Path] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        return &[Path::Portable, Path::Simd128];
        #[cfg(target_arch = "x86_64")]
        return &[Path::Portable, Path::Sse2];
        #[cfg(not(any(
            all(target_arch = "wasm32", target_feature = "simd128"),
            target_arch = "x86_64"
        )))]
        return &[Path::Portable];
    }

    /// The fastest path compiled for this target.
    #[must_use]
    pub fn best() -> Path {
        *Path::all().last().unwrap_or(&Path::Portable)
    }
}

/// Reusable buffers of the kernel (quantized activations and unpacked weights).
#[derive(Default, Debug)]
pub struct Scratch {
    aq: Vec<i16>,
    ad: Vec<f32>,
    wq: Vec<i16>,
    ws: Vec<f32>,
}

impl Scratch {
    /// Bytes currently reserved.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        (self.aq.capacity() + self.wq.capacity()) * 2
            + (self.ad.capacity() + self.ws.capacity()) * 4
    }
}

/// `out[t * n + c] = sum_j x[t * k + j] * w[c, j]` for `m` tokens, with the fastest path.
///
/// # Panics
/// If `x.len() != m * w.cols()` or `out.len() != m * w.rows()`.
pub fn matmul(x: &[f32], m: usize, w: Q8View<'_>, out: &mut [f32], scratch: &mut Scratch) {
    matmul_with(Path::best(), x, m, w, out, scratch);
}

/// Same as [`matmul`] with a given path (a path not compiled for this target runs the portable one).
///
/// # Panics
/// If `x.len() != m * w.cols()` or `out.len() != m * w.rows()`.
pub fn matmul_with(
    path: Path,
    x: &[f32],
    m: usize,
    w: Q8View<'_>,
    out: &mut [f32],
    scratch: &mut Scratch,
) {
    assert_eq!(x.len(), m * w.cols(), "activation shape");
    assert_eq!(out.len(), m * w.rows(), "output shape");
    match path {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Path::Simd128 => run::<wasm::Wasm>(x, m, w, out, scratch),
        #[cfg(target_arch = "x86_64")]
        Path::Sse2 => run::<sse2::Sse2>(x, m, w, out, scratch),
        _ => run::<portable::Portable>(x, m, w, out, scratch),
    }
}

/// Quantizes activations per block of 32 (naive version): `(values, scales)`.
///
/// # Panics
/// If `x.len()` is not a multiple of 32 (`k` must be one too).
#[must_use]
pub fn quantize_activations_reference(x: &[f32], k: usize) -> (Vec<i16>, Vec<f32>) {
    assert!(k.is_multiple_of(BLOCK) && x.len().is_multiple_of(k));
    let mut q = Vec::with_capacity(x.len());
    let mut d = Vec::with_capacity(x.len() / BLOCK);
    for block in x.chunks_exact(BLOCK) {
        let amax = block.iter().fold(0f32, |a, v| a.max(v.abs()));
        let scale = amax / 127.0;
        let id = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        d.push(scale);
        q.extend(block.iter().map(|&v| (v * id).round_ties_even() as i16));
    }
    (q, d)
}

/// The definition of the product, written as plainly as possible (tests compare against it).
///
/// # Panics
/// If the shapes do not match, as in [`matmul`].
pub fn matmul_reference(x: &[f32], m: usize, w: Q8View<'_>, out: &mut [f32]) {
    let (n, k) = (w.rows(), w.cols());
    assert_eq!(x.len(), m * k, "activation shape");
    assert_eq!(out.len(), m * n, "output shape");
    let kb = k / BLOCK;
    let (q, d) = quantize_activations_reference(x, k);
    for t in 0..m {
        for c in 0..n {
            let row = w.row(c);
            let mut acc = 0f32;
            for b in 0..kb {
                let blk = &row[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
                let mut s = 0i32;
                for j in 0..BLOCK {
                    s += i32::from(q[t * k + b * BLOCK + j]) * i32::from(blk[2 + j].cast_signed());
                }
                acc += s as f32 * (scale(blk) * d[t * kb + b]);
            }
            out[t * n + c] = acc;
        }
    }
}

/// Vector operations used by the kernel. `H` holds 8 `i16`, `I` 4 `i32`, `F` 4 `f32`.
///
/// The pointer functions are unsafe: the caller guarantees the memory range is valid.
trait Isa {
    type H: Copy;
    type I: Copy;
    type F: Copy + Lanes;
    unsafe fn load_h(p: *const i16) -> Self::H;
    fn dot(a: Self::H, b: Self::H) -> Self::I;
    fn add_i(a: Self::I, b: Self::I) -> Self::I;
    /// `[sum(a), sum(b), sum(c), sum(d)]`.
    fn reduce4(a: Self::I, b: Self::I, c: Self::I, d: Self::I) -> Self::I;
    fn to_f(a: Self::I) -> Self::F;
    unsafe fn load_f(p: *const f32) -> Self::F;
    fn splat(x: f32) -> Self::F;
    fn mul(a: Self::F, b: Self::F) -> Self::F;
    fn add_f(a: Self::F, b: Self::F) -> Self::F;
    fn zero_f() -> Self::F;
    /// `max |x|` over 32 values.
    unsafe fn amax32(x: *const f32) -> f32;
    /// `round_ties_even(x * id)` for 32 values, written as `i16`.
    unsafe fn quantize32(x: *const f32, id: f32, q: *mut i16);
    /// Sign-extends 32 `i8` to `i16`.
    unsafe fn unpack32(src: *const u8, dst: *mut i16);
}

/// Products of at least this many multiply-adds are shared among the threads of [`par`].
const PARALLEL_MIN_MACS: usize = 1 << 20;

fn run<S: Isa>(x: &[f32], m: usize, w: Q8View<'_>, out: &mut [f32], s: &mut Scratch) {
    let (n, k) = (w.rows(), w.cols());
    let kb = k / BLOCK;
    if m == 0 || n == 0 {
        return;
    }
    s.aq.resize(m * k, 0);
    s.ad.resize(m * kb, 0.0);
    for (i, block) in x.chunks_exact(BLOCK).enumerate() {
        // SAFETY: `block` has 32 values and `aq` has room for them (m * k values).
        unsafe {
            let amax = S::amax32(block.as_ptr());
            let d = amax / 127.0;
            let id = if d == 0.0 { 0.0 } else { 1.0 / d };
            S::quantize32(block.as_ptr(), id, s.aq.as_mut_ptr().add(i * BLOCK));
            s.ad[i] = d;
        }
    }
    let threads = par::threads();
    let a = Act {
        aq: &s.aq,
        ad: &s.ad,
        m,
        k,
        kb,
    };
    let dst = Shared(out.as_mut_ptr());
    if threads > 1 && m * n * k >= PARALLEL_MIN_MACS && n > NR {
        let parts = par::parts_of(n, NR, threads);
        par::for_each(parts, &|i| {
            let (mut wq, mut ws) = (Vec::new(), Vec::new());
            // SAFETY: the parts are disjoint ranges of whole groups of columns, so the tasks
            // write disjoint elements of `out`, which outlives the call.
            unsafe { columns::<S>(&a, w, dst, par::range(n, NR, parts, i), &mut wq, &mut ws) };
        });
    } else {
        // SAFETY: one caller writes every column of `out`.
        unsafe { columns::<S>(&a, w, dst, 0..n, &mut s.wq, &mut s.ws) };
    }
}

/// Quantized activations of a product.
struct Act<'a> {
    aq: &'a [i16],
    ad: &'a [f32],
    m: usize,
    k: usize,
    kb: usize,
}

/// Output columns `cols` (a range of whole groups of [`NR`], except at the end) of the product,
/// for all tokens, in the order of the single-threaded loop.
///
/// Safety: `out` points to `m * n` values, and no one else writes these columns meanwhile.
unsafe fn columns<S: Isa>(
    a: &Act<'_>,
    w: Q8View<'_>,
    out: Shared<f32>,
    cols: std::ops::Range<usize>,
    wq: &mut Vec<i16>,
    ws: &mut Vec<f32>,
) {
    let (n, kb, m) = (w.rows(), a.kb, a.m);
    wq.resize(kb * NR * BLOCK, 0);
    ws.resize(kb * NR, 0.0);
    for t0 in (0..m).step_by(CHUNK) {
        let t1 = (t0 + CHUNK).min(m);
        for g in cols.clone().step_by(NR) {
            let width = NR.min(n - g);
            for c in 0..NR {
                if c < width {
                    let row = w.row(g + c);
                    for b in 0..kb {
                        let blk = &row[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
                        ws[b * NR + c] = scale(blk);
                        // SAFETY: 32 bytes after the scale; 32 values of room in `wq`.
                        unsafe {
                            S::unpack32(
                                blk[2..].as_ptr(),
                                wq.as_mut_ptr().add((b * NR + c) * BLOCK),
                            );
                        }
                    }
                } else {
                    for b in 0..kb {
                        ws[b * NR + c] = 0.0;
                        wq[(b * NR + c) * BLOCK..(b * NR + c + 1) * BLOCK].fill(0);
                    }
                }
            }
            let packed = Packed { a, wq, ws };
            let mut t = t0;
            while t + 2 <= t1 {
                // SAFETY: rows t and t + 1 exist; the weights hold kb blocks of 4 columns;
                // the columns g..g + width are ours.
                unsafe {
                    let acc = tile::<S, 2>(&packed, [t, t + 1]);
                    write(&acc, out, n, [t, t + 1], g, width);
                }
                t += 2;
            }
            if t < t1 {
                // SAFETY: as above, for one row.
                unsafe {
                    let acc = tile::<S, 1>(&packed, [t]);
                    write(&acc, out, n, [t], g, width);
                }
            }
        }
    }
}

/// What a tile reads: the activations and 4 unpacked columns of weights.
struct Packed<'a> {
    a: &'a Act<'a>,
    wq: &'a [i16],
    ws: &'a [f32],
}

/// Safety: `out` points to `m * n` values whose columns `g..g + cols` of these rows are ours.
unsafe fn write<F: Copy + Lanes, const R: usize>(
    acc: &[F; R],
    out: Shared<f32>,
    n: usize,
    rows: [usize; R],
    g: usize,
    cols: usize,
) {
    for (a, &t) in acc.iter().zip(&rows) {
        let v = a.lanes();
        // SAFETY: see above.
        let dst = unsafe { std::slice::from_raw_parts_mut(out.0.add(t * n + g), cols) };
        dst.copy_from_slice(&v[..cols]);
    }
}

/// Reads the 4 lanes of an `f32` vector.
trait Lanes {
    fn lanes(self) -> [f32; 4];
}

/// One tile: `R` tokens x 4 columns, all blocks. Returns one `f32x4` per token.
///
/// Safety: the rows exist in the activations, and the weights hold `kb` packed blocks.
#[inline(always)]
unsafe fn tile<S: Isa, const R: usize>(p: &Packed<'_>, rows: [usize; R]) -> [S::F; R] {
    let (k, kb) = (p.a.k, p.a.kb);
    let a: [*const i16; R] = rows.map(|t| unsafe { p.a.aq.as_ptr().add(t * k) });
    let ad: [*const f32; R] = rows.map(|t| unsafe { p.a.ad.as_ptr().add(t * kb) });
    let wq = p.wq.as_ptr();
    let ws = p.ws.as_ptr();
    let mut acc = [S::zero_f(); R];
    for b in 0..kb {
        unsafe {
            let wb = wq.add(b * NR * BLOCK);
            // Chunk 0 initialises the integer sums, chunks 1..4 add to them.
            let av: [S::H; R] = a.map(|p| S::load_h(p.add(b * BLOCK)));
            let w0 = [
                S::load_h(wb),
                S::load_h(wb.add(BLOCK)),
                S::load_h(wb.add(2 * BLOCK)),
                S::load_h(wb.add(3 * BLOCK)),
            ];
            let mut sum: [[S::I; NR]; R] = av.map(|x| w0.map(|w| S::dot(x, w)));
            for j in 1..4 {
                let av: [S::H; R] = a.map(|p| S::load_h(p.add(b * BLOCK + j * 8)));
                for c in 0..NR {
                    let wv = S::load_h(wb.add(c * BLOCK + j * 8));
                    for r in 0..R {
                        sum[r][c] = S::add_i(sum[r][c], S::dot(av[r], wv));
                    }
                }
            }
            let wsv = S::load_f(ws.add(b * NR));
            for r in 0..R {
                let total = S::reduce4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
                let sc = S::mul(wsv, S::splat(*ad[r].add(b)));
                acc[r] = S::add_f(acc[r], S::mul(S::to_f(total), sc));
            }
        }
    }
    acc
}

mod portable {
    use super::{Isa, Lanes};

    pub struct Portable;

    impl Lanes for [f32; 4] {
        fn lanes(self) -> [f32; 4] {
            self
        }
    }

    impl Isa for Portable {
        type H = [i16; 8];
        type I = [i32; 4];
        type F = [f32; 4];
        unsafe fn load_h(p: *const i16) -> [i16; 8] {
            unsafe { p.cast::<[i16; 8]>().read_unaligned() }
        }
        fn dot(a: [i16; 8], b: [i16; 8]) -> [i32; 4] {
            std::array::from_fn(|i| {
                i32::from(a[2 * i]) * i32::from(b[2 * i])
                    + i32::from(a[2 * i + 1]) * i32::from(b[2 * i + 1])
            })
        }
        fn add_i(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
            std::array::from_fn(|i| a[i] + b[i])
        }
        fn reduce4(a: [i32; 4], b: [i32; 4], c: [i32; 4], d: [i32; 4]) -> [i32; 4] {
            [a, b, c, d].map(|v| v.iter().sum())
        }
        fn to_f(a: [i32; 4]) -> [f32; 4] {
            a.map(|v| v as f32)
        }
        unsafe fn load_f(p: *const f32) -> [f32; 4] {
            unsafe { p.cast::<[f32; 4]>().read_unaligned() }
        }
        fn splat(x: f32) -> [f32; 4] {
            [x; 4]
        }
        fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
            std::array::from_fn(|i| a[i] * b[i])
        }
        fn add_f(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
            std::array::from_fn(|i| a[i] + b[i])
        }
        fn zero_f() -> [f32; 4] {
            [0.0; 4]
        }
        unsafe fn amax32(x: *const f32) -> f32 {
            let x = unsafe { std::slice::from_raw_parts(x, 32) };
            x.iter().fold(0f32, |a, v| a.max(v.abs()))
        }
        unsafe fn quantize32(x: *const f32, id: f32, q: *mut i16) {
            for i in 0..32 {
                unsafe { *q.add(i) = (*x.add(i) * id).round_ties_even() as i16 };
            }
        }
        unsafe fn unpack32(src: *const u8, dst: *mut i16) {
            for i in 0..32 {
                unsafe { *dst.add(i) = i16::from((*src.add(i)).cast_signed()) };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use super::{Isa, Lanes};
    use std::arch::x86_64::{
        __m128, __m128i, _mm_add_epi32, _mm_add_ps, _mm_andnot_ps, _mm_cvtepi32_ps,
        _mm_cvtps_epi32, _mm_cvtss_f32, _mm_loadu_ps, _mm_loadu_si128, _mm_madd_epi16, _mm_max_ps,
        _mm_movehl_ps, _mm_mul_ps, _mm_packs_epi32, _mm_set1_ps, _mm_setzero_ps, _mm_shuffle_ps,
        _mm_srai_epi16, _mm_storeu_ps, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpackhi_epi32,
        _mm_unpackhi_epi64, _mm_unpacklo_epi8, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    };

    pub struct Sse2;

    impl Lanes for __m128 {
        fn lanes(self) -> [f32; 4] {
            let mut v = [0f32; 4];
            // SAFETY: 4 floats of room.
            unsafe { _mm_storeu_ps(v.as_mut_ptr(), self) };
            v
        }
    }

    // The intrinsics are `unsafe` to call outside a `#[target_feature]` function, although SSE2
    // is part of the x86_64 baseline; the pointer arguments are checked by the callers.
    impl Isa for Sse2 {
        type H = __m128i;
        type I = __m128i;
        type F = __m128;
        #[inline(always)]
        unsafe fn load_h(p: *const i16) -> __m128i {
            unsafe { _mm_loadu_si128(p.cast()) }
        }
        #[inline(always)]
        fn dot(a: __m128i, b: __m128i) -> __m128i {
            unsafe { _mm_madd_epi16(a, b) }
        }
        #[inline(always)]
        fn add_i(a: __m128i, b: __m128i) -> __m128i {
            unsafe { _mm_add_epi32(a, b) }
        }
        #[inline(always)]
        fn reduce4(a: __m128i, b: __m128i, c: __m128i, d: __m128i) -> __m128i {
            unsafe {
                let u0 = _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
                let u1 = _mm_add_epi32(_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
                _mm_add_epi32(_mm_unpacklo_epi64(u0, u1), _mm_unpackhi_epi64(u0, u1))
            }
        }
        #[inline(always)]
        fn to_f(a: __m128i) -> __m128 {
            unsafe { _mm_cvtepi32_ps(a) }
        }
        #[inline(always)]
        unsafe fn load_f(p: *const f32) -> __m128 {
            unsafe { _mm_loadu_ps(p) }
        }
        #[inline(always)]
        fn splat(x: f32) -> __m128 {
            unsafe { _mm_set1_ps(x) }
        }
        #[inline(always)]
        fn mul(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_mul_ps(a, b) }
        }
        #[inline(always)]
        fn add_f(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_add_ps(a, b) }
        }
        #[inline(always)]
        fn zero_f() -> __m128 {
            unsafe { _mm_setzero_ps() }
        }
        #[inline(always)]
        unsafe fn amax32(x: *const f32) -> f32 {
            unsafe {
                let sign = _mm_set1_ps(-0.0);
                let mut m = _mm_setzero_ps();
                for i in 0..8 {
                    m = _mm_max_ps(m, _mm_andnot_ps(sign, _mm_loadu_ps(x.add(4 * i))));
                }
                let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
                _mm_cvtss_f32(_mm_max_ps(m, _mm_shuffle_ps::<0b01>(m, m)))
            }
        }
        #[inline(always)]
        unsafe fn quantize32(x: *const f32, id: f32, q: *mut i16) {
            unsafe {
                let id = _mm_set1_ps(id);
                for i in 0..4 {
                    // cvtps2dq rounds to nearest even (the default MXCSR mode).
                    let a = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x.add(8 * i)), id));
                    let b = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x.add(8 * i + 4)), id));
                    _mm_storeu_si128(q.add(8 * i).cast(), _mm_packs_epi32(a, b));
                }
            }
        }
        #[inline(always)]
        unsafe fn unpack32(src: *const u8, dst: *mut i16) {
            unsafe {
                for i in 0..2 {
                    let v = _mm_loadu_si128(src.add(16 * i).cast());
                    let lo = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(v, v));
                    let hi = _mm_srai_epi16::<8>(_mm_unpackhi_epi8(v, v));
                    _mm_storeu_si128(dst.add(16 * i).cast(), lo);
                    _mm_storeu_si128(dst.add(16 * i + 8).cast(), hi);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::{Isa, Lanes};
    use core::arch::wasm32::{
        f32x4_abs, f32x4_add, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_mul, f32x4_nearest,
        f32x4_pmax, f32x4_splat, i16x8_extend_high_i8x16, i16x8_extend_low_i8x16,
        i16x8_narrow_i32x4, i32x4_add, i32x4_dot_i16x8, i32x4_shuffle, i32x4_trunc_sat_f32x4,
        i64x2_shuffle, v128, v128_load, v128_store,
    };

    pub struct Wasm;

    /// `f32x4` with its own type, so that `Lanes` can tell it from the integer vectors.
    #[derive(Clone, Copy)]
    pub struct F(v128);

    impl Lanes for F {
        fn lanes(self) -> [f32; 4] {
            [
                f32x4_extract_lane::<0>(self.0),
                f32x4_extract_lane::<1>(self.0),
                f32x4_extract_lane::<2>(self.0),
                f32x4_extract_lane::<3>(self.0),
            ]
        }
    }

    impl Isa for Wasm {
        type H = v128;
        type I = v128;
        type F = F;
        #[inline(always)]
        unsafe fn load_h(p: *const i16) -> v128 {
            unsafe { v128_load(p.cast()) }
        }
        #[inline(always)]
        fn dot(a: v128, b: v128) -> v128 {
            i32x4_dot_i16x8(a, b)
        }
        #[inline(always)]
        fn add_i(a: v128, b: v128) -> v128 {
            i32x4_add(a, b)
        }
        #[inline(always)]
        fn reduce4(a: v128, b: v128, c: v128, d: v128) -> v128 {
            let u0 = i32x4_add(
                i32x4_shuffle::<0, 4, 1, 5>(a, b),
                i32x4_shuffle::<2, 6, 3, 7>(a, b),
            );
            let u1 = i32x4_add(
                i32x4_shuffle::<0, 4, 1, 5>(c, d),
                i32x4_shuffle::<2, 6, 3, 7>(c, d),
            );
            i32x4_add(i64x2_shuffle::<0, 2>(u0, u1), i64x2_shuffle::<1, 3>(u0, u1))
        }
        #[inline(always)]
        fn to_f(a: v128) -> F {
            F(f32x4_convert_i32x4(a))
        }
        #[inline(always)]
        unsafe fn load_f(p: *const f32) -> F {
            F(unsafe { v128_load(p.cast()) })
        }
        #[inline(always)]
        fn splat(x: f32) -> F {
            F(f32x4_splat(x))
        }
        #[inline(always)]
        fn mul(a: F, b: F) -> F {
            F(f32x4_mul(a.0, b.0))
        }
        #[inline(always)]
        fn add_f(a: F, b: F) -> F {
            F(f32x4_add(a.0, b.0))
        }
        #[inline(always)]
        fn zero_f() -> F {
            F(f32x4_splat(0.0))
        }
        #[inline(always)]
        unsafe fn amax32(x: *const f32) -> f32 {
            let mut m = f32x4_splat(0.0);
            for i in 0..8 {
                m = f32x4_pmax(m, f32x4_abs(unsafe { v128_load(x.add(4 * i).cast()) }));
            }
            let l = F(m).lanes();
            l[0].max(l[1]).max(l[2].max(l[3]))
        }
        #[inline(always)]
        unsafe fn quantize32(x: *const f32, id: f32, q: *mut i16) {
            let id = f32x4_splat(id);
            for i in 0..4 {
                unsafe {
                    let a = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                        v128_load(x.add(8 * i).cast()),
                        id,
                    )));
                    let b = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                        v128_load(x.add(8 * i + 4).cast()),
                        id,
                    )));
                    v128_store(q.add(8 * i).cast(), i16x8_narrow_i32x4(a, b));
                }
            }
        }
        #[inline(always)]
        unsafe fn unpack32(src: *const u8, dst: *mut i16) {
            for i in 0..2 {
                unsafe {
                    let v = v128_load(src.add(16 * i).cast());
                    v128_store(dst.add(16 * i).cast(), i16x8_extend_low_i8x16(v));
                    v128_store(dst.add(16 * i + 8).cast(), i16x8_extend_high_i8x16(v));
                }
            }
        }
    }
}
