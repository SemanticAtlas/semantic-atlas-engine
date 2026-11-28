//! Exact k nearest neighbours of L2-normalised vectors, where the cosine similarity is the dot
//! product.
//!
//! Each node gets its `k` most similar other nodes, sorted by decreasing similarity; ties are
//! broken by the lower index, so the lists do not depend on the order of the computation. The
//! search visits every pair once (`n (n - 1) / 2` dot products): blocks of 32 query rows against
//! blocks of 128 candidate rows, with a 2 x 4 tile of dot products in the inner loop, which keeps
//! the rows in cache. Each similarity is offered to both nodes of the pair.
//!
//! Every dot product follows one fixed order: four lane sums over the coordinates `4t + l`,
//! reduced as `(l0 + l1) + (l2 + l3)`, then the remaining coordinates added one by one. The
//! portable path, the WebAssembly `simd128` path (`f32x4`) and the native SSE2 path compute exactly
//! these operations, so
//! they give the same bits as [`dot`], and `dot(a, b) == dot(b, a)` bit for bit: the kNN lists are
//! identical natively and in WebAssembly, and a symmetrised graph has equal weights both ways.
//!
//! [`NeighbourSearch`] is the interface an approximate index (HNSW) can implement later; the
//! measures downstream only need [`KnnLists`] or the directed graph.
// Ties between similarities are exact comparisons on purpose.
#![allow(clippy::float_cmp)]
// Mathematical notation (i, j, k, n, s, w...), as in the papers cited.
#![allow(clippy::many_single_char_names)]

use crate::graph::Csr;
use crate::measure::{MeasureError, check_len};

/// Rows of query vectors per block.
const QB: usize = 32;
/// Rows of candidate vectors per block (128 rows of 384 `f32` = 192 KiB, in L2).
const CB: usize = 128;

/// A set of `n` vectors of `dims` coordinates, stored row by row.
#[derive(Debug, Clone, Copy)]
pub struct VectorSet<'a> {
    data: &'a [f32],
    n: usize,
    dims: usize,
}

impl<'a> VectorSet<'a> {
    /// Wraps `data` (`n * dims` values, row-major).
    ///
    /// # Errors
    /// If `dims` is 0, the length is not `n * dims`, a value is not finite, or `n` does not fit
    /// in `u32`.
    pub fn new(data: &'a [f32], n: usize, dims: usize) -> Result<Self, MeasureError> {
        if dims == 0 {
            return Err(MeasureError::InvalidParameter("dims must be positive"));
        }
        if u32::try_from(n).is_err() || n == u32::MAX as usize {
            return Err(MeasureError::TooLarge);
        }
        let expected = n.checked_mul(dims).ok_or(MeasureError::TooLarge)?;
        check_len("vectors", expected, data.len())?;
        if data.iter().any(|x| !x.is_finite()) {
            return Err(MeasureError::NonFinite("vector coordinates"));
        }
        Ok(Self { data, n, dims })
    }

    /// Number of vectors.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Number of coordinates.
    #[must_use]
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Vector `i`.
    ///
    /// # Panics
    /// If `i >= n`.
    #[must_use]
    pub fn row(&self, i: usize) -> &'a [f32] {
        &self.data[i * self.dims..(i + 1) * self.dims]
    }

    /// All coordinates, row-major.
    #[must_use]
    pub fn data(&self) -> &'a [f32] {
        self.data
    }
}

/// Dot product in the canonical order of the engine (see the module documentation).
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let chunks = len / 4;
    let mut acc = [0.0f32; 4];
    for c in 0..chunks {
        for (l, s) in acc.iter_mut().enumerate() {
            *s += a[4 * c + l] * b[4 * c + l];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for t in 4 * chunks..len {
        s += a[t] * b[t];
    }
    s
}

/// `k` for a graph of `n` nodes: `round(sqrt(n))` clamped to `[5, 15]`.
#[must_use]
pub fn default_k(n: usize) -> usize {
    ((n as f64).sqrt().round() as usize).clamp(5, 15)
}

/// Implementation of the dot-product kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// Plain Rust emulating the four vector lanes (any target).
    Portable,
    /// WebAssembly `simd128` (`f32x4`).
    Simd128,
    /// `x86_64` SSE2 (baseline on every `x86_64` CPU), for native builds.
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

/// k nearest neighbours of every node: `n` rows of `k` entries, by decreasing similarity, ties
/// broken by the lower index.
#[derive(Debug, Clone, PartialEq)]
pub struct KnnLists {
    n: usize,
    k: usize,
    ids: Vec<u32>,
    sims: Vec<f32>,
}

impl KnnLists {
    /// Lists computed elsewhere (an approximate index, a saved state): `ids` and `sims` hold
    /// `n * k` values, row by row.
    ///
    /// # Errors
    /// If the lengths differ from `n * k`, an index is out of range, equals its own row or is
    /// repeated in a row, or a similarity is not finite.
    pub fn from_parts(
        n: usize,
        k: usize,
        ids: Vec<u32>,
        sims: Vec<f32>,
    ) -> Result<Self, MeasureError> {
        let expected = n.checked_mul(k).ok_or(MeasureError::TooLarge)?;
        check_len("neighbour ids", expected, ids.len())?;
        check_len("similarities", expected, sims.len())?;
        if sims.iter().any(|s| !s.is_finite()) {
            return Err(MeasureError::NonFinite("similarities"));
        }
        let mut row = Vec::with_capacity(k);
        for i in 0..n {
            row.clear();
            row.extend_from_slice(&ids[i * k..(i + 1) * k]);
            if row.iter().any(|&j| j as usize >= n || j as usize == i) {
                return Err(MeasureError::InvalidParameter(
                    "neighbour index out of range or equal to its own node",
                ));
            }
            row.sort_unstable();
            if row.windows(2).any(|p| p[0] == p[1]) {
                return Err(MeasureError::InvalidParameter(
                    "repeated neighbour in a row",
                ));
            }
        }
        Ok(Self { n, k, ids, sims })
    }

    /// Number of nodes.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Neighbours per node (`min(k, n - 1)` for an exact search).
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// All neighbour indices, row by row.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// All similarities, row by row.
    #[must_use]
    pub fn similarities(&self) -> &[f32] {
        &self.sims
    }

    /// Neighbours of node `i`, most similar first.
    ///
    /// # Panics
    /// If `i >= n`.
    #[must_use]
    pub fn neighbours(&self, i: usize) -> &[u32] {
        &self.ids[i * self.k..(i + 1) * self.k]
    }

    /// Similarities of the neighbours of node `i`.
    ///
    /// # Panics
    /// If `i >= n`.
    #[must_use]
    pub fn similarities_of(&self, i: usize) -> &[f32] {
        &self.sims[i * self.k..(i + 1) * self.k]
    }

    /// Directed kNN graph: `i -> j` for each neighbour `j` of `i`, weighted by the similarity.
    ///
    /// # Panics
    /// Never: the lists are valid by construction.
    #[must_use]
    pub fn to_csr(&self) -> Csr {
        let rows: Vec<u32> = (0..self.n as u32)
            .flat_map(|i| std::iter::repeat_n(i, self.k))
            .collect();
        Csr::from_triplets(self.n, &rows, &self.ids, &self.sims)
            .expect("kNN lists are valid triplets")
    }

    /// Symmetric kNN graph, see [`symmetrize`].
    #[must_use]
    pub fn symmetric(&self, mode: Symmetrization) -> Csr {
        symmetrize(&self.to_csr(), mode)
    }
}

/// How a directed graph is made undirected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Symmetrization {
    /// `i - j` when `i -> j` or `j -> i`; weight `max(w_ij, w_ji)`.
    Union,
    /// `i - j` when `i -> j` and `j -> i` (mutual neighbours); weight `min(w_ij, w_ji)`.
    Mutual,
}

/// Undirected version of a directed graph, self-loops removed. For a kNN graph both directions
/// carry the same similarity, so union and mutual keep it unchanged.
///
/// # Panics
/// Never: the output triplets come from a valid matrix.
#[must_use]
pub fn symmetrize(g: &Csr, mode: Symmetrization) -> Csr {
    let t = g.transpose();
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    let mut push = |i: usize, j: u32, w: f32| {
        if j as usize != i {
            rows.push(i as u32);
            cols.push(j);
            vals.push(w);
        }
    };
    for i in 0..g.n() {
        let (a, wa) = g.row(i);
        let (b, wb) = t.row(i);
        let (mut p, mut q) = (0, 0);
        while p < a.len() || q < b.len() {
            let (x, y) = (a.get(p).copied(), b.get(q).copied());
            match (x, y) {
                (Some(x), Some(y)) if x == y => {
                    let w = match mode {
                        Symmetrization::Union => wa[p].max(wb[q]),
                        Symmetrization::Mutual => wa[p].min(wb[q]),
                    };
                    push(i, x, w);
                    p += 1;
                    q += 1;
                }
                (Some(x), y) if y.is_none_or(|y| x < y) => {
                    if mode == Symmetrization::Union {
                        push(i, x, wa[p]);
                    }
                    p += 1;
                }
                (_, Some(y)) => {
                    if mode == Symmetrization::Union {
                        push(i, y, wb[q]);
                    }
                    q += 1;
                }
                _ => break,
            }
        }
    }
    Csr::from_triplets(g.n(), &rows, &cols, &vals).expect("symmetrised triplets are valid")
}

/// Computes the kNN lists of a vector set. Implemented by [`ExactSearch`]; an approximate
/// index can implement it later.
pub trait NeighbourSearch {
    /// The `k` nearest neighbours of every vector of `vectors`, self excluded.
    ///
    /// # Errors
    /// If `k` is 0.
    fn all_knn(&self, vectors: &VectorSet<'_>, k: usize) -> Result<KnnLists, MeasureError>;
}

/// Exact search over every pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactSearch {
    path: Path,
}

impl Default for ExactSearch {
    fn default() -> Self {
        Self { path: Path::best() }
    }
}

impl ExactSearch {
    /// Exact search with a given kernel path (for tests and benchmarks).
    #[must_use]
    pub fn with_path(path: Path) -> Self {
        Self { path }
    }
}

impl NeighbourSearch for ExactSearch {
    fn all_knn(&self, vectors: &VectorSet<'_>, k: usize) -> Result<KnnLists, MeasureError> {
        if k == 0 {
            return Err(MeasureError::InvalidParameter("k must be positive"));
        }
        let n = vectors.n();
        let k = k.min(n.saturating_sub(1));
        let mut top = TopK::new(n, k);
        if k > 0 {
            search(self.path, vectors, &mut top);
        }
        Ok(top.into_lists())
    }
}

/// Bounded lists of the best `(similarity, index)` per row, kept sorted.
struct TopK {
    n: usize,
    k: usize,
    ids: Vec<u32>,
    sims: Vec<f32>,
    len: Vec<u32>,
}

impl TopK {
    fn new(n: usize, k: usize) -> Self {
        Self {
            n,
            k,
            ids: vec![0; n * k],
            sims: vec![0.0; n * k],
            len: vec![0; n],
        }
    }

    /// `(s, j)` ranks before `(t, m)`: higher similarity, then lower index.
    fn before(s: f32, j: u32, t: f32, m: u32) -> bool {
        s > t || (s == t && j < m)
    }

    #[inline]
    fn offer(&mut self, i: usize, j: u32, s: f32) {
        let k = self.k;
        let base = i * k;
        let len = self.len[i] as usize;
        if len == k {
            let (t, m) = (self.sims[base + k - 1], self.ids[base + k - 1]);
            if !Self::before(s, j, t, m) {
                return;
            }
        }
        // Insertion: shift the worse entries one place right.
        let mut p = len.min(k - 1);
        while p > 0 && Self::before(s, j, self.sims[base + p - 1], self.ids[base + p - 1]) {
            self.sims[base + p] = self.sims[base + p - 1];
            self.ids[base + p] = self.ids[base + p - 1];
            p -= 1;
        }
        self.sims[base + p] = s;
        self.ids[base + p] = j;
        if len < k {
            self.len[i] += 1;
        }
    }

    fn into_lists(self) -> KnnLists {
        KnnLists {
            n: self.n,
            k: self.k,
            ids: self.ids,
            sims: self.sims,
        }
    }
}

/// Visits every pair `i < j` once and offers the similarity to both rows.
fn search(path: Path, v: &VectorSet<'_>, top: &mut TopK) {
    let n = v.n();
    for ib in (0..n).step_by(QB) {
        let iend = (ib + QB).min(n);
        for jb in (ib..n).step_by(CB) {
            let jend = (jb + CB).min(n);
            let mut i = ib;
            while i < iend {
                // An odd last row is paired with itself; its duplicate results are ignored.
                let i1 = if i + 1 < iend { i + 1 } else { i };
                let mut j = jb.max(i + 1);
                while j < jend {
                    let c = [
                        j,
                        (j + 1).min(jend - 1),
                        (j + 2).min(jend - 1),
                        (j + 3).min(jend - 1),
                    ];
                    let r = tile(path, v, [i, i1], c);
                    for (t, &jj) in c.iter().enumerate() {
                        if j + t >= jend {
                            break;
                        }
                        let jj32 = jj as u32;
                        if i < jj {
                            top.offer(i, jj32, r[0][t]);
                            top.offer(jj, i as u32, r[0][t]);
                        }
                        if i1 != i && i1 < jj {
                            top.offer(i1, jj32, r[1][t]);
                            top.offer(jj, i1 as u32, r[1][t]);
                        }
                    }
                    j += 4;
                }
                i += 2;
            }
        }
    }
}

/// Dot products of 2 query rows with 4 candidate rows, in the canonical order.
fn tile(path: Path, v: &VectorSet<'_>, q: [usize; 2], c: [usize; 4]) -> [[f32; 4]; 2] {
    let rows_q = [v.row(q[0]), v.row(q[1])];
    let rows_c = [v.row(c[0]), v.row(c[1]), v.row(c[2]), v.row(c[3])];
    let dims = v.dims();
    let chunks = dims / 4;
    let mut out = match path {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Path::Simd128 => unsafe { simd::tile(rows_q, rows_c, chunks) },
        #[cfg(target_arch = "x86_64")]
        Path::Sse2 => unsafe { sse2::tile(rows_q, rows_c, chunks) },
        _ => tile_portable(rows_q, rows_c, chunks),
    };
    for (a, qa) in out.iter_mut().zip(rows_q) {
        for (s, cb) in a.iter_mut().zip(rows_c) {
            for t in 4 * chunks..dims {
                *s += qa[t] * cb[t];
            }
        }
    }
    out
}

/// Lane sums over the first `4 * chunks` coordinates, reduced as `(l0 + l1) + (l2 + l3)`.
fn tile_portable(q: [&[f32]; 2], c: [&[f32]; 4], chunks: usize) -> [[f32; 4]; 2] {
    let mut acc = [[[0.0f32; 4]; 4]; 2];
    for t in 0..chunks {
        let o = 4 * t;
        for (aq, qa) in acc.iter_mut().zip(q) {
            for (ac, cb) in aq.iter_mut().zip(c) {
                for l in 0..4 {
                    ac[l] += qa[o + l] * cb[o + l];
                }
            }
        }
    }
    let mut out = [[0.0f32; 4]; 2];
    for (o, a) in out.iter_mut().zip(acc) {
        for (s, l) in o.iter_mut().zip(a) {
            *s = (l[0] + l[1]) + (l[2] + l[3]);
        }
    }
    out
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    use core::arch::wasm32::{
        f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat, v128, v128_load,
    };

    #[inline]
    fn reduce(v: v128) -> f32 {
        (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
            + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
    }

    /// Same operations as `tile_portable`, four lanes at a time.
    ///
    /// Safety: every row holds at least `4 * chunks` values.
    #[inline]
    #[allow(clippy::cast_ptr_alignment)] // `v128.load` accepts unaligned addresses
    pub(super) unsafe fn tile(q: [&[f32]; 2], c: [&[f32]; 4], chunks: usize) -> [[f32; 4]; 2] {
        let zero = f32x4_splat(0.0);
        let mut a = [[zero; 4]; 2];
        let (q0, q1) = (q[0].as_ptr(), q[1].as_ptr());
        let cp = [c[0].as_ptr(), c[1].as_ptr(), c[2].as_ptr(), c[3].as_ptr()];
        for t in 0..chunks {
            let o = 4 * t;
            // Unaligned loads are allowed by `v128.load`.
            let (x0, x1) = unsafe {
                (
                    v128_load(q0.add(o).cast::<v128>()),
                    v128_load(q1.add(o).cast::<v128>()),
                )
            };
            for (r, &p) in cp.iter().enumerate() {
                let y = unsafe { v128_load(p.add(o).cast::<v128>()) };
                a[0][r] = f32x4_add(a[0][r], f32x4_mul(x0, y));
                a[1][r] = f32x4_add(a[1][r], f32x4_mul(x1, y));
            }
        }
        let mut out = [[0.0f32; 4]; 2];
        for (o, row) in out.iter_mut().zip(a) {
            for (s, v) in o.iter_mut().zip(row) {
                *s = reduce(v);
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::{
        __m128, _mm_add_ps, _mm_cvtss_f32, _mm_loadu_ps, _mm_mul_ps, _mm_setzero_ps, _mm_shuffle_ps,
    };

    #[inline]
    #[target_feature(enable = "sse2")]
    fn reduce(v: __m128) -> f32 {
        // Lanes 0 to 3, reduced as (l0 + l1) + (l2 + l3).
        let l0 = _mm_cvtss_f32(v);
        let l1 = _mm_cvtss_f32(_mm_shuffle_ps::<0b01_01_01_01>(v, v));
        let l2 = _mm_cvtss_f32(_mm_shuffle_ps::<0b10_10_10_10>(v, v));
        let l3 = _mm_cvtss_f32(_mm_shuffle_ps::<0b11_11_11_11>(v, v));
        (l0 + l1) + (l2 + l3)
    }

    /// Same operations as `tile_portable`, four lanes at a time.
    ///
    /// Safety: every row holds at least `4 * chunks` values.
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn tile(q: [&[f32]; 2], c: [&[f32]; 4], chunks: usize) -> [[f32; 4]; 2] {
        let zero = _mm_setzero_ps();
        let mut a = [[zero; 4]; 2];
        let (q0, q1) = (q[0].as_ptr(), q[1].as_ptr());
        let cp = [c[0].as_ptr(), c[1].as_ptr(), c[2].as_ptr(), c[3].as_ptr()];
        for t in 0..chunks {
            let o = 4 * t;
            let (x0, x1) = unsafe { (_mm_loadu_ps(q0.add(o)), _mm_loadu_ps(q1.add(o))) };
            for (r, &p) in cp.iter().enumerate() {
                let y = unsafe { _mm_loadu_ps(p.add(o)) };
                a[0][r] = _mm_add_ps(a[0][r], _mm_mul_ps(x0, y));
                a[1][r] = _mm_add_ps(a[1][r], _mm_mul_ps(x1, y));
            }
        }
        let mut out = [[0.0f32; 4]; 2];
        for (o, row) in out.iter_mut().zip(a) {
            for (s, v) in o.iter_mut().zip(row) {
                *s = reduce(v);
            }
        }
        out
    }
}
