//! C ABI of the projections: principal components, t-SNE, UMAP, `PaCMAP`, Procrustes
//! alignment, out-of-sample placement and quality (see docs/ABI.md and docs/PROJECTIONS.md).
//!
//! Options travel as an array of `f64` where NaN means "default". Outputs are `n * out_dims`
//! `f32` written at a pointer allocated by the host. Functions return 1, or 0 on failure with
//! the message at `sa_last_error_ptr()`.

use super::{fail, slice, with_csr};
use semantic_atlas_engine::knn::VectorSet;
use semantic_atlas_engine::projection::{self, PacmapOptions, TsneOptions, UmapOptions};

const UNKNOWN_MATRIX: &str = "unknown matrix handle";

/// Writes `values` at `out` (the host allocated `values.len()` values) and returns 1.
///
/// Safety: `out` must point to `values.len()` writable `f32`.
unsafe fn write(out: *mut f32, values: &[f32]) -> u32 {
    if !values.is_empty() {
        unsafe { std::slice::from_raw_parts_mut(out, values.len()) }.copy_from_slice(values);
    }
    1
}

/// Option `i` of `params`, `None` when NaN.
fn opt(params: &[f64], i: usize) -> Option<f64> {
    params.get(i).copied().filter(|v| !v.is_nan())
}

fn count(params: &[f64], i: usize) -> Option<usize> {
    opt(params, i).map(|v| v.max(0.0) as usize)
}

/// Optional `n * m` starting positions (null pointer: none).
///
/// Safety: `init` is null or points to `len` values.
unsafe fn init_of(init: *const f32, len: usize) -> Option<Vec<f32>> {
    if init.is_null() {
        None
    } else {
        Some(unsafe { slice(init, len) }.to_vec())
    }
}

/// Principal component scores of `n x dims` vectors on `out_dims` components.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_pca(
    vectors: *const f32,
    n: u32,
    dims: u32,
    out_dims: u32,
    seed: u32,
    out: *mut f32,
) -> u32 {
    let data = unsafe { slice(vectors, n as usize * dims as usize) };
    match VectorSet::new(data, n as usize, dims as usize)
        .and_then(|v| projection::pca(&v, out_dims as usize, seed))
    {
        Ok(y) => unsafe { write(out, &y) },
        Err(e) => fail(&e),
    }
}

/// t-SNE of the kNN matrix `knn`. `params` (10 `f64`, NaN = default): `out_dims, perplexity,
/// iterations, early_exaggeration, exaggeration_iterations, learning_rate, theta, seed,
/// warm_start (0/1), unused`. `init`: null or `n * out_dims` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_tsne(
    knn: u32,
    params: *const f64,
    init: *const f32,
    out: *mut f32,
) -> u32 {
    let p = unsafe { slice(params, 10) };
    let out_dims = count(p, 0).unwrap_or(2);
    let result = with_csr(knn, |g| {
        let defaults = TsneOptions::default();
        let options = TsneOptions {
            out_dims,
            perplexity: opt(p, 1),
            iterations: count(p, 2),
            early_exaggeration: opt(p, 3).unwrap_or(defaults.early_exaggeration),
            exaggeration_iterations: count(p, 4),
            learning_rate: opt(p, 5),
            theta: opt(p, 6).unwrap_or(defaults.theta),
            seed: opt(p, 7).map_or(0, |s| s as u32),
            init: unsafe { init_of(init, g.n() * out_dims) },
            warm_start: opt(p, 8).is_some_and(|w| w != 0.0),
        };
        projection::tsne(g, &options)
    });
    match result {
        None => fail(&UNKNOWN_MATRIX),
        Some(Ok(y)) => unsafe { write(out, &y) },
        Some(Err(e)) => fail(&e),
    }
}

/// UMAP of the kNN matrix `knn`. `params` (10 `f64`, NaN = default): `out_dims, min_dist,
/// spread, epochs, negative_sample_rate, learning_rate, repulsion, seed, warm_start (0/1),
/// unused`. `init`: null or `n * out_dims` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_umap(
    knn: u32,
    params: *const f64,
    init: *const f32,
    out: *mut f32,
) -> u32 {
    let p = unsafe { slice(params, 10) };
    let out_dims = count(p, 0).unwrap_or(2);
    let result = with_csr(knn, |g| {
        let defaults = UmapOptions::default();
        let options = UmapOptions {
            out_dims,
            min_dist: opt(p, 1).unwrap_or(defaults.min_dist),
            spread: opt(p, 2).unwrap_or(defaults.spread),
            epochs: count(p, 3),
            negative_sample_rate: count(p, 4).unwrap_or(defaults.negative_sample_rate),
            learning_rate: opt(p, 5),
            repulsion: opt(p, 6).unwrap_or(defaults.repulsion),
            seed: opt(p, 7).map_or(0, |s| s as u32),
            init: unsafe { init_of(init, g.n() * out_dims) },
            warm_start: opt(p, 8).is_some_and(|w| w != 0.0),
        };
        projection::umap(g, &options)
    });
    match result {
        None => fail(&UNKNOWN_MATRIX),
        Some(Ok(y)) => unsafe { write(out, &y) },
        Some(Err(e)) => fail(&e),
    }
}

/// `PaCMAP` of `n x dims` vectors. `params` (10 `f64`, NaN = default): `out_dims, n_neighbors,
/// mn_ratio, fp_ratio, iterations, learning_rate, seed, warm_start (0/1), unused, unused`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_pacmap(
    vectors: *const f32,
    n: u32,
    dims: u32,
    params: *const f64,
    init: *const f32,
    out: *mut f32,
) -> u32 {
    let p = unsafe { slice(params, 10) };
    let out_dims = count(p, 0).unwrap_or(2);
    let defaults = PacmapOptions::default();
    let options = PacmapOptions {
        out_dims,
        n_neighbors: count(p, 1).unwrap_or(defaults.n_neighbors),
        mn_ratio: opt(p, 2).unwrap_or(defaults.mn_ratio),
        fp_ratio: opt(p, 3).unwrap_or(defaults.fp_ratio),
        iterations: count(p, 4),
        learning_rate: opt(p, 5),
        seed: opt(p, 6).map_or(0, |s| s as u32),
        init: unsafe { init_of(init, n as usize * out_dims) },
        warm_start: opt(p, 7).is_some_and(|w| w != 0.0),
    };
    let data = unsafe { slice(vectors, n as usize * dims as usize) };
    match VectorSet::new(data, n as usize, dims as usize)
        .and_then(|v| projection::pacmap(&v, &options))
    {
        Ok(y) => unsafe { write(out, &y) },
        Err(e) => fail(&e),
    }
}

/// `moving` aligned on `reference` (both `n * out_dims`); `weights`: null or `n` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_procrustes(
    reference: *const f32,
    moving: *const f32,
    n: u32,
    out_dims: u32,
    weights: *const f32,
    out: *mut f32,
) -> u32 {
    let len = n as usize * out_dims as usize;
    let target = unsafe { slice(reference, len) };
    let source = unsafe { slice(moving, len) };
    let weights = if weights.is_null() {
        None
    } else {
        Some(unsafe { slice(weights, n as usize) })
    };
    match projection::procrustes(target, source, n as usize, out_dims as usize, weights) {
        Ok(y) => unsafe { write(out, &y) },
        Err(e) => fail(&e),
    }
}

/// Trustworthiness, continuity, kNN preservation and number of evaluated points (4 `f64` at
/// `out`) of `embedding` for `vectors`; `sample` 0 evaluates every point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_projection_quality(
    vectors: *const f32,
    n: u32,
    dims: u32,
    embedding: *const f32,
    out_dims: u32,
    k: u32,
    sample: u32,
    seed: u32,
    out: *mut f64,
) -> u32 {
    let data = unsafe { slice(vectors, n as usize * dims as usize) };
    let y = unsafe { slice(embedding, n as usize * out_dims as usize) };
    let sample = (sample > 0).then_some(sample as usize);
    match VectorSet::new(data, n as usize, dims as usize).and_then(|v| {
        projection::projection_quality(&v, y, out_dims as usize, k as usize, sample, seed)
    }) {
        Ok(q) => {
            let values = [
                q.trustworthiness,
                q.continuity,
                q.knn_preservation,
                q.evaluated as f64,
            ];
            unsafe { std::slice::from_raw_parts_mut(out, 4) }.copy_from_slice(&values);
            1
        }
        Err(e) => fail(&e),
    }
}

/// Places the nodes with `placed[i] == 0` among their placed kNN neighbours.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_place_among(
    knn: u32,
    out_dims: u32,
    positions: *const f32,
    placed: *const u8,
    seed: u32,
    out: *mut f32,
) -> u32 {
    let result = with_csr(knn, |g| {
        let n = g.n();
        let y = unsafe { slice(positions, n * out_dims as usize) };
        let flags: Vec<bool> = unsafe { slice(placed, n) }
            .iter()
            .map(|&b| b != 0)
            .collect();
        projection::place_among(g, out_dims as usize, y, &flags, seed)
    });
    match result {
        None => fail(&UNKNOWN_MATRIX),
        Some(Ok(y)) => unsafe { write(out, &y) },
        Some(Err(e)) => fail(&e),
    }
}
