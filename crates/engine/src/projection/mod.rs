//! Low-dimensional maps of note vectors: principal components, t-SNE, UMAP and `PaCMAP`, their
//! alignment (Procrustes), out-of-sample placement and quality measures (trustworthiness,
//! continuity, preservation of the k nearest neighbours).
//!
//! Every embedding is a row-major `Vec<f32>` of `n * out_dims` values. Every random step takes
//! an explicit seed and every transcendental function comes from [`crate::detmath`], so a map is
//! the same, bit for bit, natively and in WebAssembly, for the same input and seed.

// The notation of the papers (n points, m output dimensions, d input dimensions, k neighbours,
// i and j points, p and q affinities, y the map) is kept.
#![allow(clippy::many_single_char_names)]

mod linalg;
pub mod pacmap;
pub mod pca;
pub mod place;
pub mod procrustes;
pub mod quality;
mod tree;
pub mod tsne;
pub mod umap;

pub use pacmap::{PacmapOptions, pacmap};
pub use pca::pca;
pub use place::place_among;
pub use procrustes::procrustes;
pub use quality::{ProjectionQuality, projection_quality};
pub use tsne::{TsneOptions, tsne};
pub use umap::{UmapOptions, find_ab, umap};

use crate::measure::MeasureError;

/// Largest supported number of output dimensions.
pub const MAX_OUT_DIMS: usize = 3;

/// Fails unless `1 <= out_dims <= 3`.
pub(crate) fn check_out_dims(out_dims: usize) -> Result<(), MeasureError> {
    if (1..=MAX_OUT_DIMS).contains(&out_dims) {
        Ok(())
    } else {
        Err(MeasureError::InvalidParameter("out_dims must be 1, 2 or 3"))
    }
}

/// Checks an embedding (length and finite values) and copies it to `f64`.
pub(crate) fn embedding_f64(
    what: &'static str,
    values: &[f32],
    n: usize,
    out_dims: usize,
) -> Result<Vec<f64>, MeasureError> {
    crate::measure::check_len(what, n * out_dims, values.len())?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(MeasureError::NonFinite(what));
    }
    Ok(values.iter().map(|&v| f64::from(v)).collect())
}

/// Rounds an embedding to `f32`.
pub(crate) fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

/// Centres the columns of an embedding and scales it so that its first column has standard
/// deviation `std` (when the column is not constant).
pub(crate) fn rescale_first_std(y: &mut [f64], n: usize, out_dims: usize, std: f64) {
    if n == 0 {
        return;
    }
    linalg::centre_columns(y, n, out_dims);
    let var = (0..n)
        .map(|i| y[i * out_dims] * y[i * out_dims])
        .sum::<f64>()
        / n as f64;
    if var > 0.0 {
        let s = std / var.sqrt();
        for v in y.iter_mut() {
            *v *= s;
        }
    }
}
