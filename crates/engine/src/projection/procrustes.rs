//! Weighted Procrustes alignment (rotation or reflection, uniform scale, translation), to keep a
//! recomputed map in the orientation of the previous one.

use super::{check_out_dims, embedding_f64, linalg, to_f32};
use crate::measure::{MeasureError, check_len};

/// Copy of `moving` (`n * out_dims`) aligned on `reference` by the similarity transform that
/// minimises `sum_i w_i |s R moving_i + t - reference_i|^2` (`weights` default to 1).
///
/// # Errors
/// If a length differs, a value is not finite, `out_dims` is invalid or a weight is negative,
/// or all weights are zero.
pub fn procrustes(
    reference: &[f32],
    moving: &[f32],
    n: usize,
    out_dims: usize,
    weights: Option<&[f32]>,
) -> Result<Vec<f32>, MeasureError> {
    check_out_dims(out_dims)?;
    let m = out_dims;
    let a = embedding_f64("reference", reference, n, m)?;
    let b = embedding_f64("moving", moving, n, m)?;
    let w: Vec<f64> = match weights {
        Some(w) => {
            check_len("weights", n, w.len())?;
            if w.iter().any(|&x| !(x >= 0.0 && x.is_finite())) {
                return Err(MeasureError::InvalidWeight(
                    "weights must be finite and >= 0",
                ));
            }
            w.iter().map(|&x| f64::from(x)).collect()
        }
        None => vec![1.0; n],
    };
    let total: f64 = w.iter().sum();
    if total <= 0.0 {
        return Err(MeasureError::InvalidWeight(
            "at least one weight must be positive",
        ));
    }
    let mut mean_a = [0.0; 3];
    let mut mean_b = [0.0; 3];
    for i in 0..n {
        for c in 0..m {
            mean_a[c] += w[i] * a[i * m + c] / total;
            mean_b[c] += w[i] * b[i * m + c] / total;
        }
    }
    // M = sum_i w_i (b_i - mean_b)^T (a_i - mean_a)   (m x m)
    let mut cross = vec![0.0; m * m];
    let mut spread = 0.0;
    for i in 0..n {
        for r in 0..m {
            let br = b[i * m + r] - mean_b[r];
            spread += w[i] * br * br;
            for c in 0..m {
                cross[r * m + c] += w[i] * br * (a[i * m + c] - mean_a[c]);
            }
        }
    }
    // Orthogonal polar factor R = M (M^T M)^(-1/2) = U V^T, and trace of the singular values.
    let mut mtm = vec![0.0; m * m];
    for r in 0..m {
        for c in 0..m {
            mtm[r * m + c] = (0..m).map(|k| cross[k * m + r] * cross[k * m + c]).sum();
        }
    }
    let (values, vectors) = linalg::symmetric_eigen(&mtm, m);
    let largest = values[0].max(0.0);
    let mut inv_sqrt = vec![0.0; m * m];
    let mut trace = 0.0;
    for (k, &lambda) in values.iter().enumerate() {
        if lambda > 1e-24 * largest.max(1e-300) {
            let s = lambda.sqrt();
            trace += s;
            for r in 0..m {
                for c in 0..m {
                    inv_sqrt[r * m + c] += vectors[r * m + k] * vectors[c * m + k] / s;
                }
            }
        }
    }
    let mut rotation = vec![0.0; m * m];
    for r in 0..m {
        for c in 0..m {
            rotation[r * m + c] = (0..m).map(|k| cross[r * m + k] * inv_sqrt[k * m + c]).sum();
        }
    }
    let scale = if spread > 0.0 { trace / spread } else { 1.0 };
    let mut out = vec![0.0; n * m];
    for i in 0..n {
        for c in 0..m {
            let rotated: f64 = (0..m)
                .map(|r| (b[i * m + r] - mean_b[r]) * rotation[r * m + c])
                .sum();
            out[i * m + c] = scale * rotated + mean_a[c];
        }
    }
    Ok(to_f32(&out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undoes_a_rotation_reflection_scale_and_shift() {
        let reference: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 3.0, 1.0, -1.0, 4.0];
        let (cos, sin) = (0.6f32, 0.8f32);
        let moving: Vec<f32> = reference
            .chunks(2)
            .flat_map(|p| {
                let (x, y) = (p[0], -p[1]); // reflection
                [
                    3.0 * (cos * x - sin * y) + 5.0,
                    3.0 * (sin * x + cos * y) - 2.0,
                ]
            })
            .collect();
        let aligned = procrustes(&reference, &moving, 5, 2, None).unwrap();
        for (a, b) in aligned.iter().zip(&reference) {
            assert!((a - b).abs() < 1e-4, "{aligned:?}");
        }
    }

    #[test]
    fn rejects_zero_weights() {
        assert!(procrustes(&[0.0, 1.0], &[1.0, 2.0], 1, 2, Some(&[0.0])).is_err());
    }
}
