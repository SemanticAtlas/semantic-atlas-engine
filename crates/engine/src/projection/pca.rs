//! Principal component analysis by subspace iteration on the centred vectors, without forming
//! the covariance matrix: each iteration costs `O(n d m)` for `m` components.

use super::{check_out_dims, linalg, to_f32};
use crate::knn::VectorSet;
use crate::measure::MeasureError;
use crate::rng::Rng;

const ITERATIONS: usize = 100;
const TOLERANCE: f64 = 1e-10;

/// Scores of the `n` vectors on their first `out_dims` principal components (row-major,
/// `n * out_dims`), largest variance first. Each component's sign makes its largest loading
/// positive, so the result does not depend on the starting basis.
///
/// # Errors
/// If `out_dims` is not 1, 2 or 3.
pub fn pca(vectors: &VectorSet<'_>, out_dims: usize, seed: u32) -> Result<Vec<f32>, MeasureError> {
    check_out_dims(out_dims)?;
    Ok(to_f32(&pca_f64(vectors, out_dims, seed)))
}

/// Same as [`pca`], in `f64`.
pub(crate) fn pca_f64(vectors: &VectorSet<'_>, m: usize, seed: u32) -> Vec<f64> {
    let n = vectors.n();
    let d = vectors.dims();
    if n == 0 || d == 0 {
        return vec![0.0; n * m];
    }
    let mut mean = vec![0.0; d];
    for i in 0..n {
        for (mu, &x) in mean.iter_mut().zip(vectors.row(i)) {
            *mu += f64::from(x);
        }
    }
    for mu in &mut mean {
        *mu /= n as f64;
    }
    let centred = |i: usize, r: usize| f64::from(vectors.row(i)[r]) - mean[r];

    // Y = Xc Q (n x m)
    let project = |q: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0; n * m];
        for i in 0..n {
            for r in 0..d {
                let x = centred(i, r);
                for c in 0..m {
                    y[i * m + c] += x * q[r * m + c];
                }
            }
        }
        y
    };

    let mut rng = Rng::new(seed);
    let mut q: Vec<f64> = (0..d * m).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
    linalg::orthonormalise(&mut q, d, m);
    for _ in 0..ITERATIONS {
        let y = project(&q);
        // Z = Xc^T Y (d x m)
        let mut z = vec![0.0; d * m];
        for i in 0..n {
            for r in 0..d {
                let x = centred(i, r);
                for c in 0..m {
                    z[r * m + c] += x * y[i * m + c];
                }
            }
        }
        linalg::orthonormalise(&mut z, d, m);
        let change = q
            .iter()
            .zip(&z)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        q = z;
        if change < TOLERANCE {
            break;
        }
    }

    // Rayleigh-Ritz: rotate the basis onto the eigenvectors of Q^T C Q.
    let y = project(&q);
    let mut b = vec![0.0; m * m];
    for i in 0..n {
        for a in 0..m {
            for c in 0..m {
                b[a * m + c] += y[i * m + a] * y[i * m + c];
            }
        }
    }
    let (_, w) = linalg::symmetric_eigen(&b, m);
    let mut basis = vec![0.0; d * m];
    for r in 0..d {
        for c in 0..m {
            basis[r * m + c] = (0..m).map(|a| q[r * m + a] * w[a * m + c]).sum();
        }
    }
    for c in 0..m {
        let mut best = 0;
        for r in 1..d {
            if basis[r * m + c].abs() > basis[best * m + c].abs() {
                best = r;
            }
        }
        if basis[best * m + c] < 0.0 {
            for r in 0..d {
                basis[r * m + c] = -basis[r * m + c];
            }
        }
    }
    project(&basis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_component_follows_the_largest_spread() {
        // Points along (1, 1, 0) with a small spread along (0, 0, 1).
        let mut data = Vec::new();
        for i in 0..20 {
            let t = f64::from(i) - 9.5;
            // Symmetric in t and of mean zero: uncorrelated with t.
            let e = if (5..15).contains(&i) { -0.1 } else { 0.1 };
            data.extend([t as f32, t as f32, e as f32]);
        }
        let v = VectorSet::new(&data, 20, 3).unwrap();
        let y = pca(&v, 2, 7).unwrap();
        // First score proportional to t * sqrt(2), second to +-0.1.
        for i in 0..20 {
            let t = f64::from(i as u32) - 9.5;
            assert!((f64::from(y[i * 2]).abs() - t.abs() * 2f64.sqrt()).abs() < 1e-4);
            assert!((f64::from(y[i * 2 + 1]).abs() - 0.1).abs() < 1e-4);
        }
        // Independent of the seed (sign convention).
        let other = pca(&v, 2, 99).unwrap();
        assert!(y.iter().zip(&other).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn rejects_bad_dimensions() {
        let v = VectorSet::new(&[0.0; 6], 2, 3).unwrap();
        assert!(pca(&v, 0, 1).is_err());
        assert!(pca(&v, 4, 1).is_err());
    }
}
