//! Small dense linear algebra for the projections (at most 3 x 3 matrices, tall thin bases).

/// Subtracts the mean of each column of an `n x m` row-major matrix.
pub(crate) fn centre_columns(y: &mut [f64], n: usize, m: usize) {
    if n == 0 {
        return;
    }
    for c in 0..m {
        let mean = (0..n).map(|i| y[i * m + c]).sum::<f64>() / n as f64;
        for i in 0..n {
            y[i * m + c] -= mean;
        }
    }
}

/// Orthonormalises the `m` columns of a `d x m` row-major matrix in place (modified
/// Gram-Schmidt). A column that becomes (numerically) zero is replaced by the first unit vector
/// that is independent of the previous columns.
pub(crate) fn orthonormalise(q: &mut [f64], d: usize, m: usize) {
    for c in 0..m {
        for attempt in 0..=d {
            if attempt > 0 {
                // Replacement for a degenerate column: unit vector e_(attempt - 1).
                for r in 0..d {
                    q[r * m + c] = if r == attempt - 1 { 1.0 } else { 0.0 };
                }
            }
            for p in 0..c {
                let dot: f64 = (0..d).map(|r| q[r * m + c] * q[r * m + p]).sum();
                for r in 0..d {
                    q[r * m + c] -= dot * q[r * m + p];
                }
            }
            let norm = (0..d)
                .map(|r| q[r * m + c] * q[r * m + c])
                .sum::<f64>()
                .sqrt();
            if norm > 1e-12 {
                for r in 0..d {
                    q[r * m + c] /= norm;
                }
                break;
            }
        }
    }
}

/// Eigen-decomposition of a symmetric `m x m` matrix (`m <= 3`, row-major) by cyclic Jacobi
/// rotations. Returns the eigenvalues in decreasing order and the matching eigenvectors as the
/// columns of a row-major `m x m` matrix.
pub(crate) fn symmetric_eigen(a: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0.0; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }
    for _sweep in 0..64 {
        let off: f64 = (0..m)
            .flat_map(|i| (0..m).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * m + j] * a[i * m + j])
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..m {
            for q in p + 1..m {
                let apq = a[p * m + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * m + q] - a[p * m + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..m {
                    let akp = a[k * m + p];
                    let akq = a[k * m + q];
                    a[k * m + p] = c * akp - s * akq;
                    a[k * m + q] = s * akp + c * akq;
                }
                for k in 0..m {
                    let apk = a[p * m + k];
                    let aqk = a[q * m + k];
                    a[p * m + k] = c * apk - s * aqk;
                    a[q * m + k] = s * apk + c * aqk;
                }
                for k in 0..m {
                    let vkp = v[k * m + p];
                    let vkq = v[k * m + q];
                    v[k * m + p] = c * vkp - s * vkq;
                    v[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&x, &y| a[y * m + y].total_cmp(&a[x * m + x]).then(x.cmp(&y)));
    let values = order.iter().map(|&i| a[i * m + i]).collect();
    let mut vectors = vec![0.0; m * m];
    for (c, &src) in order.iter().enumerate() {
        for r in 0..m {
            vectors[r * m + c] = v[r * m + src];
        }
    }
    (values, vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_of_a_symmetric_matrix() {
        let a = [4.0, 1.0, 0.0, 1.0, 3.0, 0.5, 0.0, 0.5, 1.0];
        let (values, vectors) = symmetric_eigen(&a, 3);
        assert!(values[0] >= values[1] && values[1] >= values[2]);
        for c in 0..3 {
            // A v = lambda v
            for r in 0..3 {
                let av: f64 = (0..3).map(|k| a[r * 3 + k] * vectors[k * 3 + c]).sum();
                assert!((av - values[c] * vectors[r * 3 + c]).abs() < 1e-10);
            }
        }
        let trace: f64 = values.iter().sum();
        assert!((trace - 8.0).abs() < 1e-10);
    }

    #[test]
    fn orthonormal_columns_even_when_degenerate() {
        // Second column equal to the first: it is replaced.
        let mut q = vec![1.0, 1.0, 2.0, 2.0, 0.0, 0.0];
        orthonormalise(&mut q, 3, 2);
        for c in 0..2 {
            let norm: f64 = (0..3).map(|r| q[r * 2 + c] * q[r * 2 + c]).sum();
            assert!((norm - 1.0).abs() < 1e-12);
        }
        let dot: f64 = (0..3).map(|r| q[r * 2] * q[r * 2 + 1]).sum();
        assert!(dot.abs() < 1e-12);
    }
}
