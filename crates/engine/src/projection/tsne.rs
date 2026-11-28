//! t-SNE (van der Maaten and Hinton, 2008) with sparse input affinities computed from a kNN
//! graph (van der Maaten, 2014) and Barnes-Hut repulsion; schedule and step sizes as in
//! scikit-learn and openTSNE (early exaggeration 12 for 250 iterations, momentum 0.5 then 0.8,
//! gains, learning rate `max(n / 12 / 4, 50)`).

use super::tree::Tree;
use super::{check_out_dims, embedding_f64, rescale_first_std, to_f32};
use crate::detmath;
use crate::graph::Csr;
use crate::measure::MeasureError;
use crate::rng::Rng;

/// Options of [`tsne`].
#[derive(Clone, Debug, PartialEq)]
pub struct TsneOptions {
    /// Output dimensions (2 or 3; 1 is allowed).
    pub out_dims: usize,
    /// Perplexity; default `clamp(k / 3, 2, 30)` for `k` neighbours per row. Each row uses at
    /// most its number of neighbours minus one.
    pub perplexity: Option<f64>,
    /// Total iterations, exaggeration included (default 750 as openTSNE; 400 for a warm start).
    pub iterations: Option<usize>,
    /// Early exaggeration factor (default 12).
    pub early_exaggeration: f64,
    /// Iterations with early exaggeration (default 250; 0 for a warm start).
    pub exaggeration_iterations: Option<usize>,
    /// Learning rate (default `max(n / early_exaggeration / 4, 50)`).
    pub learning_rate: Option<f64>,
    /// Barnes-Hut angle (default 0.5; 0 is exact and quadratic).
    pub theta: f64,
    /// Seed of the random start (used without `init`).
    pub seed: u32,
    /// Starting positions (`n * out_dims`): rescaled to a standard deviation of 1e-4 (for
    /// example principal components), or used as they are for a warm start.
    pub init: Option<Vec<f32>>,
    /// Continue from `init` (a previous map): no rescaling, no exaggeration, fewer iterations.
    pub warm_start: bool,
}

impl Default for TsneOptions {
    fn default() -> Self {
        Self {
            out_dims: 2,
            perplexity: None,
            iterations: None,
            early_exaggeration: 12.0,
            exaggeration_iterations: None,
            learning_rate: None,
            theta: 0.5,
            seed: 0,
            init: None,
            warm_start: false,
        }
    }
}

/// Binary search of the precision `beta` of one row so that the entropy of
/// `p_j ~ exp(-beta d_j)` equals `ln(perplexity)`; returns the normalised `p`.
fn row_affinities(d: &[f64], perplexity: f64) -> Vec<f64> {
    let target = detmath::ln(perplexity);
    let dmin = d.iter().copied().fold(f64::INFINITY, f64::min);
    let mut beta = 1.0;
    let (mut lo, mut hi) = (0.0f64, f64::INFINITY);
    let mut p = vec![0.0; d.len()];
    for _ in 0..200 {
        let mut sum = 0.0;
        let mut weighted = 0.0;
        for (pj, &dj) in p.iter_mut().zip(d) {
            *pj = detmath::exp(-beta * (dj - dmin));
            sum += *pj;
            weighted += (dj - dmin) * *pj;
        }
        let entropy = detmath::ln(sum) + beta * weighted / sum;
        let gap = entropy - target;
        if gap.abs() < 1e-6 {
            break;
        }
        if gap > 0.0 {
            lo = beta;
            beta = if hi.is_finite() {
                f64::midpoint(beta, hi)
            } else {
                beta * 2.0
            };
        } else {
            hi = beta;
            beta = f64::midpoint(beta, lo);
        }
    }
    let sum: f64 = p.iter().sum();
    for pj in &mut p {
        *pj /= sum;
    }
    p
}

/// Symmetric joint probabilities `P = (P_cond + P_cond^T) / 2n` from the kNN graph (weights are
/// cosine similarities, distances `2 (1 - s)`).
pub(crate) fn joint_probabilities(knn: &Csr, perplexity: Option<f64>) -> Csr {
    let n = knn.n();
    let k = (0..n).map(|i| knn.row(i).0.len()).max().unwrap_or(0);
    let perplexity = perplexity.unwrap_or_else(|| (k as f64 / 3.0).clamp(2.0, 30.0));
    let mut rows = Vec::with_capacity(2 * knn.nnz());
    let mut cols = Vec::with_capacity(2 * knn.nnz());
    let mut vals = Vec::with_capacity(2 * knn.nnz());
    for i in 0..n {
        let (targets, sims) = knn.row(i);
        let pairs: Vec<(u32, f64)> = targets
            .iter()
            .zip(sims)
            .filter(|&(&j, _)| j as usize != i)
            .map(|(&j, &s)| (j, (2.0 * (1.0 - f64::from(s))).max(0.0)))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let d: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let row_perplexity = perplexity.min((pairs.len() as f64 - 1.0).max(1.0));
        let p = row_affinities(&d, row_perplexity);
        let scale = 1.0 / (2.0 * n as f64);
        for (&(j, _), &pj) in pairs.iter().zip(&p) {
            let w = (pj * scale) as f32;
            rows.extend([i as u32, j]);
            cols.extend([j, i as u32]);
            vals.extend([w, w]);
        }
    }
    Csr::from_triplets(n, &rows, &cols, &vals).expect("valid kNN indices")
}

/// t-SNE map of the `n` nodes of a kNN graph (`knn`: rows of neighbours weighted by cosine
/// similarity, as `KnnLists::to_csr`). Returns `n * out_dims` coordinates.
///
/// # Errors
/// If `out_dims` is invalid, `init` has the wrong length or non-finite values, or a parameter
/// is out of range.
pub fn tsne(knn: &Csr, options: &TsneOptions) -> Result<Vec<f32>, MeasureError> {
    let n = knn.n();
    let m = options.out_dims;
    check_out_dims(m)?;
    if !(options.theta >= 0.0 && options.early_exaggeration >= 1.0) {
        return Err(MeasureError::InvalidParameter(
            "theta must be >= 0 and early exaggeration >= 1",
        ));
    }
    if options
        .perplexity
        .is_some_and(|p| !(p >= 1.0 && p.is_finite()))
    {
        return Err(MeasureError::InvalidParameter("perplexity must be >= 1"));
    }
    let mut y = if let Some(init) = &options.init {
        embedding_f64("init", init, n, m)?
    } else {
        if options.warm_start {
            return Err(MeasureError::InvalidParameter("a warm start needs init"));
        }
        let mut rng = Rng::new(options.seed);
        (0..n * m).map(|_| rng.next_f64() - 0.5).collect()
    };
    if n < 2 {
        return Ok(to_f32(&y));
    }
    if !options.warm_start {
        rescale_first_std(&mut y, n, m, 1e-4);
    }
    let p = joint_probabilities(knn, options.perplexity);

    let warm = options.warm_start;
    let iterations = options.iterations.unwrap_or(if warm { 400 } else { 750 });
    let exaggerated = options
        .exaggeration_iterations
        .unwrap_or(if warm { 0 } else { 250 })
        .min(iterations);
    let rate = options
        .learning_rate
        .unwrap_or_else(|| (n as f64 / options.early_exaggeration / 4.0).max(50.0));
    let mut update = vec![0.0; n * m];
    let mut gains = vec![1.0; n * m];
    let mut grad = vec![0.0; n * m];
    for it in 0..iterations {
        let (exaggeration, momentum) = if it < exaggerated {
            (options.early_exaggeration, 0.5)
        } else {
            (1.0, 0.8)
        };
        gradient(&y, n, m, &p, exaggeration, options.theta, &mut grad);
        for t in 0..n * m {
            gains[t] = if update[t] * grad[t] < 0.0 {
                gains[t] + 0.2
            } else {
                (gains[t] * 0.8f64).max(0.01)
            };
            update[t] = momentum * update[t] - rate * gains[t] * grad[t];
            y[t] += update[t];
        }
        // Keep the map centred (the gradient is translation invariant).
        super::linalg::centre_columns(&mut y, n, m);
    }
    Ok(to_f32(&y))
}

/// Gradient of the Kullback-Leibler divergence: `4 (e sum_j p_ij q_ij (y_i - y_j) - sum_j
/// q_ij^2 Z (y_i - y_j) / Z)` with unnormalised `q_ij = 1 / (1 + |y_i - y_j|^2)`.
fn gradient(
    y: &[f64],
    n: usize,
    m: usize,
    p: &Csr,
    exaggeration: f64,
    theta: f64,
    grad: &mut [f64],
) {
    let tree = Tree::build(y, m);
    let mut z = 0.0;
    let mut repulsive = vec![0.0; n * m];
    let mut stack = Vec::new();
    for i in 0..n {
        z += tree.repulsion(
            i,
            &y[i * m..(i + 1) * m],
            theta,
            &mut repulsive[i * m..(i + 1) * m],
            &mut stack,
        );
    }
    let z = z.max(f64::MIN_POSITIVE);
    for i in 0..n {
        let mut attractive = [0.0; 3];
        let (targets, weights) = p.row(i);
        for (&j, &pij) in targets.iter().zip(weights) {
            let j = j as usize;
            let mut d2 = 0.0;
            for c in 0..m {
                let diff = y[i * m + c] - y[j * m + c];
                d2 += diff * diff;
            }
            let w = f64::from(pij) / (1.0 + d2);
            for c in 0..m {
                attractive[c] += w * (y[i * m + c] - y[j * m + c]);
            }
        }
        for c in 0..m {
            grad[i * m + c] = 4.0 * (exaggeration * attractive[c] - repulsive[i * m + c] / z);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affinities_reach_the_perplexity() {
        let d = [0.1, 0.2, 0.4, 0.8, 1.0, 1.3, 1.5, 1.9, 2.0, 2.5];
        let p = row_affinities(&d, 4.0);
        let entropy: f64 = p.iter().filter(|&&x| x > 0.0).map(|&x| -x * x.ln()).sum();
        assert!((entropy.exp() - 4.0).abs() < 1e-3);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(p.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn joint_probabilities_are_symmetric_and_sum_to_one() {
        // A ring of 12 nodes, 4 neighbours each.
        let n = 12u32;
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for i in 0..n {
            for (off, s) in [(1, 0.9), (2, 0.7), (n - 1, 0.9), (n - 2, 0.7)] {
                r.push(i);
                c.push((i + off) % n);
                v.push(s);
            }
        }
        let knn = Csr::from_triplets(n as usize, &r, &c, &v).unwrap();
        let p = joint_probabilities(&knn, None);
        assert_eq!(p, p.transpose());
        let total: f64 = p.weights().iter().map(|&w| f64::from(w)).sum();
        assert!((total - 1.0).abs() < 1e-5);
    }
}
