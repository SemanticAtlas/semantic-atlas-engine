//! `PaCMAP` (Wang, Huang, Rudin and Shaposhnik, 2021): near pairs (by scaled distance), mid-near
//! pairs and further pairs, a three-phase weighting of their losses, and Adam.

use super::pca::pca_f64;
use super::{check_out_dims, embedding_f64, rescale_first_std, to_f32};
use crate::knn::{ExactSearch, NeighbourSearch, VectorSet, dot};
use crate::measure::MeasureError;
use crate::rng::Rng;

/// Options of [`pacmap`].
#[derive(Clone, Debug, PartialEq)]
pub struct PacmapOptions {
    /// Output dimensions (2 or 3; 1 is allowed).
    pub out_dims: usize,
    /// Near pairs per point (default 10).
    pub n_neighbors: usize,
    /// Mid-near pairs per near pair (default 0.5).
    pub mn_ratio: f64,
    /// Further pairs per near pair (default 2).
    pub fp_ratio: f64,
    /// Total iterations (default 450: phases of 100, 100 and 250; a warm start runs the last
    /// phase only).
    pub iterations: Option<usize>,
    /// Adam learning rate (default 1; 0.1 for a warm start).
    pub learning_rate: Option<f64>,
    /// Seed of the pair sampling and of the principal components.
    pub seed: u32,
    /// Starting positions (`n * out_dims`), scaled to a standard deviation of 0.01 on the first
    /// axis unless `warm_start`; principal components by default.
    pub init: Option<Vec<f32>>,
    /// Continue from `init` (a previous map): no rescaling, last phase only, smaller steps.
    pub warm_start: bool,
}

impl Default for PacmapOptions {
    fn default() -> Self {
        Self {
            out_dims: 2,
            n_neighbors: 10,
            mn_ratio: 0.5,
            fp_ratio: 2.0,
            iterations: None,
            learning_rate: None,
            seed: 0,
            init: None,
            warm_start: false,
        }
    }
}

/// Squared Euclidean distance of two L2-normalised vectors from their dot product.
fn dist2(a: &[f32], b: &[f32]) -> f64 {
    (2.0 * (1.0 - f64::from(dot(a, b)))).max(0.0)
}

struct Pairs {
    near: Vec<(u32, u32)>,
    mid: Vec<(u32, u32)>,
    further: Vec<(u32, u32)>,
}

fn sample_pairs(
    v: &VectorSet<'_>,
    options: &PacmapOptions,
    rng: &mut Rng,
) -> Result<Pairs, MeasureError> {
    let n = v.n();
    let near_k = options.n_neighbors.min(n - 1).max(1);
    let candidates = ExactSearch::default().all_knn(v, (near_k + 50).min(n - 1))?;
    let kc = candidates.k();
    // sigma_i: mean distance to the 4th to 6th neighbours (fewer when there are fewer).
    let sigma: Vec<f64> = (0..n)
        .map(|i| {
            let sims = candidates.similarities_of(i);
            let (from, to) = (3.min(kc.saturating_sub(1)), 6.min(kc));
            let span = &sims[from..to.max(from + 1).min(kc)];
            let mean = span
                .iter()
                .map(|&s| (2.0 * (1.0 - f64::from(s))).max(0.0).sqrt())
                .sum::<f64>()
                / span.len().max(1) as f64;
            mean.max(1e-10)
        })
        .collect();
    let mut near = Vec::with_capacity(n * near_k);
    let mut near_sets: Vec<Vec<u32>> = Vec::with_capacity(n);
    for i in 0..n {
        let ids = candidates.neighbours(i);
        let sims = candidates.similarities_of(i);
        let mut scored: Vec<(f64, u32)> = ids
            .iter()
            .zip(sims)
            .map(|(&j, &s)| {
                (
                    (2.0 * (1.0 - f64::from(s))).max(0.0) / (sigma[i] * sigma[j as usize]),
                    j,
                )
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let chosen: Vec<u32> = scored.iter().take(near_k).map(|p| p.1).collect();
        near.extend(chosen.iter().map(|&j| (i as u32, j)));
        let mut set = chosen;
        set.sort_unstable();
        near_sets.push(set);
    }
    let mid_k = (options.mn_ratio * near_k as f64).round() as usize;
    let further_k = (options.fp_ratio * near_k as f64).round() as usize;
    let mut mid = Vec::with_capacity(n * mid_k);
    let mut further = Vec::with_capacity(n * further_k);
    let draw = |rng: &mut Rng, i: usize| -> u32 {
        loop {
            let j = rng.below(n as u64) as usize;
            if j != i {
                return j as u32;
            }
        }
    };
    for (i, near_set) in near_sets.iter().enumerate() {
        // Mid-near: the second closest of six random points.
        for _ in 0..mid_k {
            let mut six: Vec<(f64, u32)> = Vec::with_capacity(6);
            let wanted = 6.min(n - 1);
            while six.len() < wanted {
                let j = draw(rng, i);
                if six.iter().all(|p| p.1 != j) {
                    six.push((dist2(v.row(i), v.row(j as usize)), j));
                }
            }
            six.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            mid.push((i as u32, six[1.min(six.len() - 1)].1));
        }
        // Further: random points that are not near pairs.
        let available = n - 1 - near_set.len();
        let mut taken: Vec<u32> = Vec::with_capacity(further_k);
        while taken.len() < further_k.min(available) {
            let j = draw(rng, i);
            if near_set.binary_search(&j).is_err() && !taken.contains(&j) {
                taken.push(j);
            }
        }
        further.extend(taken.into_iter().map(|j| (i as u32, j)));
    }
    Ok(Pairs { near, mid, further })
}

/// Weights `(near, mid-near, further)` at iteration `itr` of the three phases.
fn weights(itr: usize) -> (f64, f64, f64) {
    if itr < 100 {
        let t = itr as f64 / 100.0;
        (2.0, (1.0 - t) * 1000.0 + t * 3.0, 1.0)
    } else if itr < 200 {
        (3.0, 3.0, 1.0)
    } else {
        (1.0, 0.0, 1.0)
    }
}

/// `PaCMAP` map of `n` L2-normalised vectors.
///
/// # Errors
/// If `out_dims` is invalid, `init` has the wrong length or non-finite values, or a parameter
/// is out of range.
pub fn pacmap(v: &VectorSet<'_>, options: &PacmapOptions) -> Result<Vec<f32>, MeasureError> {
    let n = v.n();
    let m = options.out_dims;
    check_out_dims(m)?;
    if !(options.mn_ratio >= 0.0
        && options.fp_ratio >= 0.0
        && options.learning_rate.is_none_or(|r| r > 0.0))
        || options.n_neighbors == 0
    {
        return Err(MeasureError::InvalidParameter(
            "n_neighbors, mn_ratio, fp_ratio and learning_rate must be positive",
        ));
    }
    let warm = options.warm_start;
    let mut y = if let Some(init) = &options.init {
        embedding_f64("init", init, n, m)?
    } else {
        if warm {
            return Err(MeasureError::InvalidParameter("a warm start needs init"));
        }
        pca_f64(v, m, options.seed)
    };
    if n < 3 {
        return Ok(to_f32(&y));
    }
    if !warm {
        rescale_first_std(&mut y, n, m, 0.01);
    }
    let mut rng = Rng::new(options.seed);
    let pairs = sample_pairs(v, options, &mut rng)?;
    let total = options.iterations.unwrap_or(450);
    let start = if warm { 200.min(total) } else { 0 };
    let rate = options
        .learning_rate
        .unwrap_or(if warm { 0.1 } else { 1.0 });
    let (beta1, beta2, eps) = (0.9f64, 0.999f64, 1e-7f64);
    let mut mom = vec![0.0; n * m];
    let mut vel = vec![0.0; n * m];
    let mut grad = vec![0.0; n * m];
    let (mut b1t, mut b2t) = (1.0f64, 1.0f64);
    for itr in start..total {
        let (w_near, w_mid, w_further) = weights(itr);
        grad.fill(0.0);
        let mut apply = |list: &[(u32, u32)], f: &dyn Fn(f64) -> f64| {
            for &(i, j) in list {
                let (i, j) = (i as usize, j as usize);
                let mut d = 1.0;
                for c in 0..m {
                    let diff = y[i * m + c] - y[j * m + c];
                    d += diff * diff;
                }
                let w = f(d);
                for c in 0..m {
                    let g = w * (y[i * m + c] - y[j * m + c]);
                    grad[i * m + c] += g;
                    grad[j * m + c] -= g;
                }
            }
        };
        apply(&pairs.near, &|d| w_near * 20.0 / ((10.0 + d) * (10.0 + d)));
        if w_mid > 0.0 {
            apply(&pairs.mid, &|d| {
                w_mid * 20_000.0 / ((10_000.0 + d) * (10_000.0 + d))
            });
        }
        apply(&pairs.further, &|d| {
            -w_further * 2.0 / ((1.0 + d) * (1.0 + d))
        });
        b1t *= beta1;
        b2t *= beta2;
        let step = rate * (1.0 - b2t).sqrt() / (1.0 - b1t);
        for t in 0..n * m {
            mom[t] = beta1 * mom[t] + (1.0 - beta1) * grad[t];
            vel[t] = beta2 * vel[t] + (1.0 - beta2) * grad[t] * grad[t];
            y[t] -= step * mom[t] / (vel[t].sqrt() + eps);
        }
    }
    Ok(to_f32(&y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_of_the_weights() {
        assert_eq!(weights(0), (2.0, 1000.0, 1.0));
        assert_eq!(weights(150), (3.0, 3.0, 1.0));
        assert_eq!(weights(300), (1.0, 0.0, 1.0));
    }
}
