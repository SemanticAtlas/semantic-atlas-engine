//! UMAP (`McInnes`, Healy and Melville, 2018) from a kNN graph: fuzzy simplicial set (local
//! connectivity 1, bandwidth search on `log2(k + 1)`), fuzzy union, and the stochastic gradient
//! descent of the reference implementation (edge sampling in proportion to the weights, 5
//! negative samples, gradient clipping at 4, linearly decreasing learning rate).

use super::{check_out_dims, embedding_f64, linalg, to_f32};
use crate::detmath;
use crate::graph::Csr;
use crate::measure::MeasureError;
use crate::rng::Rng;

/// Options of [`umap`].
#[derive(Clone, Debug, PartialEq)]
pub struct UmapOptions {
    /// Output dimensions (2 or 3; 1 is allowed).
    pub out_dims: usize,
    /// Smallest distance between points of the map (default 0.1).
    pub min_dist: f64,
    /// Scale of the map (default 1).
    pub spread: f64,
    /// Epochs (default 500 up to 10,000 nodes, 200 above; 150 for a warm start).
    pub epochs: Option<usize>,
    /// Negative samples per positive sample (default 5).
    pub negative_sample_rate: usize,
    /// Initial learning rate (default 1; a quarter for a warm start).
    pub learning_rate: Option<f64>,
    /// Weight of the negative samples (default 1).
    pub repulsion: f64,
    /// Seed of the random start and of the negative samples.
    pub seed: u32,
    /// Starting positions (`n * out_dims`), scaled to `[-10, 10]` unless `warm_start`.
    pub init: Option<Vec<f32>>,
    /// Continue from `init` (a previous map): no rescaling, fewer epochs, smaller steps.
    pub warm_start: bool,
}

impl Default for UmapOptions {
    fn default() -> Self {
        Self {
            out_dims: 2,
            min_dist: 0.1,
            spread: 1.0,
            epochs: None,
            negative_sample_rate: 5,
            learning_rate: None,
            repulsion: 1.0,
            seed: 0,
            init: None,
            warm_start: false,
        }
    }
}

fn pow(x: f64, y: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else {
        detmath::exp(y * detmath::ln(x))
    }
}

/// Parameters `(a, b)` of the curve `1 / (1 + a x^(2b))` that best fits (least squares, on 300
/// points of `[0, 3 spread]`) the target `1` below `min_dist` and `exp(-(x - min_dist) /
/// spread)` above, as `umap.umap_.find_ab_params`.
#[must_use]
pub fn find_ab(spread: f64, min_dist: f64) -> (f64, f64) {
    let xs: Vec<f64> = (0..300)
        .map(|i| 3.0 * spread * f64::from(i) / 299.0)
        .collect();
    let target: Vec<f64> = xs
        .iter()
        .map(|&x| {
            if x < min_dist {
                1.0
            } else {
                detmath::exp(-(x - min_dist) / spread)
            }
        })
        .collect();
    let residuals = |a: f64, b: f64| -> f64 {
        xs.iter()
            .zip(&target)
            .map(|(&x, &t)| {
                let f = 1.0 / (1.0 + a * pow(x, 2.0 * b));
                (f - t) * (f - t)
            })
            .sum()
    };
    // Levenberg-Marquardt on (a, b).
    let (mut a, mut b) = (1.0f64, 1.0f64);
    let mut lambda = 1e-3;
    let mut cost = residuals(a, b);
    for _ in 0..500 {
        let (mut jaa, mut jab, mut jbb, mut ga, mut gb) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&x, &t) in xs.iter().zip(&target) {
            if x <= 0.0 {
                continue;
            }
            let p = pow(x, 2.0 * b);
            let den = 1.0 + a * p;
            let r = 1.0 / den - t;
            let da = -p / (den * den);
            let db = -a * p * 2.0 * detmath::ln(x) / (den * den);
            jaa += da * da;
            jab += da * db;
            jbb += db * db;
            ga += da * r;
            gb += db * r;
        }
        let (maa, mbb) = (jaa * (1.0 + lambda), jbb * (1.0 + lambda));
        let det = maa * mbb - jab * jab;
        if det.abs() < 1e-300 {
            break;
        }
        let step_a = -(mbb * ga - jab * gb) / det;
        let step_b = -(maa * gb - jab * ga) / det;
        let (na, nb) = (a + step_a, b + step_b);
        let next = if na > 0.0 && nb > 0.0 {
            residuals(na, nb)
        } else {
            f64::INFINITY
        };
        if next < cost {
            let done = (cost - next) < 1e-15 * cost.max(1e-300);
            a = na;
            b = nb;
            cost = next;
            lambda *= 0.3;
            if done {
                break;
            }
        } else {
            lambda *= 10.0;
            if lambda > 1e12 {
                break;
            }
        }
    }
    (a, b)
}

/// Fuzzy simplicial set: symmetric memberships `w = a + a^T - a o a^T`.
pub(crate) fn fuzzy_graph(knn: &Csr) -> Csr {
    let n = knn.n();
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (targets, sims) = knn.row(i);
        let pairs: Vec<(u32, f64)> = targets
            .iter()
            .zip(sims)
            .filter(|&(&j, _)| j as usize != i)
            .map(|(&j, &s)| (j, (1.0 - f64::from(s)).max(0.0)))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let rho = pairs
            .iter()
            .map(|p| p.1)
            .filter(|&d| d > 0.0)
            .fold(f64::INFINITY, f64::min);
        let rho = if rho.is_finite() { rho } else { 0.0 };
        // The reference implementation counts the point itself among its k + 1 neighbours.
        let target = detmath::ln(pairs.len() as f64 + 1.0) / core::f64::consts::LN_2;
        let (mut lo, mut hi, mut sigma) = (0.0f64, f64::INFINITY, 1.0f64);
        for _ in 0..64 {
            let psum = 1.0
                + pairs
                    .iter()
                    .map(|p| {
                        let d = p.1 - rho;
                        if d > 0.0 {
                            detmath::exp(-d / sigma)
                        } else {
                            1.0
                        }
                    })
                    .sum::<f64>();
            if (psum - target).abs() < 1e-5 {
                break;
            }
            if psum > target {
                hi = sigma;
                sigma = f64::midpoint(lo, hi);
            } else {
                lo = sigma;
                sigma = if hi.is_finite() {
                    f64::midpoint(lo, hi)
                } else {
                    sigma * 2.0
                };
            }
        }
        let mean = pairs.iter().map(|p| p.1).sum::<f64>() / pairs.len() as f64;
        let sigma = sigma.max(1e-3 * mean).max(1e-12);
        for &(j, d) in &pairs {
            let w = if d - rho <= 0.0 {
                1.0
            } else {
                detmath::exp(-(d - rho) / sigma)
            };
            rows.push(i as u32);
            cols.push(j);
            vals.push(w as f32);
        }
    }
    let a = Csr::from_triplets(n, &rows, &cols, &vals).expect("valid kNN indices");
    let at = a.transpose();
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (ta, wa) = a.row(i);
        let (tb, wb) = at.row(i);
        let (mut p, mut q) = (0, 0);
        while p < ta.len() || q < tb.len() {
            let (j, x, y) = match (ta.get(p), tb.get(q)) {
                (Some(&ja), Some(&jb)) if ja == jb => {
                    p += 1;
                    q += 1;
                    (ja, f64::from(wa[p - 1]), f64::from(wb[q - 1]))
                }
                (Some(&ja), Some(&jb)) if ja < jb => {
                    p += 1;
                    (ja, f64::from(wa[p - 1]), 0.0)
                }
                (Some(&ja), None) => {
                    p += 1;
                    (ja, f64::from(wa[p - 1]), 0.0)
                }
                (_, Some(&jb)) => {
                    q += 1;
                    (jb, 0.0, f64::from(wb[q - 1]))
                }
                (None, None) => unreachable!(),
            };
            rows.push(i as u32);
            cols.push(j);
            vals.push((x + y - x * y) as f32);
        }
    }
    Csr::from_triplets(n, &rows, &cols, &vals).expect("valid indices")
}

fn clip(v: f64) -> f64 {
    v.clamp(-4.0, 4.0)
}

/// Stochastic gradient descent of the reference implementation.
struct Sgd {
    a: f64,
    b: f64,
    gamma: f64,
    epochs: usize,
    rate: f64,
    negative_rate: f64,
}

impl Sgd {
    fn run(&self, graph: &Csr, y: &mut [f64], m: usize, rng: &mut Rng) {
        let n = graph.n();
        // Edges (both directions of every undirected edge), pruned below max / epochs.
        let max_w = graph.weights().iter().fold(0.0f32, |acc, &w| acc.max(w));
        let floor = f64::from(max_w) / self.epochs as f64;
        let mut heads = Vec::new();
        let mut tails = Vec::new();
        let mut per_sample = Vec::new();
        for i in 0..n {
            let (targets, weights) = graph.row(i);
            for (&j, &w) in targets.iter().zip(weights) {
                if f64::from(w) >= floor && w > 0.0 {
                    heads.push(i);
                    tails.push(j as usize);
                    per_sample.push(f64::from(max_w) / f64::from(w));
                }
            }
        }
        let per_negative: Vec<f64> = per_sample.iter().map(|e| e / self.negative_rate).collect();
        let mut next_sample = per_sample.clone();
        let mut next_negative = per_negative.clone();
        let mut diff = [0.0f64; 3];
        for epoch in 0..self.epochs {
            let alpha = self.rate * (1.0 - epoch as f64 / self.epochs as f64);
            let e = epoch as f64;
            for edge in 0..heads.len() {
                if next_sample[edge] > e {
                    continue;
                }
                let (i, j) = (heads[edge], tails[edge]);
                let mut d2 = 0.0;
                for c in 0..m {
                    diff[c] = y[i * m + c] - y[j * m + c];
                    d2 += diff[c] * diff[c];
                }
                let coef = if d2 > 0.0 {
                    -2.0 * self.a * self.b * pow(d2, self.b - 1.0)
                        / (self.a * pow(d2, self.b) + 1.0)
                } else {
                    0.0
                };
                for c in 0..m {
                    let g = clip(coef * diff[c]) * alpha;
                    y[i * m + c] += g;
                    y[j * m + c] -= g;
                }
                next_sample[edge] += per_sample[edge];
                let negatives = ((e - next_negative[edge]) / per_negative[edge])
                    .floor()
                    .max(0.0) as usize;
                for _ in 0..negatives {
                    let k = rng.below(n as u64) as usize;
                    if k == i {
                        continue;
                    }
                    let mut d2 = 0.0;
                    for c in 0..m {
                        diff[c] = y[i * m + c] - y[k * m + c];
                        d2 += diff[c] * diff[c];
                    }
                    let coef = if d2 > 0.0 {
                        2.0 * self.gamma * self.b
                            / ((0.001 + d2) * (self.a * pow(d2, self.b) + 1.0))
                    } else {
                        0.0
                    };
                    for c in 0..m {
                        let g = if coef > 0.0 {
                            clip(coef * diff[c])
                        } else {
                            4.0
                        };
                        y[i * m + c] += g * alpha;
                    }
                }
                next_negative[edge] += negatives as f64 * per_negative[edge];
            }
        }
    }
}

/// UMAP map of the `n` nodes of a kNN graph (rows of neighbours weighted by cosine similarity).
///
/// # Errors
/// If `out_dims` is invalid, `init` has the wrong length or non-finite values, or a parameter
/// is out of range.
pub fn umap(knn: &Csr, options: &UmapOptions) -> Result<Vec<f32>, MeasureError> {
    let n = knn.n();
    let m = options.out_dims;
    check_out_dims(m)?;
    if !(options.min_dist >= 0.0 && options.spread > 0.0 && options.min_dist <= options.spread) {
        return Err(MeasureError::InvalidParameter(
            "need 0 <= min_dist <= spread and spread > 0",
        ));
    }
    let mut rng = Rng::new(options.seed);
    let warm = options.warm_start;
    let mut y = if let Some(init) = &options.init {
        embedding_f64("init", init, n, m)?
    } else {
        if warm {
            return Err(MeasureError::InvalidParameter("a warm start needs init"));
        }
        (0..n * m).map(|_| rng.next_f64() * 20.0 - 10.0).collect()
    };
    if n < 2 {
        return Ok(to_f32(&y));
    }
    if !warm && options.init.is_some() {
        linalg::centre_columns(&mut y, n, m);
        let max = y.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        if max > 0.0 {
            for v in &mut y {
                *v *= 10.0 / max;
            }
        }
    }
    let (a, b) = find_ab(options.spread, options.min_dist);
    let graph = fuzzy_graph(knn);
    let epochs = options
        .epochs
        .unwrap_or(if warm {
            150
        } else if n <= 10_000 {
            500
        } else {
            200
        })
        .max(1);
    let rate = options
        .learning_rate
        .unwrap_or(if warm { 0.25 } else { 1.0 });

    let sgd = Sgd {
        a,
        b,
        gamma: options.repulsion,
        epochs,
        rate,
        negative_rate: options.negative_sample_rate.max(1) as f64,
    };
    sgd.run(&graph, &mut y, m, &mut rng);
    Ok(to_f32(&y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_parameters_match_the_reference() {
        // umap-learn 0.5: find_ab_params(1.0, 0.1) = (1.5769434603113077, 0.8950608779109733).
        let (a, b) = find_ab(1.0, 0.1);
        assert!((a - 1.576_943_460_311_307_7).abs() < 1e-3, "a = {a}");
        assert!((b - 0.895_060_877_910_973_3).abs() < 1e-3, "b = {b}");
    }

    #[test]
    fn fuzzy_union_is_symmetric_with_weights_in_unit_interval() {
        let n = 10u32;
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for i in 0..n {
            for (off, s) in [(1, 0.95), (2, 0.8), (3, 0.5)] {
                r.push(i);
                c.push((i + off) % n);
                v.push(s);
            }
        }
        let knn = Csr::from_triplets(n as usize, &r, &c, &v).unwrap();
        let g = fuzzy_graph(&knn);
        assert_eq!(g, g.transpose());
        assert!(g.weights().iter().all(|&w| w > 0.0 && w <= 1.0));
    }
}
