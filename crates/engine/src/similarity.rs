//! Distribution of the similarities between random pairs, near duplicates and isolation.
//!
//! Embedding models do not spread similarities over `[-1, 1]`: with some models two unrelated
//! texts already score 0.7. A similarity is therefore read against the distribution of the
//! similarities of random pairs of the same collection: its centile says how unusual it is.
// Mathematical notation (i, j, k, n, s, w...), as in the papers cited.
#![allow(clippy::many_single_char_names)]

use crate::graph::Csr;
use crate::knn::{VectorSet, dot};
use crate::measure::MeasureError;
use crate::rng::Rng;

/// Default number of random pairs.
pub const DEFAULT_PAIRS: usize = 20_000;
/// Default centile above which a pair can be a near duplicate.
pub const NEAR_DUPLICATE_CENTILE: f64 = 99.9;
/// Default absolute similarity below which a pair is never a near duplicate.
pub const NEAR_DUPLICATE_FLOOR: f32 = 0.95;

/// Sorted similarities of random pairs of distinct nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct SimilarityDistribution {
    sorted: Vec<f32>,
    exhaustive: bool,
}

impl SimilarityDistribution {
    /// Similarities of `pairs` pairs `(i, j)`, `i != j`, drawn uniformly with replacement with
    /// the seeded generator. When the collection has at most `pairs` distinct pairs, every pair
    /// is used once instead (the distribution is then exact).
    ///
    /// # Errors
    /// If there are fewer than two vectors, or `pairs` is 0.
    pub fn sample(v: &VectorSet<'_>, pairs: usize, seed: u32) -> Result<Self, MeasureError> {
        let n = v.n();
        if n < 2 {
            return Err(MeasureError::InvalidParameter(
                "the similarity distribution needs at least two vectors",
            ));
        }
        if pairs == 0 {
            return Err(MeasureError::InvalidParameter("pairs must be positive"));
        }
        let total = (n as u64) * (n as u64 - 1) / 2;
        let exhaustive = total <= pairs as u64;
        let mut sorted = Vec::with_capacity(if exhaustive { total as usize } else { pairs });
        if exhaustive {
            for i in 0..n {
                for j in i + 1..n {
                    sorted.push(dot(v.row(i), v.row(j)));
                }
            }
        } else {
            let mut rng = Rng::new(seed);
            for _ in 0..pairs {
                let i = rng.below(n as u64) as usize;
                let mut j = rng.below(n as u64 - 1) as usize;
                if j >= i {
                    j += 1;
                }
                sorted.push(dot(v.row(i), v.row(j)));
            }
        }
        sorted.sort_by(f32::total_cmp);
        Ok(Self { sorted, exhaustive })
    }

    /// A distribution from values already sorted increasingly (a saved sample).
    ///
    /// # Errors
    /// If `sorted` is empty, not sorted, or holds a value that is not finite.
    pub fn from_sorted(sorted: Vec<f32>) -> Result<Self, MeasureError> {
        if sorted.is_empty() {
            return Err(MeasureError::InvalidParameter("empty similarity sample"));
        }
        if sorted.iter().any(|s| !s.is_finite()) {
            return Err(MeasureError::NonFinite("similarities"));
        }
        if sorted.windows(2).any(|p| p[0] > p[1]) {
            return Err(MeasureError::InvalidParameter(
                "similarity sample must be sorted increasingly",
            ));
        }
        Ok(Self {
            sorted,
            exhaustive: false,
        })
    }

    /// The sorted sample.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.sorted
    }

    /// Size of the sample.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sorted.len()
    }

    /// Always false: a distribution holds at least one value.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty()
    }

    /// True when every pair was used.
    #[must_use]
    pub fn is_exhaustive(&self) -> bool {
        self.exhaustive
    }

    /// Quantile `q` in `[0, 1]` (clamped), by linear interpolation between the order statistics
    /// (the default of `numpy.quantile`).
    #[must_use]
    pub fn quantile(&self, q: f64) -> f64 {
        let q = if q.is_nan() { 0.5 } else { q.clamp(0.0, 1.0) };
        let m = self.sorted.len();
        let h = (m - 1) as f64 * q;
        let lo = h.floor() as usize;
        let hi = (lo + 1).min(m - 1);
        let (a, b) = (f64::from(self.sorted[lo]), f64::from(self.sorted[hi]));
        a + (h - lo as f64) * (b - a)
    }

    /// Centiles 0 to 100.
    #[must_use]
    pub fn centiles(&self) -> [f64; 101] {
        let mut out = [0.0; 101];
        for (c, x) in out.iter_mut().enumerate() {
            *x = self.quantile(c as f64 / 100.0);
        }
        out
    }

    /// Centile of a similarity `s`, in `[0, 100]`: the share of the sample below `s`, counting
    /// the values equal to `s` for one half (mid-rank).
    #[must_use]
    pub fn centile_of(&self, s: f32) -> f64 {
        if s.is_nan() {
            return 0.0;
        }
        let below = self.sorted.partition_point(|&x| x < s);
        let up_to = self.sorted.partition_point(|&x| x <= s);
        100.0 * (below as f64 + 0.5 * (up_to - below) as f64) / self.sorted.len() as f64
    }
}

/// A pair of near-duplicate nodes, `a < b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearDuplicate {
    /// Lower node index.
    pub a: u32,
    /// Higher node index.
    pub b: u32,
    /// Their similarity.
    pub similarity: f32,
}

/// Pairs of the kNN graph `knn` (directed, weights = similarities) whose similarity is at least
/// the threshold `max(floor, quantile(centile / 100))` of `dist`. Returns the threshold and the
/// pairs, each once, by decreasing similarity, then by `(a, b)`.
#[must_use]
pub fn near_duplicates(
    knn: &Csr,
    dist: &SimilarityDistribution,
    centile: f64,
    floor: f32,
) -> (f32, Vec<NearDuplicate>) {
    let threshold = dist.quantile(centile / 100.0).max(f64::from(floor)) as f32;
    let mut pairs: Vec<NearDuplicate> = Vec::new();
    for i in 0..knn.n() {
        let (t, w) = knn.row(i);
        for (&j, &s) in t.iter().zip(w) {
            if s >= threshold && j as usize != i {
                let (a, b) = if (i as u32) < j {
                    (i as u32, j)
                } else {
                    (j, i as u32)
                };
                pairs.push(NearDuplicate {
                    a,
                    b,
                    similarity: s,
                });
            }
        }
    }
    // Both directions of a pair can be listed: keep one, with the higher similarity.
    pairs.sort_by(|x, y| {
        (x.a, x.b)
            .cmp(&(y.a, y.b))
            .then(y.similarity.total_cmp(&x.similarity))
    });
    pairs.dedup_by(|x, y| (x.a, x.b) == (y.a, y.b));
    pairs.sort_by(|x, y| {
        y.similarity
            .total_cmp(&x.similarity)
            .then((x.a, x.b).cmp(&(y.a, y.b)))
    });
    (threshold, pairs)
}

/// Isolation of every node: `1 - s`, `s` the highest similarity of its row in the kNN graph
/// `knn` (its nearest neighbour). A node without neighbours has isolation 1.
#[must_use]
pub fn isolation(knn: &Csr) -> Vec<f32> {
    (0..knn.n())
        .map(|i| {
            let w = knn.row(i).1;
            w.iter().copied().reduce(f32::max).map_or(1.0, |s| 1.0 - s)
        })
        .collect()
}
