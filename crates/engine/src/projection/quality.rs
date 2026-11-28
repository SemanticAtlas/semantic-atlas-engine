//! Quality of a map: trustworthiness and continuity (Venna and Kaski, 2001) and the share of the
//! k nearest neighbours kept. Neighbours are ranked by cosine similarity in the original space
//! and by Euclidean distance on the map; ties go to the lower index.

use super::{check_out_dims, embedding_f64};
use crate::knn::{VectorSet, dot};
use crate::measure::MeasureError;
use crate::rng::Rng;

/// Quality measures of a map, each in `[0, 1]` (1 is best).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectionQuality {
    /// Penalises points that are neighbours on the map but not in the original space.
    pub trustworthiness: f64,
    /// Penalises original neighbours that are not neighbours on the map.
    pub continuity: f64,
    /// Mean share of the k nearest neighbours that are also the k nearest on the map.
    pub knn_preservation: f64,
    /// Points evaluated (all, or a seeded sample).
    pub evaluated: usize,
}

/// Rank (1 = nearest) of every other point seen from `i`, from a "closer first" key.
fn ranks(n: usize, i: usize, key: impl Fn(usize) -> f64) -> Vec<u32> {
    let mut order: Vec<usize> = (0..n).filter(|&j| j != i).collect();
    let keys: Vec<f64> = (0..n).map(&key).collect();
    order.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]).then(a.cmp(&b)));
    let mut rank = vec![0u32; n];
    for (r, &j) in order.iter().enumerate() {
        rank[j] = r as u32 + 1;
    }
    rank
}

/// Measures how well `embedding` (`n * out_dims`) keeps the neighbourhoods of `vectors`, with
/// `k` neighbours, on every point or on `sample` points drawn with `seed`.
///
/// # Errors
/// If a length differs, a value is not finite, `out_dims` is invalid, or `k` is 0 or too large
/// (`2n - 3k - 1` must be positive).
pub fn projection_quality(
    vectors: &VectorSet<'_>,
    embedding: &[f32],
    out_dims: usize,
    k: usize,
    sample: Option<usize>,
    seed: u32,
) -> Result<ProjectionQuality, MeasureError> {
    check_out_dims(out_dims)?;
    let n = vectors.n();
    let y = embedding_f64("embedding", embedding, n, out_dims)?;
    if k == 0 || 2 * n <= 3 * k + 1 {
        return Err(MeasureError::InvalidParameter(
            "k must be positive and below (2n - 1) / 3",
        ));
    }
    let mut queries: Vec<usize> = (0..n).collect();
    if let Some(s) = sample.filter(|&s| s < n) {
        Rng::new(seed).shuffle(&mut queries);
        queries.truncate(s.max(1));
        queries.sort_unstable();
    }
    let m = out_dims;
    let (mut t_sum, mut c_sum, mut kept) = (0.0f64, 0.0f64, 0usize);
    let k32 = k as u32;
    for &i in &queries {
        let high = ranks(n, i, |j| -f64::from(dot(vectors.row(i), vectors.row(j))));
        let low = ranks(n, i, |j| {
            (0..m).map(|c| (y[i * m + c] - y[j * m + c]).powi(2)).sum()
        });
        for j in 0..n {
            if j == i {
                continue;
            }
            let (h, l) = (high[j], low[j]);
            if l <= k32 && h > k32 {
                t_sum += f64::from(h - k32);
            }
            if h <= k32 && l > k32 {
                c_sum += f64::from(l - k32);
            }
            if h <= k32 && l <= k32 {
                kept += 1;
            }
        }
    }
    let q = queries.len() as f64;
    let kf = k as f64;
    let norm = 2.0 / (q * kf * (2.0 * n as f64 - 3.0 * kf - 1.0));
    Ok(ProjectionQuality {
        trustworthiness: 1.0 - norm * t_sum,
        continuity: 1.0 - norm * c_sum,
        knn_preservation: kept as f64 / (q * kf),
        evaluated: queries.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_faithful_map_scores_one_and_a_shuffled_one_less() {
        // Points on a quarter circle: cosine order equals the order along the arc (an even k avoids
        // ties between the two sides).
        let n = 40;
        let data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let t = std::f32::consts::FRAC_PI_2 * i as f32 / (n - 1) as f32;
                [t.cos(), t.sin()]
            })
            .collect();
        let v = VectorSet::new(&data, n, 2).unwrap();
        let line: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.0]).collect();
        let q = projection_quality(&v, &line, 2, 4, None, 0).unwrap();
        assert!((q.trustworthiness - 1.0).abs() < 1e-12);
        assert!((q.continuity - 1.0).abs() < 1e-12);
        assert!((q.knn_preservation - 1.0).abs() < 1e-12);
        let mut order: Vec<usize> = (0..n).collect();
        Rng::new(1).shuffle(&mut order);
        let shuffled: Vec<f32> = order.iter().flat_map(|&i| [i as f32, 0.0]).collect();
        let s = projection_quality(&v, &shuffled, 2, 4, None, 0).unwrap();
        assert!(s.trustworthiness < 0.8 && s.knn_preservation < 0.5);
        let sampled = projection_quality(&v, &line, 2, 4, Some(10), 3).unwrap();
        assert_eq!(sampled.evaluated, 10);
        assert!((sampled.trustworthiness - 1.0).abs() < 1e-12);
    }
}
