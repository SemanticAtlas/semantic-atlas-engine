//! Out-of-sample placement: a point left out of a projection goes to the similarity-weighted
//! mean of its placed neighbours.

use super::{check_out_dims, embedding_f64, to_f32};
use crate::graph::Csr;
use crate::measure::{MeasureError, check_len};
use crate::rng::Rng;

const PASSES: usize = 10;

/// Positions of every node: placed nodes keep theirs; the others go, in passes, to the mean of
/// their already placed kNN neighbours weighted by `max(similarity, 0) + 1e-6`, plus a jitter of
/// 1e-3 times the spread of the map (seeded), so that points placed together do not overlap.
/// Nodes with no placed neighbour after the passes go to the centre of the placed nodes.
///
/// # Errors
/// If a length differs, `out_dims` is invalid, a placed position is not finite, or no node is
/// placed.
pub fn place_among(
    knn: &Csr,
    out_dims: usize,
    positions: &[f32],
    placed: &[bool],
    seed: u32,
) -> Result<Vec<f32>, MeasureError> {
    check_out_dims(out_dims)?;
    let n = knn.n();
    let m = out_dims;
    check_len("placed", n, placed.len())?;
    check_len("positions", n * m, positions.len())?;
    let mut y: Vec<f64> = positions.iter().map(|&v| f64::from(v)).collect();
    for i in (0..n).filter(|&i| placed[i]) {
        embedding_f64("positions", &positions[i * m..(i + 1) * m], 1, m)?;
    }
    let count = placed.iter().filter(|&&p| p).count();
    if count == 0 {
        return Err(MeasureError::InvalidParameter(
            "at least one node must be placed",
        ));
    }
    let mut centre = [0.0; 3];
    for i in (0..n).filter(|&i| placed[i]) {
        for c in 0..m {
            centre[c] += y[i * m + c] / count as f64;
        }
    }
    let mut spread = 0.0;
    for i in (0..n).filter(|&i| placed[i]) {
        for c in 0..m {
            spread += (y[i * m + c] - centre[c]).powi(2) / count as f64;
        }
    }
    let jitter = 1e-3 * spread.sqrt().max(1e-6);
    let mut rng = Rng::new(seed);
    let mut done = placed.to_vec();
    for _ in 0..PASSES {
        let before = done.clone();
        let mut progress = false;
        for i in 0..n {
            if before[i] {
                continue;
            }
            let (targets, sims) = knn.row(i);
            let mut sum = [0.0; 3];
            let mut weight = 0.0;
            for (&j, &s) in targets.iter().zip(sims) {
                let j = j as usize;
                if before[j] {
                    let w = f64::from(s).max(0.0) + 1e-6;
                    weight += w;
                    for c in 0..m {
                        sum[c] += w * y[j * m + c];
                    }
                }
            }
            if weight > 0.0 {
                for c in 0..m {
                    y[i * m + c] = sum[c] / weight + jitter * (rng.next_f64() * 2.0 - 1.0);
                }
                done[i] = true;
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    for i in 0..n {
        if !done[i] {
            for c in 0..m {
                y[i * m + c] = centre[c] + jitter * (rng.next_f64() * 2.0 - 1.0);
            }
        }
    }
    Ok(to_f32(&y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unplaced_points_join_their_neighbours() {
        // 0 and 1 placed far apart; 2 is a neighbour of 0 only, 3 of 2 only, 4 of nobody.
        let knn = Csr::from_triplets(5, &[2, 3], &[0, 2], &[0.9, 0.8]).unwrap();
        let positions = [0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let placed = [true, true, false, false, false];
        let y = place_among(&knn, 2, &positions, &placed, 1).unwrap();
        assert_eq!(&y[..4], &positions[..4]);
        assert!(y[4].abs() < 0.1 && y[5].abs() < 0.1);
        assert!(y[6].abs() < 0.1 && y[7].abs() < 0.1);
        assert!((y[8] - 5.0).abs() < 0.1 && (y[9] - 5.0).abs() < 0.1);
    }
}
