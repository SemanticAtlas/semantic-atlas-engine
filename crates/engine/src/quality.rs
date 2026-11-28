//! Quality of a partition of an undirected weighted graph, and agreement between two partitions.
//!
//! Definitions, complexities and references are in `docs/METRICS.md`. Graphs must be symmetric,
//! without self-loops, with non-negative weights ([`check_undirected`]); labels may be any `u32`,
//! except for [`conductance`], which reports one value per label.

// Mathematical notation, in the code and the documentation: A_ij, k_i, δ(c_i, c_j), Σ_c.
#![allow(
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use crate::detmath;
use crate::graph::Csr;
use crate::partition::{CommunityError, check_length, check_undirected, dense_labels, pair_counts};

/// Per-cluster internal weight `2 e_c` (ordered pairs) and strength `K_c`, from dense labels.
fn cluster_sums(g: &Csr, dense: &[u32], k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut internal = vec![0.0f64; k];
    let mut strength = vec![0.0f64; k];
    for (i, &c) in dense.iter().enumerate() {
        let (targets, weights) = g.row(i);
        for (&j, &w) in targets.iter().zip(weights) {
            let w = f64::from(w);
            strength[c as usize] += w;
            if dense[j as usize] == c {
                internal[c as usize] += w;
            }
        }
    }
    (internal, strength)
}

fn checked(
    g: &Csr,
    membership: &[u32],
    resolution: f64,
) -> Result<(Vec<u32>, usize), CommunityError> {
    check_undirected(g)?;
    check_length("membership", g.n(), membership.len())?;
    if !resolution.is_finite() {
        return Err(CommunityError::InvalidParameter(
            "resolution must be finite",
        ));
    }
    Ok(dense_labels(membership))
}

/// Modularity with resolution γ (Newman and Girvan, 2004; Reichardt and Bornholdt, 2006):
/// Q = 1/(2m) Σ_ij (A_ij − γ k_i k_j / (2m)) δ(c_i, c_j). Gives 0 for a graph without edges.
/// Costs O(n log n + m).
///
/// # Errors
/// Invalid graph, membership of the wrong length, or non-finite `resolution`.
pub fn modularity(g: &Csr, membership: &[u32], resolution: f64) -> Result<f64, CommunityError> {
    let (dense, k) = checked(g, membership, resolution)?;
    let (internal, strength) = cluster_sums(g, &dense, k);
    let two_m: f64 = strength.iter().sum();
    if two_m == 0.0 {
        return Ok(0.0);
    }
    let mut q = 0.0;
    for c in 0..k {
        let s = strength[c] / two_m;
        q += internal[c] / two_m - resolution * s * s;
    }
    Ok(q)
}

/// Constant Potts model quality (Traag, Van Dooren and Nesterov, 2011) with unit node weights:
/// Σ_ij (A_ij − γ) δ(c_i, c_j), over ordered pairs with i = j included, that is
/// Σ_c (2 e_c − γ n_c²). Costs O(n log n + m).
///
/// # Errors
/// Invalid graph, membership of the wrong length, or non-finite `resolution`.
pub fn cpm(g: &Csr, membership: &[u32], resolution: f64) -> Result<f64, CommunityError> {
    let (dense, k) = checked(g, membership, resolution)?;
    let (internal, _) = cluster_sums(g, &dense, k);
    let mut sizes = vec![0.0f64; k];
    for &c in &dense {
        sizes[c as usize] += 1.0;
    }
    Ok((0..k)
        .map(|c| internal[c] - resolution * sizes[c] * sizes[c])
        .sum())
}

/// Conductance of each cluster: cut(C) / min(vol(C), vol(V \ C)), where vol is the sum of the
/// weighted degrees. Indexed by label `0..=max(label)`; labels must be below the number of nodes.
/// A label without nodes gives NaN; a cluster with no edge leaving it gives 0 (also when the
/// denominator is 0). Costs O(n + m).
///
/// # Errors
/// Invalid graph, membership of the wrong length, or a label not below the number of nodes.
pub fn conductance(g: &Csr, membership: &[u32]) -> Result<Vec<f64>, CommunityError> {
    check_undirected(g)?;
    let n = g.n();
    check_length("membership", n, membership.len())?;
    let sizes = crate::partition::cluster_sizes(membership)?;
    let k = sizes.len();
    let (internal, volume) = cluster_sums(g, membership, k);
    let total: f64 = volume.iter().sum();
    Ok((0..k)
        .map(|c| {
            if sizes[c] == 0 {
                return f64::NAN;
            }
            let cut = volume[c] - internal[c];
            let denominator = volume[c].min(total - volume[c]);
            if cut <= 0.0 || denominator <= 0.0 {
                0.0
            } else {
                cut / denominator
            }
        })
        .collect())
}

/// Sparse contingency table of two partitions: nonzero cells, row sums and column sums.
struct Contingency {
    /// Nonzero cells `(row, column, count)`.
    cells: Vec<(u32, u32, u64)>,
    a: Vec<u64>,
    b: Vec<u64>,
}

fn contingency(a: &[u32], b: &[u32]) -> Result<Contingency, CommunityError> {
    check_length("second partition", a.len(), b.len())?;
    let (da, ka) = dense_labels(a);
    let (db, kb) = dense_labels(b);
    let cells = pair_counts(&da, &db);
    let mut sa = vec![0u64; ka];
    let mut sb = vec![0u64; kb];
    for (&x, &y) in da.iter().zip(&db) {
        sa[x as usize] += 1;
        sb[y as usize] += 1;
    }
    Ok(Contingency {
        cells,
        a: sa,
        b: sb,
    })
}

/// Adjusted Rand index (Hubert and Arabie, 1985), computed like scikit-learn from the pair
/// confusion matrix: 1 for identical partitions (up to labels), about 0 for independent ones,
/// possibly negative. Costs O(n log n).
///
/// # Errors
/// Partitions of different lengths.
pub fn adjusted_rand_index(a: &[u32], b: &[u32]) -> Result<f64, CommunityError> {
    let t = contingency(a, b)?;
    let n = i128::from(a.len() as u64);
    let squares = |v: &mut dyn Iterator<Item = u64>| -> i128 {
        v.map(|x| i128::from(x) * i128::from(x)).sum()
    };
    let sum_squares = squares(&mut t.cells.iter().map(|c| c.2));
    let tp = sum_squares - n;
    let fp = squares(&mut t.b.iter().copied()) - sum_squares;
    let fn_ = squares(&mut t.a.iter().copied()) - sum_squares;
    let tn = n * n - fp - fn_ - sum_squares;
    if fn_ == 0 && fp == 0 {
        return Ok(1.0);
    }
    let exact = tp
        .checked_mul(tn)
        .zip(fn_.checked_mul(fp))
        .map(|(x, y)| x - y)
        .zip(
            (tp + fn_)
                .checked_mul(fn_ + tn)
                .zip((tp + fp).checked_mul(fp + tn))
                .and_then(|(x, y)| x.checked_add(y)),
        );
    if let Some((num, den)) = exact {
        return Ok(2.0 * (num as f64) / (den as f64));
    }
    // Beyond about 2^31 nodes the products overflow i128: fall back to f64.
    let (tp, tn, fp, fn_) = (tp as f64, tn as f64, fp as f64, fn_ as f64);
    Ok(2.0 * (tp * tn - fn_ * fp) / ((tp + fn_) * (fn_ + tn) + (tp + fp) * (fp + tn)))
}

/// Normalisation of the adjusted mutual information.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AmiNormalization {
    /// (H(U) + H(V)) / 2, the default of scikit-learn.
    #[default]
    Arithmetic,
    /// max(H(U), H(V)), recommended by Vinh, Epps and Bailey (2010).
    Max,
}

/// ln(k!) for k = 0..=n: exact sums below 20, Stirling's series (to the term in k^-7) above,
/// with the deterministic logarithm.
fn ln_factorials(n: usize) -> Vec<f64> {
    let mut table = Vec::with_capacity(n + 1);
    let mut sum = 0.0;
    for k in 0..=n {
        if k < 20 {
            if k > 1 {
                sum += detmath::ln(k as f64);
            }
            table.push(sum);
        } else {
            let x = k as f64;
            let inv = 1.0 / x;
            let inv2 = inv * inv;
            let series =
                inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 / 1680.0)));
            table.push(
                x * detmath::ln(x) - x
                    + 0.5 * detmath::ln(2.0 * core::f64::consts::PI * x)
                    + series,
            );
        }
    }
    table
}

fn entropy(counts: &[u64], n: f64) -> f64 {
    let ln_n = detmath::ln(n);
    -counts
        .iter()
        .map(|&c| {
            let c = c as f64;
            (c / n) * (detmath::ln(c) - ln_n)
        })
        .sum::<f64>()
}

/// Distinct values of `v` with their multiplicities, increasing.
fn multiplicities(v: &[u64]) -> Vec<(u64, u64)> {
    let mut s = v.to_vec();
    s.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for x in s {
        match out.last_mut() {
            Some((value, count)) if *value == x => *count += 1,
            _ => out.push((x, 1)),
        }
    }
    out
}

/// Expected mutual information under the hypergeometric model of random partitions with the
/// same cluster sizes (Vinh, Epps and Bailey, 2009, 2010). Clusters of equal size share their
/// terms, so the cost is O(Σ over distinct size pairs of min(a, b)).
fn expected_mutual_information(t: &Contingency, n: u64) -> f64 {
    if t.a.len() == 1 || t.b.len() == 1 {
        return 0.0;
    }
    let lf = ln_factorials(n as usize);
    let nf = n as f64;
    let ln_n = detmath::ln(nf);
    let mut emi = 0.0;
    for &(a, ca) in &multiplicities(&t.a) {
        for &(b, cb) in &multiplicities(&t.b) {
            let start = (a + b).saturating_sub(n).max(1);
            let end = a.min(b);
            let fixed =
                lf[a as usize] + lf[b as usize] + lf[(n - a) as usize] + lf[(n - b) as usize]
                    - lf[n as usize];
            let ln_ab = detmath::ln(a as f64) + detmath::ln(b as f64);
            let mut sum = 0.0;
            for nij in start..=end {
                let x = nij as f64;
                let ln_p = fixed
                    - lf[nij as usize]
                    - lf[(a - nij) as usize]
                    - lf[(b - nij) as usize]
                    - lf[(n + nij - a - b) as usize];
                sum += (x / nf) * (ln_n + detmath::ln(x) - ln_ab) * detmath::exp(ln_p);
            }
            emi += (ca * cb) as f64 * sum;
        }
    }
    emi
}

/// Adjusted mutual information (Vinh, Epps and Bailey, 2010):
/// (MI − E[MI]) / (normaliser − E[MI]), with the natural logarithm, as in scikit-learn
/// (`adjusted_mutual_info_score`). Identical partitions (up to labels) give exactly 1, including
/// the all-singletons case where scikit-learn divides 0 by 0. Costs O(n log n) plus the expected
/// mutual information, see `docs/METRICS.md`.
///
/// # Errors
/// Partitions of different lengths.
pub fn adjusted_mutual_information(
    a: &[u32],
    b: &[u32],
    normalization: AmiNormalization,
) -> Result<f64, CommunityError> {
    let t = contingency(a, b)?;
    let n = a.len() as u64;
    if t.cells.len() == t.a.len() && t.cells.len() == t.b.len() {
        return Ok(1.0); // identical partitions, including n = 0
    }
    let nf = n as f64;
    let ha = entropy(&t.a, nf);
    let hb = entropy(&t.b, nf);
    let mi = mutual_information(&t, nf);
    let emi = expected_mutual_information(&t, n);
    let normaliser = match normalization {
        AmiNormalization::Arithmetic => f64::midpoint(ha, hb),
        AmiNormalization::Max => ha.max(hb),
    };
    let mut denominator = normaliser - emi;
    denominator = if denominator < 0.0 {
        denominator.min(-f64::EPSILON)
    } else {
        denominator.max(f64::EPSILON)
    };
    Ok((mi - emi) / denominator)
}

/// Mutual information of a contingency table, computed like scikit-learn
/// (`mutual_info_score`): terms below the machine epsilon are dropped, and the sum is clipped at 0.
fn mutual_information(t: &Contingency, n: f64) -> f64 {
    if t.a.len() == 1 || t.b.len() == 1 {
        return 0.0;
    }
    let ln_n = detmath::ln(n);
    let mut mi = 0.0;
    for &(x, y, c) in &t.cells {
        let p = c as f64 / n;
        let outer = (t.a[x as usize] * t.b[y as usize]) as f64;
        let term = p * (detmath::ln(c as f64) - ln_n) + p * (-detmath::ln(outer) + ln_n + ln_n);
        if term.abs() >= f64::EPSILON {
            mi += term;
        }
    }
    mi.max(0.0)
}
