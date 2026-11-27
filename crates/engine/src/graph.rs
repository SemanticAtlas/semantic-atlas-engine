//! Sparse graphs in compressed sparse row (CSR) form.
//!
//! Row `i` spans `targets[offsets[i]..offsets[i + 1]]`. Targets are sorted increasingly within
//! each row, without duplicates. Duplicate edges are merged by summing their weights; sums are
//! accumulated in `f64` and rounded once to `f32`, in the order the edges were given, which gives
//! the same values as the TypeScript implementation.

use core::fmt;

/// Error returned for invalid graph input.
#[derive(Debug, Clone, PartialEq)]
pub enum GraphError {
    /// The rows, columns and weights arrays have different lengths.
    LengthMismatch,
    /// A row or column index is not below the number of nodes.
    IndexOutOfRange {
        /// Offending index.
        index: u32,
        /// Number of nodes.
        n: usize,
    },
    /// A weight is NaN or infinite.
    NonFiniteWeight,
    /// The graph has more nodes or edges than `u32` can index.
    TooLarge,
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch => {
                f.write_str("rows, columns and weights must have the same length")
            }
            Self::IndexOutOfRange { index, n } => {
                write!(f, "index {index} out of range for {n} nodes")
            }
            Self::NonFiniteWeight => f.write_str("weights must be finite"),
            Self::TooLarge => f.write_str("graph too large for 32-bit indices"),
        }
    }
}

impl std::error::Error for GraphError {}

/// Weighted sparse matrix in CSR form.
#[derive(Debug, Clone, PartialEq)]
pub struct Csr {
    n: usize,
    offsets: Vec<u32>,
    targets: Vec<u32>,
    weights: Vec<f32>,
}

impl Csr {
    /// Builds a matrix from `(row, column, weight)` triplets; duplicates are summed.
    ///
    /// Costs O(m log m) for m triplets.
    ///
    /// # Errors
    /// See [`GraphError`].
    pub fn from_triplets(
        n: usize,
        rows: &[u32],
        cols: &[u32],
        vals: &[f32],
    ) -> Result<Self, GraphError> {
        if rows.len() != cols.len() || rows.len() != vals.len() {
            return Err(GraphError::LengthMismatch);
        }
        if u32::try_from(n).is_err() || u32::try_from(rows.len()).is_err() {
            return Err(GraphError::TooLarge);
        }
        for &index in rows.iter().chain(cols) {
            if index as usize >= n {
                return Err(GraphError::IndexOutOfRange { index, n });
            }
        }
        if vals.iter().any(|w| !w.is_finite()) {
            return Err(GraphError::NonFiniteWeight);
        }

        Ok(Self::build(n, rows, cols, vals))
    }

    /// Builds from triplets already checked by [`Csr::from_triplets`].
    fn build(n: usize, rows: &[u32], cols: &[u32], vals: &[f32]) -> Self {
        let mut order: Vec<u32> = (0..rows.len() as u32).collect();
        // Stable sort: equal (row, column) keys keep the input order, as in TypeScript.
        order.sort_by_key(|&k| (rows[k as usize], cols[k as usize]));

        let mut offsets = vec![0u32; n + 1];
        let mut targets = Vec::with_capacity(order.len());
        let mut sums: Vec<f64> = Vec::with_capacity(order.len());
        let mut last: Option<(u32, u32)> = None;
        for k in order {
            let key = (rows[k as usize], cols[k as usize]);
            let w = f64::from(vals[k as usize]);
            if last == Some(key) {
                if let Some(sum) = sums.last_mut() {
                    *sum += w;
                }
                continue;
            }
            targets.push(key.1);
            sums.push(w);
            offsets[key.0 as usize + 1] += 1;
            last = Some(key);
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let weights = sums.into_iter().map(|s| s as f32).collect();
        Self {
            n,
            offsets,
            targets,
            weights,
        }
    }

    /// Number of rows (nodes).
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Number of stored entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.targets.len()
    }

    /// Row offsets, of length `n + 1`.
    #[must_use]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Column indices.
    #[must_use]
    pub fn targets(&self) -> &[u32] {
        &self.targets
    }

    /// Weights.
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Targets and weights of row `i`.
    ///
    /// # Panics
    /// Panics if `i >= n`.
    #[must_use]
    pub fn row(&self, i: usize) -> (&[u32], &[f32]) {
        let (a, b) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        (&self.targets[a..b], &self.weights[a..b])
    }

    /// Sum of all weights.
    #[must_use]
    pub fn total_weight(&self) -> f64 {
        self.weights.iter().map(|&w| f64::from(w)).sum()
    }

    fn triplets(&self, swap: bool) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
        let mut r = Vec::with_capacity(self.nnz());
        let mut c = Vec::with_capacity(self.nnz());
        for i in 0..self.n {
            for &j in self.row(i).0 {
                let i = i as u32;
                if swap {
                    r.push(j);
                    c.push(i);
                } else {
                    r.push(i);
                    c.push(j);
                }
            }
        }
        (r, c, self.weights.clone())
    }

    /// Transposed matrix.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let (rows, cols, vals) = self.triplets(true);
        Self::build(self.n, &rows, &cols, &vals)
    }

    /// Undirected version: w(i, j) = `w_ij` + `w_ji`, self-loops removed.
    #[must_use]
    pub fn symmetrize(&self) -> Self {
        let (rows, cols, vals) = self.triplets(false);
        let mut out_rows = Vec::with_capacity(2 * rows.len());
        let mut out_cols = Vec::with_capacity(2 * rows.len());
        let mut out_vals = Vec::with_capacity(2 * rows.len());
        for ((&from, &to), &weight) in rows.iter().zip(&cols).zip(&vals) {
            if from == to {
                continue;
            }
            out_rows.extend([from, to]);
            out_cols.extend([to, from]);
            out_vals.extend([weight, weight]);
        }
        Self::build(self.n, &out_rows, &out_cols, &out_vals)
    }
}
