//! Shared input checks of the graph and vector measures (`knn`, `similarity`, `hubness`,
//! `centrality`, `structure`, `connected`, `roles`, `silhouette`).

use crate::graph::Csr;
use core::fmt;

/// Error returned for invalid input to a measure.
#[derive(Debug, Clone, PartialEq)]
pub enum MeasureError {
    /// An array does not have the expected length.
    LengthMismatch {
        /// What was checked.
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Length found.
        found: usize,
    },
    /// A value is NaN or infinite.
    NonFinite(&'static str),
    /// A parameter is out of its valid range.
    InvalidParameter(&'static str),
    /// A weight is negative (or not strictly positive where lengths are needed).
    InvalidWeight(&'static str),
    /// The matrix must be symmetric (an undirected graph).
    NotSymmetric,
    /// An iterative method did not converge.
    NotConverged {
        /// Iterations run.
        iterations: usize,
    },
    /// The input is too large for 32-bit indices.
    TooLarge,
}

impl fmt::Display for MeasureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                what,
                expected,
                found,
            } => write!(f, "{what}: expected {expected} values, found {found}"),
            Self::NonFinite(what) => write!(f, "{what} must be finite"),
            Self::InvalidParameter(what) | Self::InvalidWeight(what) => f.write_str(what),
            Self::NotSymmetric => f.write_str("the matrix must be symmetric (undirected graph)"),
            Self::NotConverged { iterations } => {
                write!(f, "did not converge in {iterations} iterations")
            }
            Self::TooLarge => f.write_str("input too large for 32-bit indices"),
        }
    }
}

impl std::error::Error for MeasureError {}

/// Fails unless `found == expected`.
pub(crate) fn check_len(
    what: &'static str,
    expected: usize,
    found: usize,
) -> Result<(), MeasureError> {
    if expected == found {
        Ok(())
    } else {
        Err(MeasureError::LengthMismatch {
            what,
            expected,
            found,
        })
    }
}

/// Fails unless `g` equals its transpose (same pattern and same weights).
pub(crate) fn check_symmetric(g: &Csr) -> Result<(), MeasureError> {
    if *g == g.transpose() {
        Ok(())
    } else {
        Err(MeasureError::NotSymmetric)
    }
}

/// Undirected pattern of `g`: `i` and `j` are neighbours when `i -> j` or `j -> i` is stored,
/// self-loops removed. Rows are sorted, without duplicates; weights are ignored.
pub(crate) fn undirected_pattern(g: &Csr) -> Csr {
    g.symmetrize()
}
