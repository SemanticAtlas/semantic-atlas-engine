//! Roles of nodes in a partitioned graph (Guimera and Amaral, 2005): participation coefficient,
//! within-module degree z-score, and the seven roles R1 to R7.
//!
//! The graph is read row by row (pass a symmetric matrix for an undirected graph); self-loops
//! are ignored. With `weighted`, degrees are strengths (sums of weights).
// Mathematical notation (i, j, k, n, s, w...), as in the papers cited.
#![allow(clippy::many_single_char_names)]

use crate::graph::Csr;
use crate::measure::{MeasureError, check_len};

/// Within-module z-score from which a node is a hub.
pub const HUB_Z: f64 = 2.5;

/// Role of a node (Guimera and Amaral, 2005). The value is the role number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    /// R1: non-hub, `P <= 0.05`.
    UltraPeripheral = 1,
    /// R2: non-hub, `0.05 < P <= 0.62`.
    Peripheral = 2,
    /// R3: non-hub, `0.62 < P <= 0.80`.
    NonHubConnector = 3,
    /// R4: non-hub, `P > 0.80`.
    NonHubKinless = 4,
    /// R5: hub, `P <= 0.30`.
    ProvincialHub = 5,
    /// R6: hub, `0.30 < P <= 0.75`.
    ConnectorHub = 6,
    /// R7: hub, `P > 0.75`.
    KinlessHub = 7,
}

/// Three-way simplification of the roles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SimpleRole {
    /// Hub of its own module, few links outside (R5).
    Core = 0,
    /// Links spread over several modules, hub or not (R3, R4, R6, R7).
    Connector = 1,
    /// Mostly linked inside its module, not a hub (R1, R2).
    Peripheral = 2,
}

impl Role {
    /// Role of a node from its participation coefficient `p` and within-module z-score `z`.
    #[must_use]
    pub fn classify(p: f64, z: f64) -> Self {
        if z >= HUB_Z {
            if p <= 0.30 {
                Self::ProvincialHub
            } else if p <= 0.75 {
                Self::ConnectorHub
            } else {
                Self::KinlessHub
            }
        } else if p <= 0.05 {
            Self::UltraPeripheral
        } else if p <= 0.62 {
            Self::Peripheral
        } else if p <= 0.80 {
            Self::NonHubConnector
        } else {
            Self::NonHubKinless
        }
    }

    /// The three-way simplification.
    #[must_use]
    pub fn simple(self) -> SimpleRole {
        match self {
            Self::ProvincialHub => SimpleRole::Core,
            Self::UltraPeripheral | Self::Peripheral => SimpleRole::Peripheral,
            Self::NonHubConnector | Self::NonHubKinless | Self::ConnectorHub | Self::KinlessHub => {
                SimpleRole::Connector
            }
        }
    }
}

/// Participation, z-scores and roles of every node.
#[derive(Debug, Clone, PartialEq)]
pub struct Roles {
    /// `P_i = 1 - sum_s (k_is / k_i)^2`, 0 for a node without links.
    pub participation: Vec<f64>,
    /// `z_i = (k_i,m - mean) / std` over the nodes of the module `m` of `i` (population standard
    /// deviation; 0 when it is 0).
    pub within_module_z: Vec<f64>,
    /// Role of every node.
    pub roles: Vec<Role>,
}

/// Participation coefficient, within-module degree z-score and role of every node, for the
/// partition `labels` (one module id per node, below `n`). O(m log d).
///
/// # Errors
/// If `labels` does not have `n` values or holds an id `>= n`, or a weight is negative with
/// `weighted`.
pub fn roles(g: &Csr, labels: &[u32], weighted: bool) -> Result<Roles, MeasureError> {
    let n = g.n();
    check_len("labels", n, labels.len())?;
    if labels.iter().any(|&l| l as usize >= n) {
        return Err(MeasureError::InvalidParameter("module ids must be below n"));
    }
    if weighted && g.weights().iter().any(|&w| w < 0.0) {
        return Err(MeasureError::InvalidWeight(
            "roles need non-negative weights",
        ));
    }
    let mut participation = vec![0.0; n];
    let mut inside = vec![0.0; n];
    let mut by_module: Vec<(u32, f64)> = Vec::new();
    for i in 0..n {
        let (t, w) = g.row(i);
        by_module.clear();
        by_module.extend(
            t.iter()
                .zip(w)
                .filter(|&(&j, _)| j as usize != i)
                .map(|(&j, &x)| {
                    (
                        labels[j as usize],
                        if weighted { f64::from(x) } else { 1.0 },
                    )
                }),
        );
        by_module.sort_by_key(|e| e.0);
        let k: f64 = by_module.iter().map(|e| e.1).sum();
        let mut squares = 0.0;
        let mut p = 0;
        while p < by_module.len() {
            let module = by_module[p].0;
            let mut sum = 0.0;
            while p < by_module.len() && by_module[p].0 == module {
                sum += by_module[p].1;
                p += 1;
            }
            if module == labels[i] {
                inside[i] = sum;
            }
            if k > 0.0 {
                squares += (sum / k) * (sum / k);
            }
        }
        participation[i] = if k > 0.0 { 1.0 - squares } else { 0.0 };
    }
    // Mean and population standard deviation of the inside degrees, per module.
    let mut count = vec![0usize; n];
    let mut mean = vec![0.0; n];
    for i in 0..n {
        count[labels[i] as usize] += 1;
        mean[labels[i] as usize] += inside[i];
    }
    for (m, c) in mean.iter_mut().zip(&count) {
        if *c > 0 {
            *m /= *c as f64;
        }
    }
    let mut var = vec![0.0; n];
    for i in 0..n {
        let m = labels[i] as usize;
        var[m] += (inside[i] - mean[m]) * (inside[i] - mean[m]);
    }
    let within_module_z: Vec<f64> = (0..n)
        .map(|i| {
            let m = labels[i] as usize;
            let std = (var[m] / count[m] as f64).sqrt();
            if std > 0.0 {
                (inside[i] - mean[m]) / std
            } else {
                0.0
            }
        })
        .collect();
    let roles = participation
        .iter()
        .zip(&within_module_z)
        .map(|(&p, &z)| Role::classify(p, z))
        .collect();
    Ok(Roles {
        participation,
        within_module_z,
        roles,
    })
}
