//! Connected components of the undirected pattern of a graph (direction and weights ignored).
//!
//! Kept in its own module so that it can be merged with, or replaced by, another components
//! routine of the engine without touching the other measures.

use crate::graph::Csr;
use crate::measure::undirected_pattern;

/// Connected components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Components {
    /// Component of every node, numbered `0..count` in the order of their smallest node.
    pub labels: Vec<u32>,
    /// Number of components.
    pub count: usize,
}

impl Components {
    /// Number of nodes of each component.
    #[must_use]
    pub fn sizes(&self) -> Vec<u32> {
        let mut sizes = vec![0; self.count];
        for &l in &self.labels {
            sizes[l as usize] += 1;
        }
        sizes
    }
}

const NONE: u32 = u32::MAX;

/// Connected components by breadth-first search (no recursion). O(n + m).
#[must_use]
pub fn connected_components(g: &Csr) -> Components {
    let p = undirected_pattern(g);
    let n = p.n();
    let mut labels = vec![NONE; n];
    let mut queue = Vec::new();
    let mut count = 0u32;
    for s in 0..n {
        if labels[s] != NONE {
            continue;
        }
        labels[s] = count;
        queue.clear();
        queue.push(s as u32);
        let mut head = 0;
        while head < queue.len() {
            let v = queue[head] as usize;
            head += 1;
            for &w in p.row(v).0 {
                if labels[w as usize] == NONE {
                    labels[w as usize] = count;
                    queue.push(w);
                }
            }
        }
        count += 1;
    }
    Components {
        labels,
        count: count as usize,
    }
}
