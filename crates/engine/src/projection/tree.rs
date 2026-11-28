//! Barnes-Hut space-partitioning tree (quadtree in 2D, octree in 3D) for the repulsive forces of
//! t-SNE.

const NONE: u32 = u32::MAX;
/// Deeper cells keep their points together (only exact duplicates get there).
const MAX_DEPTH: u32 = 48;

#[derive(Clone)]
struct Node {
    centre: [f64; 3],
    half: f64,
    /// Sum of the positions, then centre of mass once built.
    mass: [f64; 3],
    count: u32,
    children: [u32; 8],
    /// The single point of a leaf, `NONE` otherwise.
    point: u32,
    leaf: bool,
}

/// Tree over the rows of an `n x dims` embedding.
pub(crate) struct Tree {
    dims: usize,
    nodes: Vec<Node>,
}

impl Tree {
    /// Builds the tree of the points `y` (`n x dims`, `dims` 1 to 3).
    pub(crate) fn build(y: &[f64], dims: usize) -> Self {
        let n = y.len() / dims;
        let mut lo = [0.0f64; 3];
        let mut hi = [0.0f64; 3];
        for c in 0..dims {
            lo[c] = f64::INFINITY;
            hi[c] = f64::NEG_INFINITY;
        }
        for i in 0..n {
            for c in 0..dims {
                lo[c] = lo[c].min(y[i * dims + c]);
                hi[c] = hi[c].max(y[i * dims + c]);
            }
        }
        let mut centre = [0.0; 3];
        let mut half = 0.0f64;
        for c in 0..dims {
            centre[c] = f64::midpoint(lo[c], hi[c]);
            half = half.max(0.5 * (hi[c] - lo[c]));
        }
        let half = if n == 0 {
            1.0
        } else {
            half * (1.0 + 1e-9) + 1e-12
        };
        let mut tree = Self {
            dims,
            nodes: vec![Node::new(centre, half)],
        };
        for i in 0..n {
            tree.insert(i, &y[i * dims..(i + 1) * dims], y);
        }
        for node in &mut tree.nodes {
            if node.count > 0 {
                let count = f64::from(node.count);
                for c in 0..dims {
                    node.mass[c] /= count;
                }
            }
        }
        tree
    }

    fn child_slot(&self, node: usize, p: &[f64]) -> usize {
        let mut slot = 0;
        for (c, &v) in p.iter().enumerate().take(self.dims) {
            if v >= self.nodes[node].centre[c] {
                slot |= 1 << c;
            }
        }
        slot
    }

    fn child(&mut self, node: usize, slot: usize) -> usize {
        let existing = self.nodes[node].children[slot];
        if existing != NONE {
            return existing as usize;
        }
        let half = self.nodes[node].half * 0.5;
        let mut centre = self.nodes[node].centre;
        for (c, value) in centre.iter_mut().enumerate().take(self.dims) {
            *value += if slot & (1 << c) == 0 { -half } else { half };
        }
        self.nodes.push(Node::new(centre, half));
        let id = self.nodes.len() - 1;
        self.nodes[node].children[slot] = id as u32;
        id
    }

    fn insert(&mut self, point: usize, p: &[f64], y: &[f64]) {
        let mut node = 0;
        let mut depth = 0;
        loop {
            {
                let nd = &mut self.nodes[node];
                for (m, &v) in nd.mass.iter_mut().zip(p) {
                    *m += v;
                }
                nd.count += 1;
                if nd.leaf {
                    if nd.count == 1 {
                        nd.point = point as u32;
                        return;
                    }
                    if depth >= MAX_DEPTH {
                        nd.point = NONE;
                        return;
                    }
                }
            }
            if self.nodes[node].leaf {
                // Split: move the resident point down one level.
                let old = self.nodes[node].point as usize;
                self.nodes[node].leaf = false;
                self.nodes[node].point = NONE;
                let q = &y[old * self.dims..(old + 1) * self.dims];
                let slot = self.child_slot(node, q);
                let c = self.child(node, slot);
                let nd = &mut self.nodes[c];
                for (m, &v) in nd.mass.iter_mut().zip(q) {
                    *m += v;
                }
                nd.count = 1;
                nd.point = old as u32;
            }
            let slot = self.child_slot(node, p);
            node = self.child(node, slot);
            depth += 1;
        }
    }

    /// Repulsion on point `i` at `p`: adds `sum_j q_ij^2 (p - y_j)` to `force` and returns
    /// `sum_j q_ij`, with `q_ij = 1 / (1 + |p - y_j|^2)`, cells seen under an angle below `theta`
    /// taken as one mass at their centre of mass.
    pub(crate) fn repulsion(
        &self,
        i: usize,
        p: &[f64],
        theta: f64,
        force: &mut [f64],
        stack: &mut Vec<u32>,
    ) -> f64 {
        let theta2 = theta * theta;
        let mut z = 0.0;
        stack.clear();
        stack.push(0);
        while let Some(id) = stack.pop() {
            let nd = &self.nodes[id as usize];
            if nd.count == 0 || (nd.leaf && nd.point == i as u32) {
                continue;
            }
            let mut d2 = 0.0;
            let mut diff = [0.0; 3];
            for c in 0..self.dims {
                diff[c] = p[c] - nd.mass[c];
                d2 += diff[c] * diff[c];
            }
            let width = 2.0 * nd.half;
            if nd.leaf || width * width < theta2 * d2 {
                let q = 1.0 / (1.0 + d2);
                let count = f64::from(nd.count);
                z += count * q;
                let w = count * q * q;
                for c in 0..self.dims {
                    force[c] += w * diff[c];
                }
            } else {
                for &child in nd.children.iter().rev() {
                    if child != NONE {
                        stack.push(child);
                    }
                }
            }
        }
        z
    }
}

impl Node {
    fn new(centre: [f64; 3], half: f64) -> Self {
        Self {
            centre,
            half,
            mass: [0.0; 3],
            count: 0,
            children: [NONE; 8],
            point: NONE,
            leaf: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(y: &[f64], dims: usize, i: usize) -> (f64, Vec<f64>) {
        let n = y.len() / dims;
        let mut z = 0.0;
        let mut f = vec![0.0; dims];
        for j in 0..n {
            if j == i {
                continue;
            }
            let d2: f64 = (0..dims)
                .map(|c| (y[i * dims + c] - y[j * dims + c]).powi(2))
                .sum();
            let q = 1.0 / (1.0 + d2);
            z += q;
            for c in 0..dims {
                f[c] += q * q * (y[i * dims + c] - y[j * dims + c]);
            }
        }
        (z, f)
    }

    #[test]
    fn theta_zero_is_exact_and_theta_half_is_close() {
        for dims in [2, 3] {
            let mut rng = crate::rng::Rng::new(3);
            let y: Vec<f64> = (0..200 * dims).map(|_| rng.next_f64() * 10.0).collect();
            let tree = Tree::build(&y, dims);
            for i in [0, 17, 199] {
                let (z, f) = exact(&y, dims, i);
                let mut g = vec![0.0; dims];
                let zt = tree.repulsion(
                    i,
                    &y[i * dims..(i + 1) * dims],
                    0.0,
                    &mut g,
                    &mut Vec::new(),
                );
                assert!((z - zt).abs() < 1e-9 * z);
                for c in 0..dims {
                    assert!((f[c] - g[c]).abs() < 1e-9);
                }
                let mut h = vec![0.0; dims];
                let za = tree.repulsion(
                    i,
                    &y[i * dims..(i + 1) * dims],
                    0.5,
                    &mut h,
                    &mut Vec::new(),
                );
                assert!((z - za).abs() < 0.02 * z);
            }
        }
    }

    #[test]
    fn duplicate_points_do_not_recurse_forever() {
        let y = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0];
        let tree = Tree::build(&y, 2);
        let mut f = [0.0; 2];
        let z = tree.repulsion(3, &y[6..8], 0.5, &mut f, &mut Vec::new());
        assert!(z > 0.0 && z.is_finite());
    }
}
