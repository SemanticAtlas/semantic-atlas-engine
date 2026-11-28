//! 3D force simulation: the same model as [`crate::physics`] (d3-force, as in d3-force-3d),
//! with an octree for the Barnes-Hut repulsion and a third coordinate.
//!
//! Link springs, many-body repulsion, centre pull, velocity decay and the "alpha" temperature,
//! plus the optional forces of the free physics view: weighted links, cohesion towards the
//! centre of a group, anchoring to target positions (the other forces fading as it grows) and
//! position-based collision. Nodes start on a Fibonacci spiral of a ball, which is
//! deterministic. Everything is computed in `f32` in a fixed order, so a given input and seed
//! give the same positions bit for bit, natively and in WebAssembly.
//!
//! The 2D simulation is a separate type so that its results stay exactly the same.
#![allow(clippy::many_single_char_names)] // x, y, z, n, i, j, k: the usual notation of the formulas

use crate::graph::Csr;
use crate::physics::{ANCHOR_FADE, COHESION_K, COLLIDE_STRENGTH, ForceParams, SizeMismatch};
use crate::rng::Rng;

#[derive(Debug, Clone, Copy)]
struct Link {
    a: u32,
    b: u32,
    bias: f32,
    strength: f32,
}

/// A cell of the Barnes-Hut octree.
#[derive(Debug, Clone, Copy)]
struct Cell {
    size: f32,
    strength: f32,
    cx: f32,
    cy: f32,
    cz: f32,
    /// First child, or 0 for a leaf; children are stored consecutively.
    children: u32,
    child_count: u32,
    start: u32,
    end: u32,
}

const MAX_DEPTH: u32 = 24;

/// A running 3D force simulation.
#[derive(Debug, Clone)]
pub struct Simulation3 {
    params: ForceParams,
    alpha: f32,
    alpha_decay: f32,
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    vz: Vec<f32>,
    fixed: Vec<Option<(f32, f32, f32)>>,
    links: Vec<Link>,
    rng: Rng,
    cells: Vec<Cell>,
    points: Vec<u32>,
    group: Vec<u32>,
    group_count: usize,
    cohesion: f32,
    anchor_x: Vec<f32>,
    anchor_y: Vec<f32>,
    anchor_z: Vec<f32>,
    anchor: f32,
    collide: f32,
}

impl Simulation3 {
    /// Starts a simulation on the undirected graph `graph` (see [`crate::physics::Simulation::new`]).
    #[must_use]
    pub fn new(graph: &Csr, params: ForceParams, seed: u32) -> Self {
        Self::build(graph, params, seed, false)
    }

    /// Like [`Simulation3::new`], each link's stiffness multiplied by its weight.
    #[must_use]
    pub fn with_weights(graph: &Csr, params: ForceParams, seed: u32) -> Self {
        Self::build(graph, params, seed, true)
    }

    fn build(graph: &Csr, params: ForceParams, seed: u32, weighted: bool) -> Self {
        let n = graph.n();
        let mut degree = vec![0u32; n];
        let mut pairs: Vec<(u32, u32, f32)> = Vec::new();
        for i in 0..n {
            let (targets, weights) = graph.row(i);
            for (&j, &raw) in targets.iter().zip(weights) {
                let j = j as usize;
                if j == i {
                    continue;
                }
                let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                let weight = if weighted && raw.is_finite() {
                    raw.max(0.0)
                } else {
                    1.0
                };
                pairs.push((lo as u32, hi as u32, weight));
            }
        }
        pairs.sort_unstable_by(|p, q| (p.0, p.1).cmp(&(q.0, q.1)).then(q.2.total_cmp(&p.2)));
        pairs.dedup_by(|p, q| p.0 == q.0 && p.1 == q.1);
        for &(a, b, _) in &pairs {
            degree[a as usize] += 1;
            degree[b as usize] += 1;
        }
        let links = pairs
            .iter()
            .map(|&(a, b, w)| {
                let (da, db) = (degree[a as usize] as f32, degree[b as usize] as f32);
                Link {
                    a,
                    b,
                    bias: da / (da + db),
                    strength: params.link_strength * w / da.min(db),
                }
            })
            .collect();

        // Spiral of a ball, as d3-force-3d: radius ∝ cube root of the rank, two golden angles.
        let roll = core::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        let yaw = core::f32::consts::PI * 20.0 / (9.0 + 221.0_f32.sqrt());
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        for i in 0..n {
            let r = 10.0 * (0.5 + i as f32).cbrt();
            let (a, b) = (i as f32 * roll, i as f32 * yaw);
            x.push(r * a.sin() * b.cos());
            y.push(r * a.cos());
            z.push(r * a.sin() * b.sin());
        }

        let ticks = params.cooling_ticks.max(2) as f32;
        let alpha_decay = 1.0 - params.alpha_min.powf(1.0 / (ticks - 1.0));
        Self {
            params,
            alpha: 1.0,
            alpha_decay,
            x,
            y,
            z,
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            vz: vec![0.0; n],
            fixed: vec![None; n],
            links,
            rng: Rng::new(seed),
            cells: Vec::new(),
            points: Vec::new(),
            group: Vec::new(),
            group_count: 0,
            cohesion: 0.0,
            anchor_x: Vec::new(),
            anchor_y: Vec::new(),
            anchor_z: Vec::new(),
            anchor: 0.0,
            collide: 0.0,
        }
    }

    fn check(&self, x: &[f32], y: &[f32], z: &[f32]) -> Result<(), SizeMismatch> {
        let n = self.n();
        if x.len() != n
            || y.len() != n
            || z.len() != n
            || !x.iter().chain(y).chain(z).all(|v| v.is_finite())
        {
            return Err(SizeMismatch);
        }
        Ok(())
    }

    /// Moves every node to the given positions and stops it.
    ///
    /// # Errors
    /// [`SizeMismatch`] unless there is one finite value per node.
    pub fn set_positions(&mut self, x: &[f32], y: &[f32], z: &[f32]) -> Result<(), SizeMismatch> {
        self.check(x, y, z)?;
        self.x.copy_from_slice(x);
        self.y.copy_from_slice(y);
        self.z.copy_from_slice(z);
        self.vx.fill(0.0);
        self.vy.fill(0.0);
        self.vz.fill(0.0);
        for (i, f) in self.fixed.iter_mut().enumerate() {
            if f.is_some() {
                *f = Some((x[i], y[i], z[i]));
            }
        }
        Ok(())
    }

    /// Sets the group of each node, for the cohesion force.
    ///
    /// # Errors
    /// [`SizeMismatch`] unless there is one group per node.
    pub fn set_groups(&mut self, group: &[u32]) -> Result<(), SizeMismatch> {
        if group.len() != self.n() {
            return Err(SizeMismatch);
        }
        self.group = group.to_vec();
        self.group_count = group.iter().map(|&g| g as usize + 1).max().unwrap_or(0);
        Ok(())
    }

    /// Cohesion, 0 to 1.
    pub fn set_cohesion(&mut self, cohesion: f32) {
        self.cohesion = if cohesion.is_finite() {
            cohesion.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Target position of each node, for the anchoring force.
    ///
    /// # Errors
    /// [`SizeMismatch`] unless there is one finite value per node.
    pub fn set_anchors(&mut self, x: &[f32], y: &[f32], z: &[f32]) -> Result<(), SizeMismatch> {
        self.check(x, y, z)?;
        self.anchor_x = x.to_vec();
        self.anchor_y = y.to_vec();
        self.anchor_z = z.to_vec();
        Ok(())
    }

    /// Anchoring, 0 to 1 (the other forces fade to 5 % at 1).
    pub fn set_anchor(&mut self, anchor: f32) {
        self.anchor = if anchor.is_finite() {
            anchor.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Collision radius (0: no collision).
    pub fn set_collide(&mut self, radius: f32) {
        self.collide = if radius.is_finite() {
            radius.max(0.0)
        } else {
            0.0
        };
    }

    /// Number of nodes.
    #[must_use]
    pub fn n(&self) -> usize {
        self.x.len()
    }

    /// First coordinates.
    #[must_use]
    pub fn x(&self) -> &[f32] {
        &self.x
    }

    /// Second coordinates.
    #[must_use]
    pub fn y(&self) -> &[f32] {
        &self.y
    }

    /// Third coordinates.
    #[must_use]
    pub fn z(&self) -> &[f32] {
        &self.z
    }

    /// Current temperature.
    #[must_use]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// True once the temperature is below `alpha_min`.
    #[must_use]
    pub fn is_stable(&self) -> bool {
        self.alpha < self.params.alpha_min
    }

    /// Parameters in use.
    #[must_use]
    pub fn params(&self) -> ForceParams {
        self.params
    }

    /// Replaces the parameters (the temperature is kept).
    pub fn set_params(&mut self, params: ForceParams) {
        let base: Vec<f32> = self
            .links
            .iter()
            .map(|l| l.strength / self.params.link_strength)
            .collect();
        for (link, b) in self.links.iter_mut().zip(base) {
            link.strength = b * params.link_strength;
        }
        let ticks = params.cooling_ticks.max(2) as f32;
        self.alpha_decay = 1.0 - params.alpha_min.powf(1.0 / (ticks - 1.0));
        self.params = params;
    }

    /// Sets the temperature.
    pub fn reheat(&mut self, alpha: f32) {
        self.alpha = alpha.clamp(0.0, 1.0);
    }

    /// Fixes node `i` at `(x, y, z)` until [`Simulation3::unpin`].
    ///
    /// # Panics
    /// Panics if `i >= n`.
    pub fn pin(&mut self, i: usize, x: f32, y: f32, z: f32) {
        self.fixed[i] = Some((x, y, z));
        self.x[i] = x;
        self.y[i] = y;
        self.z[i] = z;
        self.vx[i] = 0.0;
        self.vy[i] = 0.0;
        self.vz[i] = 0.0;
    }

    /// Releases node `i`.
    ///
    /// # Panics
    /// Panics if `i >= n`.
    pub fn unpin(&mut self, i: usize) {
        self.fixed[i] = None;
    }

    /// Kinetic energy, `sum(v^2) / 2`.
    #[must_use]
    pub fn kinetic_energy(&self) -> f64 {
        (0..self.n())
            .map(|i| {
                let (a, b, c) = (
                    f64::from(self.vx[i]),
                    f64::from(self.vy[i]),
                    f64::from(self.vz[i]),
                );
                (a * a + b * b + c * c) / 2.0
            })
            .sum()
    }

    /// Runs up to `ticks` ticks; stops early once stable. Returns the temperature.
    pub fn step(&mut self, ticks: u32) -> f32 {
        for _ in 0..ticks {
            if self.is_stable() {
                break;
            }
            self.tick(false);
        }
        self.alpha
    }

    /// Like [`Simulation3::step`] with the exact O(n²) many-body force (for tests).
    #[doc(hidden)]
    pub fn step_exact_for_tests(&mut self, ticks: u32) -> f32 {
        for _ in 0..ticks {
            if self.is_stable() {
                break;
            }
            self.tick(true);
        }
        self.alpha
    }

    fn jiggle(&mut self) -> f32 {
        (self.rng.next_f64() as f32 - 0.5) * 1e-6
    }

    fn free_alpha(&self) -> f32 {
        if self.anchor_x.is_empty() {
            self.alpha
        } else {
            self.alpha * (1.0 - ANCHOR_FADE * self.anchor)
        }
    }

    fn tick(&mut self, exact: bool) {
        self.alpha += -self.alpha * self.alpha_decay;
        self.apply_links();
        if self.params.charge != 0.0 && self.n() > 1 {
            if exact {
                self.apply_charge_exact();
            } else {
                self.build_octree();
                self.apply_charge_barnes_hut();
            }
        }
        let k = self.params.center * self.free_alpha();
        for i in 0..self.n() {
            self.vx[i] -= self.x[i] * k;
            self.vy[i] -= self.y[i] * k;
            self.vz[i] -= self.z[i] * k;
        }
        self.apply_cohesion();
        self.apply_anchor();
        self.apply_collide();
        let keep = 1.0 - self.params.velocity_decay;
        for i in 0..self.n() {
            if let Some((fx, fy, fz)) = self.fixed[i] {
                self.x[i] = fx;
                self.y[i] = fy;
                self.z[i] = fz;
                self.vx[i] = 0.0;
                self.vy[i] = 0.0;
                self.vz[i] = 0.0;
            } else {
                self.vx[i] *= keep;
                self.vy[i] *= keep;
                self.vz[i] *= keep;
                self.x[i] += self.vx[i];
                self.y[i] += self.vy[i];
                self.z[i] += self.vz[i];
            }
        }
    }

    fn apply_cohesion(&mut self) {
        if self.cohesion <= 0.0 || self.group.is_empty() {
            return;
        }
        let g = self.group_count;
        let (mut sx, mut sy, mut sz, mut count) = (
            vec![0.0f32; g],
            vec![0.0f32; g],
            vec![0.0f32; g],
            vec![0.0f32; g],
        );
        for i in 0..self.n() {
            let c = self.group[i] as usize;
            sx[c] += self.x[i];
            sy[c] += self.y[i];
            sz[c] += self.z[i];
            count[c] += 1.0;
        }
        let k = self.cohesion * COHESION_K * self.free_alpha();
        for i in 0..self.n() {
            let c = self.group[i] as usize;
            self.vx[i] += (sx[c] / count[c] - self.x[i]) * k;
            self.vy[i] += (sy[c] / count[c] - self.y[i]) * k;
            self.vz[i] += (sz[c] / count[c] - self.z[i]) * k;
        }
    }

    fn apply_anchor(&mut self) {
        if self.anchor <= 0.0 || self.anchor_x.is_empty() {
            return;
        }
        let k = self.anchor * self.alpha;
        for i in 0..self.n() {
            self.vx[i] += (self.anchor_x[i] - self.x[i]) * k;
            self.vy[i] += (self.anchor_y[i] - self.y[i]) * k;
            self.vz[i] += (self.anchor_z[i] - self.z[i]) * k;
        }
    }

    /// Position-based collision on a grid of cells of `2 × radius` (27 neighbouring cells).
    fn apply_collide(&mut self) {
        let radius = self.collide;
        let n = self.n();
        if radius <= 0.0 || n < 2 {
            return;
        }
        let cell = 2.0 * radius;
        let key = |p: [f32; 3]| -> (i64, i64, i64) {
            (
                (p[0] / cell).floor() as i64,
                (p[1] / cell).floor() as i64,
                (p[2] / cell).floor() as i64,
            )
        };
        let predicted: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                [
                    self.x[i] + self.vx[i],
                    self.y[i] + self.vy[i],
                    self.z[i] + self.vz[i],
                ]
            })
            .collect();
        let mut order: Vec<((i64, i64, i64), u32)> =
            (0..n).map(|i| (key(predicted[i]), i as u32)).collect();
        order.sort_unstable();
        let min2 = cell * cell;
        let strength = COLLIDE_STRENGTH * 0.5;
        for (i, &p) in predicted.iter().enumerate() {
            let (cx, cy, cz) = key(p);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let target = (cx + dx, cy + dy, cz + dz);
                        let start = order.partition_point(|&(k, _)| k < target);
                        for &(k, j) in &order[start..] {
                            if k != target {
                                break;
                            }
                            let j = j as usize;
                            if j <= i {
                                continue;
                            }
                            self.collide_pair(i, j, cell, min2, strength);
                        }
                    }
                }
            }
        }
    }

    fn collide_pair(&mut self, i: usize, j: usize, cell: f32, min2: f32, strength: f32) {
        let mut d = [
            self.x[i] + self.vx[i] - self.x[j] - self.vx[j],
            self.y[i] + self.vy[i] - self.y[j] - self.vy[j],
            self.z[i] + self.vz[i] - self.z[j] - self.vz[j],
        ];
        let mut len2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if len2 >= min2 {
            return;
        }
        for c in &mut d {
            if *c == 0.0 {
                *c = self.jiggle();
                len2 += *c * *c;
            }
        }
        let len = len2.sqrt();
        let f = (cell - len) / len * strength;
        if self.fixed[i].is_none() {
            self.x[i] += d[0] * f;
            self.y[i] += d[1] * f;
            self.z[i] += d[2] * f;
        }
        if self.fixed[j].is_none() {
            self.x[j] -= d[0] * f;
            self.y[j] -= d[1] * f;
            self.z[j] -= d[2] * f;
        }
    }

    fn apply_links(&mut self) {
        for k in 0..self.links.len() {
            let Link {
                a,
                b,
                bias,
                strength,
            } = self.links[k];
            let (a, b) = (a as usize, b as usize);
            let mut dx = self.x[b] + self.vx[b] - self.x[a] - self.vx[a];
            let mut dy = self.y[b] + self.vy[b] - self.y[a] - self.vy[a];
            let mut dz = self.z[b] + self.vz[b] - self.z[a] - self.vz[a];
            if dx == 0.0 {
                dx = self.jiggle();
            }
            if dy == 0.0 {
                dy = self.jiggle();
            }
            if dz == 0.0 {
                dz = self.jiggle();
            }
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            let f = (len - self.params.link_distance) / len * self.free_alpha() * strength;
            let (fx, fy, fz) = (dx * f, dy * f, dz * f);
            self.vx[b] -= fx * bias;
            self.vy[b] -= fy * bias;
            self.vz[b] -= fz * bias;
            self.vx[a] += fx * (1.0 - bias);
            self.vy[a] += fy * (1.0 - bias);
            self.vz[a] += fz * (1.0 - bias);
        }
    }

    /// Force on `i` from a point mass `strength` at offset `d`, as in d3-force-3d.
    fn point_force(&mut self, i: usize, mut d: [f32; 3], strength: f32) {
        for c in &mut d {
            if *c == 0.0 {
                *c = self.jiggle();
            }
        }
        let mut l = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let dmin2 = self.params.distance_min * self.params.distance_min;
        if l < dmin2 {
            l = (dmin2 * l).sqrt();
        }
        let w = strength * self.free_alpha() / l;
        self.vx[i] += d[0] * w;
        self.vy[i] += d[1] * w;
        self.vz[i] += d[2] * w;
    }

    fn apply_charge_exact(&mut self) {
        let charge = self.params.charge;
        for i in 0..self.n() {
            for j in 0..self.n() {
                if i != j {
                    let d = [
                        self.x[j] - self.x[i],
                        self.y[j] - self.y[i],
                        self.z[j] - self.z[i],
                    ];
                    self.point_force(i, d, charge);
                }
            }
        }
    }

    fn build_octree(&mut self) {
        let n = self.n();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for i in 0..n {
            for (axis, v) in [self.x[i], self.y[i], self.z[i]].into_iter().enumerate() {
                lo[axis] = lo[axis].min(v);
                hi[axis] = hi[axis].max(v);
            }
        }
        let size = (hi[0] - lo[0])
            .max(hi[1] - lo[1])
            .max(hi[2] - lo[2])
            .max(1e-3);
        self.cells.clear();
        self.points.clear();
        self.points.extend(0..n as u32);
        self.cells.push(Cell {
            size,
            strength: 0.0,
            cx: 0.0,
            cy: 0.0,
            cz: 0.0,
            children: 0,
            child_count: 0,
            start: 0,
            end: n as u32,
        });
        self.subdivide(0, lo, 0);
    }

    /// Splits cell `q` (cube of corner `o` and side `size`) and computes its mass.
    fn subdivide(&mut self, q: usize, o: [f32; 3], depth: u32) {
        let Cell {
            size, start, end, ..
        } = self.cells[q];
        let (s, e) = (start as usize, end as usize);
        if e - s > 1 && depth < MAX_DEPTH {
            let half = size / 2.0;
            let mid = [o[0] + half, o[1] + half, o[2] + half];
            let mut buckets: [Vec<u32>; 8] = Default::default();
            for &p in &self.points[s..e] {
                let p_ = p as usize;
                let octant = usize::from(self.x[p_] >= mid[0])
                    | (usize::from(self.y[p_] >= mid[1]) << 1)
                    | (usize::from(self.z[p_] >= mid[2]) << 2);
                buckets[octant].push(p);
            }
            if buckets.iter().filter(|b| !b.is_empty()).count() > 1 {
                let first = self.cells.len();
                let mut offset = s;
                let mut child_count = 0;
                for bucket in &buckets {
                    if bucket.is_empty() {
                        continue;
                    }
                    self.points[offset..offset + bucket.len()].copy_from_slice(bucket);
                    self.cells.push(Cell {
                        size: half,
                        strength: 0.0,
                        cx: 0.0,
                        cy: 0.0,
                        cz: 0.0,
                        children: 0,
                        child_count: 0,
                        start: offset as u32,
                        end: (offset + bucket.len()) as u32,
                    });
                    offset += bucket.len();
                    child_count += 1;
                }
                self.cells[q].children = first as u32;
                self.cells[q].child_count = child_count;
                let mut k = first;
                for (octant, bucket) in buckets.iter().enumerate() {
                    if bucket.is_empty() {
                        continue;
                    }
                    let corner = [
                        if octant & 1 == 1 { mid[0] } else { o[0] },
                        if octant & 2 == 2 { mid[1] } else { o[1] },
                        if octant & 4 == 4 { mid[2] } else { o[2] },
                    ];
                    self.subdivide(k, corner, depth + 1);
                    k += 1;
                }
                let (mut strength, mut weight) = (0.0f32, 0.0f32);
                let mut c = [0.0f32; 3];
                for idx in first..first + child_count as usize {
                    let child = self.cells[idx];
                    let w = child.strength.abs();
                    strength += child.strength;
                    weight += w;
                    c[0] += w * child.cx;
                    c[1] += w * child.cy;
                    c[2] += w * child.cz;
                }
                let cell = &mut self.cells[q];
                cell.strength = strength;
                if weight > 0.0 {
                    (cell.cx, cell.cy, cell.cz) = (c[0] / weight, c[1] / weight, c[2] / weight);
                } else {
                    (cell.cx, cell.cy, cell.cz) = (mid[0], mid[1], mid[2]);
                }
                return;
            }
        }
        // Leaf: one point, coincident points, or maximal depth.
        let charge = self.params.charge;
        let count = (e - s) as f32;
        let mut c = [0.0f32; 3];
        for &p in &self.points[s..e] {
            let p = p as usize;
            c[0] += self.x[p];
            c[1] += self.y[p];
            c[2] += self.z[p];
        }
        let cell = &mut self.cells[q];
        cell.strength = charge * count;
        (cell.cx, cell.cy, cell.cz) = (c[0] / count, c[1] / count, c[2] / count);
    }

    fn apply_charge_barnes_hut(&mut self) {
        let theta2 = self.params.theta * self.params.theta;
        let charge = self.params.charge;
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        for i in 0..self.n() {
            stack.clear();
            stack.push(0);
            while let Some(q) = stack.pop() {
                let cell = self.cells[q as usize];
                if cell.children != 0 {
                    let d = [
                        cell.cx - self.x[i],
                        cell.cy - self.y[i],
                        cell.cz - self.z[i],
                    ];
                    let l = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if cell.size * cell.size / theta2 < l {
                        self.point_force(i, d, cell.strength);
                    } else {
                        for c in (cell.children..cell.children + cell.child_count).rev() {
                            stack.push(c);
                        }
                    }
                } else {
                    for k in cell.start..cell.end {
                        let j = self.points[k as usize] as usize;
                        if j != i {
                            let d = [
                                self.x[j] - self.x[i],
                                self.y[j] - self.y[i],
                                self.z[j] - self.z[i],
                            ];
                            self.point_force(i, d, charge);
                        }
                    }
                }
            }
        }
    }
}
