//! 2D force simulation: link springs, Barnes-Hut many-body repulsion and a centre force,
//! cooled by an "alpha" temperature.
//!
//! The model follows d3-force (Bostock), so layouts behave like the graph views users know:
//! links pull towards `link_distance` with a strength of `1 / min(degree)`, nodes repel with
//! a force proportional to `charge / distance`, approximated by a quadtree when a cell is far
//! enough (`theta`), and the velocity decays at each tick. Each tick lowers `alpha`; once it is
//! below `alpha_min` the simulation is stable and stops moving until it is reheated.
//!
//! Optional forces for the free physics view: weighted links ([`Simulation::with_weights`],
//! stiffness proportional to the edge weight), **cohesion** (pull towards the current centre of
//! the node's group), **anchoring** (spring towards a target position, such as a projection of
//! the notes) and **collision** (nodes kept `2 × radius` apart).
//!
//! Everything is computed in `f32` in a fixed order, so a given graph, parameter set and seed
//! give the same positions bit for bit, natively and in WebAssembly.

use crate::graph::Csr;
use crate::rng::Rng;

/// Parameters of the simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForceParams {
    /// Rest length of a link.
    pub link_distance: f32,
    /// Multiplier of the default link strength `1 / min(degree)`.
    pub link_strength: f32,
    /// Many-body strength: negative repels, positive attracts.
    pub charge: f32,
    /// Barnes-Hut accuracy: a cell of width `w` at distance `d` is approximated when
    /// `w / d < theta`. `0` computes every pair exactly.
    pub theta: f32,
    /// Strength of the pull towards the origin.
    pub center: f32,
    /// Share of the velocity lost at each tick.
    pub velocity_decay: f32,
    /// Below this temperature the simulation is stable.
    pub alpha_min: f32,
    /// Number of ticks to cool from 1 to `alpha_min`.
    pub cooling_ticks: u32,
    /// Distances below this value are clamped in the many-body force.
    pub distance_min: f32,
}

impl ForceParams {
    /// All values, in declaration order (to check that they are finite).
    #[must_use]
    pub fn values(&self) -> [f32; 9] {
        [
            self.link_distance,
            self.link_strength,
            self.charge,
            self.theta,
            self.center,
            self.velocity_decay,
            self.alpha_min,
            self.cooling_ticks as f32,
            self.distance_min,
        ]
    }
}

impl ForceParams {
    /// Defaults for the 3D simulation: as [`ForceParams::default`] with `theta = 0.6`. An
    /// octree cell holds more points than a quadtree cell, so at 0.9 its approximation jumps
    /// as cells open and close, and the energy no longer decreases steadily once cool; at 0.6
    /// it does (specification, section 8.4).
    #[must_use]
    pub fn default_3d() -> Self {
        Self {
            theta: 0.6,
            ..Self::default()
        }
    }
}

impl Default for ForceParams {
    fn default() -> Self {
        Self {
            link_distance: 30.0,
            link_strength: 1.0,
            charge: -30.0,
            theta: 0.9,
            center: 0.05,
            velocity_decay: 0.4,
            alpha_min: 0.001,
            cooling_ticks: 300,
            distance_min: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Link {
    a: u32,
    b: u32,
    /// Share of the correction applied to `b` (`degree(a) / (degree(a) + degree(b))`).
    bias: f32,
    strength: f32,
}

/// A cell of the Barnes-Hut quadtree.
#[derive(Debug, Clone, Copy)]
struct Quad {
    size: f32,
    /// Sum of the strengths of the points below.
    strength: f32,
    /// Centre of the points below, weighted by the absolute value of their strength.
    cx: f32,
    cy: f32,
    /// First child, or 0 for a leaf; children are stored consecutively.
    children: u32,
    child_count: u32,
    /// Points of a leaf: `points[start..end]`.
    start: u32,
    end: u32,
}

const MAX_DEPTH: u32 = 24;

/// A running force simulation.
#[derive(Debug, Clone)]
pub struct Simulation {
    params: ForceParams,
    alpha: f32,
    alpha_decay: f32,
    x: Vec<f32>,
    y: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    fixed: Vec<Option<(f32, f32)>>,
    links: Vec<Link>,
    rng: Rng,
    quads: Vec<Quad>,
    points: Vec<u32>,
    /// Group of each node (cohesion), empty when none.
    group: Vec<u32>,
    group_count: usize,
    cohesion: f32,
    anchor_x: Vec<f32>,
    anchor_y: Vec<f32>,
    anchor: f32,
    collide: f32,
}

/// Error of a setter: the input does not match the simulation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SizeMismatch;

impl core::fmt::Display for SizeMismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("one value per node is expected")
    }
}

/// Strength of the cohesion force at cohesion 1 (share of the gap to the group's centre per tick, times alpha).
pub(crate) const COHESION_K: f32 = 0.1;
/// Share of the other forces removed at anchoring 1.
pub(crate) const ANCHOR_FADE: f32 = 0.95;
/// Strength of the collision correction (as in d3's `forceCollide`).
pub(crate) const COLLIDE_STRENGTH: f32 = 0.7;

impl Simulation {
    /// Starts a simulation on the undirected graph `graph` (each entry `i -> j` with `i != j`
    /// is a link; a symmetric matrix gives each link once per direction and is deduplicated).
    ///
    /// Nodes start on a phyllotaxis spiral, which is deterministic; `seed` only drives the tiny
    /// random moves that separate coincident nodes.
    #[must_use]
    pub fn new(graph: &Csr, params: ForceParams, seed: u32) -> Self {
        Self::build(graph, params, seed, false)
    }

    /// Like [`Simulation::new`], but the stiffness of each link is multiplied by its weight
    /// (the larger of the two directions), for example the similarity of two notes.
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
        // Same pair twice (both directions): keep one, with the larger weight.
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

        let golden = core::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        let (x, y): (Vec<f32>, Vec<f32>) = (0..n)
            .map(|i| {
                let r = 10.0 * (0.5 + i as f32).sqrt();
                let angle = i as f32 * golden;
                (r * angle.cos(), r * angle.sin())
            })
            .unzip();

        let ticks = params.cooling_ticks.max(2) as f32;
        let alpha_decay = 1.0 - params.alpha_min.powf(1.0 / (ticks - 1.0));
        Self {
            params,
            alpha: 1.0,
            alpha_decay,
            x,
            y,
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            fixed: vec![None; n],
            links,
            rng: Rng::new(seed),
            quads: Vec::new(),
            points: Vec::new(),
            group: Vec::new(),
            group_count: 0,
            cohesion: 0.0,
            anchor_x: Vec::new(),
            anchor_y: Vec::new(),
            anchor: 0.0,
            collide: 0.0,
        }
    }

    /// Moves every node to the given positions (for example a projection) and stops it.
    ///
    /// # Errors
    /// [`SizeMismatch`] unless there is one value per node.
    pub fn set_positions(&mut self, x: &[f32], y: &[f32]) -> Result<(), SizeMismatch> {
        if x.len() != self.n() || y.len() != self.n() || !x.iter().chain(y).all(|v| v.is_finite()) {
            return Err(SizeMismatch);
        }
        self.x.copy_from_slice(x);
        self.y.copy_from_slice(y);
        self.vx.fill(0.0);
        self.vy.fill(0.0);
        for (i, f) in self.fixed.iter_mut().enumerate() {
            if f.is_some() {
                *f = Some((x[i], y[i]));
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

    /// Cohesion, 0 to 1: pull of each node towards the current centre of its group.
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
    pub fn set_anchors(&mut self, x: &[f32], y: &[f32]) -> Result<(), SizeMismatch> {
        if x.len() != self.n() || y.len() != self.n() || !x.iter().chain(y).all(|v| v.is_finite()) {
            return Err(SizeMismatch);
        }
        self.anchor_x = x.to_vec();
        self.anchor_y = y.to_vec();
        Ok(())
    }

    /// Anchoring, 0 to 1: spring of each node towards its target, while the other forces fade
    /// (to 5 % at 1). At 1 the nodes stay at their targets, still moving a little; at 0 only
    /// the other forces act.
    pub fn set_anchor(&mut self, anchor: f32) {
        self.anchor = if anchor.is_finite() {
            anchor.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Collision radius: nodes are kept `2 × radius` apart (0: no collision).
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

    /// Horizontal positions.
    #[must_use]
    pub fn x(&self) -> &[f32] {
        &self.x
    }

    /// Vertical positions.
    #[must_use]
    pub fn y(&self) -> &[f32] {
        &self.y
    }

    /// Current temperature.
    #[must_use]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// True once the temperature is below `alpha_min`: positions no longer change.
    #[must_use]
    pub fn is_stable(&self) -> bool {
        self.alpha < self.params.alpha_min
    }

    /// Parameters in use.
    #[must_use]
    pub fn params(&self) -> ForceParams {
        self.params
    }

    /// Replaces the parameters (the temperature is kept; reheat to see the effect).
    pub fn set_params(&mut self, params: ForceParams) {
        let degree_strength: Vec<f32> = self
            .links
            .iter()
            .map(|l| l.strength / self.params.link_strength)
            .collect();
        for (link, base) in self.links.iter_mut().zip(degree_strength) {
            link.strength = base * params.link_strength;
        }
        let ticks = params.cooling_ticks.max(2) as f32;
        self.alpha_decay = 1.0 - params.alpha_min.powf(1.0 / (ticks - 1.0));
        self.params = params;
    }

    /// Sets the temperature, for example after the user dragged a node.
    pub fn reheat(&mut self, alpha: f32) {
        self.alpha = alpha.clamp(0.0, 1.0);
    }

    /// Fixes node `i` at `(x, y)` until [`Simulation::unpin`].
    ///
    /// # Panics
    /// Panics if `i >= n`.
    pub fn pin(&mut self, i: usize, x: f32, y: f32) {
        self.fixed[i] = Some((x, y));
        self.x[i] = x;
        self.y[i] = y;
        self.vx[i] = 0.0;
        self.vy[i] = 0.0;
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
        self.vx
            .iter()
            .zip(&self.vy)
            .map(|(&a, &b)| f64::midpoint(f64::from(a) * f64::from(a), f64::from(b) * f64::from(b)))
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

    /// Like [`Simulation::step`] but with the exact O(n²) many-body force (for tests).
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

    fn tick(&mut self, exact: bool) {
        self.alpha += -self.alpha * self.alpha_decay;
        self.apply_links();
        if self.params.charge != 0.0 && self.n() > 1 {
            if exact {
                self.apply_charge_exact();
            } else {
                self.build_quadtree();
                self.apply_charge_barnes_hut();
            }
        }
        let k = self.params.center * self.free_alpha();
        for i in 0..self.n() {
            self.vx[i] -= self.x[i] * k;
            self.vy[i] -= self.y[i] * k;
        }
        self.apply_cohesion();
        self.apply_anchor();
        self.apply_collide();
        let keep = 1.0 - self.params.velocity_decay;
        for i in 0..self.n() {
            if let Some((fx, fy)) = self.fixed[i] {
                self.x[i] = fx;
                self.y[i] = fy;
                self.vx[i] = 0.0;
                self.vy[i] = 0.0;
            } else {
                self.vx[i] *= keep;
                self.vy[i] *= keep;
                self.x[i] += self.vx[i];
                self.y[i] += self.vy[i];
            }
        }
    }

    /// Temperature of the forces other than anchoring: they fade as the anchoring grows, so that
    /// at anchoring 1 the nodes stay at their targets (5 % of the other forces remain).
    fn free_alpha(&self) -> f32 {
        if self.anchor_x.is_empty() {
            self.alpha
        } else {
            self.alpha * (1.0 - ANCHOR_FADE * self.anchor)
        }
    }

    fn apply_cohesion(&mut self) {
        if self.cohesion <= 0.0 || self.group.is_empty() {
            return;
        }
        let g = self.group_count;
        let (mut sx, mut sy, mut count) = (vec![0.0f32; g], vec![0.0f32; g], vec![0.0f32; g]);
        for i in 0..self.n() {
            let c = self.group[i] as usize;
            sx[c] += self.x[i];
            sy[c] += self.y[i];
            count[c] += 1.0;
        }
        let k = self.cohesion * COHESION_K * self.free_alpha();
        for i in 0..self.n() {
            let c = self.group[i] as usize;
            self.vx[i] += (sx[c] / count[c] - self.x[i]) * k;
            self.vy[i] += (sy[c] / count[c] - self.y[i]) * k;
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
        }
    }

    /// Pushes apart the nodes closer than `2 × radius`, using a grid of cells of that size. The
    /// correction moves the positions directly (position-based), so it adds no kinetic energy.
    fn apply_collide(&mut self) {
        let radius = self.collide;
        if radius <= 0.0 || self.n() < 2 {
            return;
        }
        let cell = 2.0 * radius;
        let n = self.n();
        let px: Vec<f32> = (0..n).map(|i| self.x[i] + self.vx[i]).collect();
        let py: Vec<f32> = (0..n).map(|i| self.y[i] + self.vy[i]).collect();
        let key = |x: f32, y: f32| -> (i64, i64) {
            ((x / cell).floor() as i64, (y / cell).floor() as i64)
        };
        let mut order: Vec<(i64, i64, u32)> = (0..n)
            .map(|i| {
                let (cx, cy) = key(px[i], py[i]);
                (cx, cy, i as u32)
            })
            .collect();
        order.sort_unstable();
        let min2 = cell * cell;
        let strength = COLLIDE_STRENGTH * 0.5;
        for i in 0..n {
            let (cx, cy) = key(px[i], py[i]);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    let target = (cx + dx, cy + dy);
                    let start = order.partition_point(|&(a, b, _)| (a, b) < target);
                    for &(a, b, j) in &order[start..] {
                        if (a, b) != target {
                            break;
                        }
                        let j = j as usize;
                        if j <= i {
                            continue;
                        }
                        let mut ddx = self.x[i] + self.vx[i] - self.x[j] - self.vx[j];
                        let mut ddy = self.y[i] + self.vy[i] - self.y[j] - self.vy[j];
                        let mut len2 = ddx * ddx + ddy * ddy;
                        if len2 >= min2 {
                            continue;
                        }
                        if ddx == 0.0 {
                            ddx = self.jiggle();
                            len2 += ddx * ddx;
                        }
                        if ddy == 0.0 {
                            ddy = self.jiggle();
                            len2 += ddy * ddy;
                        }
                        let len = len2.sqrt();
                        let f = (cell - len) / len * strength;
                        // Positions, not velocities: the correction adds no kinetic energy.
                        if self.fixed[i].is_none() {
                            self.x[i] += ddx * f;
                            self.y[i] += ddy * f;
                        }
                        if self.fixed[j].is_none() {
                            self.x[j] -= ddx * f;
                            self.y[j] -= ddy * f;
                        }
                    }
                }
            }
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
            if dx == 0.0 {
                dx = self.jiggle();
            }
            if dy == 0.0 {
                dy = self.jiggle();
            }
            let len = (dx * dx + dy * dy).sqrt();
            let f = (len - self.params.link_distance) / len * self.free_alpha() * strength;
            let (fx, fy) = (dx * f, dy * f);
            self.vx[b] -= fx * bias;
            self.vy[b] -= fy * bias;
            self.vx[a] += fx * (1.0 - bias);
            self.vy[a] += fy * (1.0 - bias);
        }
    }

    /// Force on `i` from a point mass `strength` at offset `(dx, dy)`, as in d3's many-body.
    fn point_force(&mut self, i: usize, mut dx: f32, mut dy: f32, strength: f32) {
        if dx == 0.0 {
            dx = self.jiggle();
        }
        if dy == 0.0 {
            dy = self.jiggle();
        }
        let mut l = dx * dx + dy * dy;
        let dmin2 = self.params.distance_min * self.params.distance_min;
        if l < dmin2 {
            l = (dmin2 * l).sqrt();
        }
        let w = strength * self.free_alpha() / l;
        self.vx[i] += dx * w;
        self.vy[i] += dy * w;
    }

    fn apply_charge_exact(&mut self) {
        let charge = self.params.charge;
        for i in 0..self.n() {
            for j in 0..self.n() {
                if i != j {
                    let (dx, dy) = (self.x[j] - self.x[i], self.y[j] - self.y[i]);
                    self.point_force(i, dx, dy, charge);
                }
            }
        }
    }

    fn build_quadtree(&mut self) {
        let n = self.n();
        let (mut x0, mut y0, mut x1, mut y1) = (
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        );
        for i in 0..n {
            x0 = x0.min(self.x[i]);
            y0 = y0.min(self.y[i]);
            x1 = x1.max(self.x[i]);
            y1 = y1.max(self.y[i]);
        }
        let size = (x1 - x0).max(y1 - y0).max(1e-3);
        self.quads.clear();
        self.points.clear();
        self.points.extend(0..n as u32);
        self.quads.push(Quad {
            size,
            strength: 0.0,
            cx: 0.0,
            cy: 0.0,
            children: 0,
            child_count: 0,
            start: 0,
            end: n as u32,
        });
        self.subdivide(0, x0, y0, 0);
    }

    /// Splits cell `q` (covering `[x0, x0 + size) x [y0, y0 + size)`) and computes its mass.
    #[allow(clippy::many_single_char_names)] // q, s, e, x0, y0: the usual quadtree notation
    fn subdivide(&mut self, q: usize, x0: f32, y0: f32, depth: u32) {
        let Quad {
            size, start, end, ..
        } = self.quads[q];
        let (s, e) = (start as usize, end as usize);
        if e - s > 1 && depth < MAX_DEPTH {
            let half = size / 2.0;
            let (mx, my) = (x0 + half, y0 + half);
            // Stable partition of the points into the four quadrants, in index order.
            let mut buckets: [Vec<u32>; 4] = Default::default();
            for &p in &self.points[s..e] {
                let quadrant = usize::from(self.x[p as usize] >= mx)
                    | (usize::from(self.y[p as usize] >= my) << 1);
                buckets[quadrant].push(p);
            }
            if buckets.iter().filter(|b| !b.is_empty()).count() > 1 {
                let first = self.quads.len();
                let mut offset = s;
                let mut child_count = 0;
                for bucket in &buckets {
                    if bucket.is_empty() {
                        continue;
                    }
                    self.points[offset..offset + bucket.len()].copy_from_slice(bucket);
                    let child = Quad {
                        size: half,
                        strength: 0.0,
                        cx: 0.0,
                        cy: 0.0,
                        children: 0,
                        child_count: 0,
                        start: offset as u32,
                        end: (offset + bucket.len()) as u32,
                    };
                    self.quads.push(child);
                    offset += bucket.len();
                    child_count += 1;
                }
                self.quads[q].children = first as u32;
                self.quads[q].child_count = child_count;
                let mut k = first;
                for (quadrant, bucket) in buckets.iter().enumerate() {
                    if bucket.is_empty() {
                        continue;
                    }
                    let cx0 = if quadrant & 1 == 1 { mx } else { x0 };
                    let cy0 = if quadrant & 2 == 2 { my } else { y0 };
                    self.subdivide(k, cx0, cy0, depth + 1);
                    k += 1;
                }
                let (mut strength, mut weight, mut cx, mut cy) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for c in first..first + child_count as usize {
                    let child = self.quads[c];
                    let w = child.strength.abs();
                    strength += child.strength;
                    weight += w;
                    cx += w * child.cx;
                    cy += w * child.cy;
                }
                let quad = &mut self.quads[q];
                quad.strength = strength;
                (quad.cx, quad.cy) = if weight > 0.0 {
                    (cx / weight, cy / weight)
                } else {
                    (x0 + half, y0 + half)
                };
                return;
            }
        }
        // Leaf: one point, coincident points, or maximal depth.
        let charge = self.params.charge;
        let count = (e - s) as f32;
        let (mut cx, mut cy) = (0.0f32, 0.0f32);
        for &p in &self.points[s..e] {
            cx += self.x[p as usize];
            cy += self.y[p as usize];
        }
        let quad = &mut self.quads[q];
        quad.strength = charge * count;
        quad.cx = cx / count;
        quad.cy = cy / count;
    }

    fn apply_charge_barnes_hut(&mut self) {
        let theta2 = self.params.theta * self.params.theta;
        let charge = self.params.charge;
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        for i in 0..self.n() {
            stack.clear();
            stack.push(0);
            while let Some(q) = stack.pop() {
                let quad = self.quads[q as usize];
                if quad.children != 0 {
                    let (dx, dy) = (quad.cx - self.x[i], quad.cy - self.y[i]);
                    let l = dx * dx + dy * dy;
                    if quad.size * quad.size / theta2 < l {
                        self.point_force(i, dx, dy, quad.strength);
                    } else {
                        // Push in reverse so that children are visited in quadrant order.
                        for c in (quad.children..quad.children + quad.child_count).rev() {
                            stack.push(c);
                        }
                    }
                } else {
                    for k in quad.start..quad.end {
                        let j = self.points[k as usize] as usize;
                        if j != i {
                            let (dx, dy) = (self.x[j] - self.x[i], self.y[j] - self.y[i]);
                            self.point_force(i, dx, dy, charge);
                        }
                    }
                }
            }
        }
    }
}
