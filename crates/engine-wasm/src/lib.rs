//! WebAssembly bindings of the Semantic Atlas engine, as a plain C ABI.
//!
//! No generated JavaScript glue: the TypeScript loader of `@semanticatlas/engine` copies typed
//! arrays into memory obtained from [`sa_alloc`], calls a function, and copies the results out.
//! Results live behind integer handles (0 means failure; see [`sa_last_error_ptr`]) until they
//! are dropped. The module is single-threaded.
#![allow(clippy::missing_safety_doc)] // the safety contract is the same for every export, see below

pub mod metrics;

use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::physics::{ForceParams, Simulation, SizeMismatch};
use semantic_atlas_engine::physics3d::Simulation3;
use semantic_atlas_engine::rng::Rng;
use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;

pub mod communities;
pub mod projections;

/// Version of this ABI; the loader refuses a module with another version.
pub const ABI_VERSION: u32 = 1;
const ALIGN: usize = 8;

thread_local! {
    static CSRS: RefCell<Vec<Option<Csr>>> = const { RefCell::new(Vec::new()) };
    static SIMS: RefCell<Vec<Option<AnySim>>> = const { RefCell::new(Vec::new()) };
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

pub(crate) fn fail(message: &dyn std::fmt::Display) -> u32 {
    LAST_ERROR.with(|e| *e.borrow_mut() = message.to_string());
    0
}

fn store(csr: Csr) -> u32 {
    CSRS.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(i) = c.iter().position(Option::is_none) {
            c[i] = Some(csr);
            i as u32 + 1
        } else {
            c.push(Some(csr));
            c.len() as u32
        }
    })
}

pub(crate) fn with_csr<R>(handle: u32, f: impl FnOnce(&Csr) -> R) -> Option<R> {
    CSRS.with(|c| {
        c.borrow()
            .get((handle as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .map(f)
    })
}

/// Builds a slice from a pointer given by the loader; an empty slice for `len == 0`.
///
/// Safety: `ptr` must point to `len` initialised values allocated with [`sa_alloc`].
pub(crate) unsafe fn slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// ABI version.
#[unsafe(no_mangle)]
pub extern "C" fn sa_abi_version() -> u32 {
    ABI_VERSION
}

/// Allocates `bytes` bytes aligned on 8; returns 0 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_alloc(bytes: usize) -> *mut u8 {
    match Layout::from_size_align(bytes.max(1), ALIGN) {
        Ok(layout) => unsafe { alloc(layout) },
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees memory obtained from [`sa_alloc`] with the same size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_free(ptr: *mut u8, bytes: usize) {
    if let Ok(layout) = Layout::from_size_align(bytes.max(1), ALIGN) {
        unsafe { dealloc(ptr, layout) }
    }
}

/// Pointer to the UTF-8 message of the last failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_last_error_ptr() -> *const u8 {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Length in bytes of the message of the last failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_last_error_len() -> usize {
    LAST_ERROR.with(|e| e.borrow().len())
}

/// Builds a CSR matrix from `m` triplets; returns its handle, or 0 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_csr_from_triplets(
    n: u32,
    rows: *const u32,
    cols: *const u32,
    vals: *const f32,
    m: u32,
) -> u32 {
    let (rows, cols, vals) = unsafe {
        (
            slice(rows, m as usize),
            slice(cols, m as usize),
            slice(vals, m as usize),
        )
    };
    match Csr::from_triplets(n as usize, rows, cols, vals) {
        Ok(csr) => store(csr),
        Err(e) => fail(&e),
    }
}

/// Transposes the matrix `handle` into a new handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_transpose(handle: u32) -> u32 {
    with_csr(handle, Csr::transpose).map_or_else(|| fail(&"unknown matrix handle"), store)
}

/// Symmetrizes the matrix `handle` into a new handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_symmetrize(handle: u32) -> u32 {
    with_csr(handle, Csr::symmetrize).map_or_else(|| fail(&"unknown matrix handle"), store)
}

/// Number of rows of the matrix `handle` (0 for an unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_n(handle: u32) -> u32 {
    with_csr(handle, |c| c.n() as u32).unwrap_or(0)
}

/// Number of entries of the matrix `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_nnz(handle: u32) -> u32 {
    with_csr(handle, |c| c.nnz() as u32).unwrap_or(0)
}

/// Pointer to the `n + 1` row offsets (valid until the handle is dropped).
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_offsets(handle: u32) -> *const u32 {
    with_csr(handle, |c| c.offsets().as_ptr()).unwrap_or(std::ptr::null())
}

/// Pointer to the `nnz` column indices.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_targets(handle: u32) -> *const u32 {
    with_csr(handle, |c| c.targets().as_ptr()).unwrap_or(std::ptr::null())
}

/// Pointer to the `nnz` weights.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_weights(handle: u32) -> *const f32 {
    with_csr(handle, |c| c.weights().as_ptr()).unwrap_or(std::ptr::null())
}

/// Releases the matrix `handle`.
#[unsafe(no_mangle)]
pub extern "C" fn sa_csr_drop(handle: u32) {
    CSRS.with(|c| {
        if let Some(slot) = c.borrow_mut().get_mut((handle as usize).wrapping_sub(1)) {
            *slot = None;
        }
    });
}

/// Writes the first `len` outputs of the generator seeded with `seed` (cross-language checks).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_rng_fill(seed: u32, out: *mut u32, len: u32) {
    if len == 0 {
        return;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out, len as usize) };
    let mut rng = Rng::new(seed);
    for x in out {
        *x = rng.next_u32();
    }
}

/// A slice of `n` values at `ptr`, or an empty slice for a null pointer.
unsafe fn slice_or_empty<'a, T>(ptr: *const T, n: usize) -> &'a [T] {
    if ptr.is_null() || n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, n) }
    }
}

/// A 2D or 3D simulation behind one handle.
#[allow(clippy::many_single_char_names)] // x, y, z: coordinates
enum AnySim {
    Two(Simulation),
    Three(Simulation3),
}

/// Calls the same method on either simulation.
macro_rules! both {
    ($s:expr, $sim:ident => $e:expr) => {
        match $s {
            AnySim::Two($sim) => $e,
            AnySim::Three($sim) => $e,
        }
    };
}

#[allow(clippy::many_single_char_names)] // i, x, y, z: node and coordinates
impl AnySim {
    fn n(&self) -> usize {
        both!(self, s => s.n())
    }
    fn step(&mut self, ticks: u32) -> f32 {
        both!(self, s => s.step(ticks))
    }
    fn alpha(&self) -> f32 {
        both!(self, s => s.alpha())
    }
    fn kinetic_energy(&self) -> f64 {
        both!(self, s => s.kinetic_energy())
    }
    fn x(&self) -> &[f32] {
        both!(self, s => s.x())
    }
    fn y(&self) -> &[f32] {
        both!(self, s => s.y())
    }
    fn z(&self) -> Option<&[f32]> {
        match self {
            Self::Two(_) => None,
            Self::Three(s) => Some(s.z()),
        }
    }
    fn set_params(&mut self, params: ForceParams) {
        both!(self, s => s.set_params(params));
    }
    fn reheat(&mut self, alpha: f32) {
        both!(self, s => s.reheat(alpha));
    }
    fn unpin(&mut self, i: usize) {
        both!(self, s => s.unpin(i));
    }
    fn set_groups(&mut self, groups: &[u32]) -> Result<(), SizeMismatch> {
        both!(self, s => s.set_groups(groups))
    }
    fn set_cohesion(&mut self, v: f32) {
        both!(self, s => s.set_cohesion(v));
    }
    fn set_anchor(&mut self, v: f32) {
        both!(self, s => s.set_anchor(v));
    }
    fn set_collide(&mut self, v: f32) {
        both!(self, s => s.set_collide(v));
    }
    /// In 3D, `z = None` keeps the current third coordinates.
    fn set_positions(
        &mut self,
        x: &[f32],
        y: &[f32],
        z: Option<&[f32]>,
    ) -> Result<(), SizeMismatch> {
        match self {
            Self::Two(s) => s.set_positions(x, y),
            Self::Three(s) => {
                let keep = s.z().to_vec();
                s.set_positions(x, y, z.unwrap_or(&keep))
            }
        }
    }
    /// In 3D, `z = None` puts the targets in the plane `z = 0`.
    fn set_anchors(&mut self, x: &[f32], y: &[f32], z: Option<&[f32]>) -> Result<(), SizeMismatch> {
        match self {
            Self::Two(s) => s.set_anchors(x, y),
            Self::Three(s) => {
                let flat = vec![0.0; s.n()];
                s.set_anchors(x, y, z.unwrap_or(&flat))
            }
        }
    }
    /// In 3D, `z = None` keeps the node's current third coordinate.
    fn pin(&mut self, i: usize, x: f32, y: f32, z: Option<f32>) {
        match self {
            Self::Two(s) => s.pin(i, x, y),
            Self::Three(s) => {
                let z = z.unwrap_or(s.z()[i]);
                s.pin(i, x, y, z);
            }
        }
    }
}

fn store_sim(sim: AnySim) -> u32 {
    SIMS.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(i) = c.iter().position(Option::is_none) {
            c[i] = Some(sim);
            i as u32 + 1
        } else {
            c.push(Some(sim));
            c.len() as u32
        }
    })
}

fn with_sim<R>(handle: u32, f: impl FnOnce(&mut AnySim) -> R) -> Option<R> {
    SIMS.with(|c| {
        c.borrow_mut()
            .get_mut((handle as usize).wrapping_sub(1))
            .and_then(Option::as_mut)
            .map(f)
    })
}

/// Number of `f32` values in a parameter block, see [`read_params`].
pub const PARAM_COUNT: usize = 9;

/// Reads a parameter block: `link_distance, link_strength, charge, theta, center,
/// velocity_decay, alpha_min, cooling_ticks, distance_min`. A null pointer gives the defaults.
unsafe fn read_params(ptr: *const f32) -> ForceParams {
    if ptr.is_null() {
        return ForceParams::default();
    }
    let p = unsafe { slice(ptr, PARAM_COUNT) };
    ForceParams {
        link_distance: p[0],
        link_strength: p[1],
        charge: p[2],
        theta: p[3],
        center: p[4],
        velocity_decay: p[5],
        alpha_min: p[6],
        cooling_ticks: p[7].max(2.0) as u32,
        distance_min: p[8],
    }
}

/// Writes the default parameter block into `out` (`PARAM_COUNT` values).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_default_params(out: *mut f32) {
    let d = ForceParams::default();
    let values = [
        d.link_distance,
        d.link_strength,
        d.charge,
        d.theta,
        d.center,
        d.velocity_decay,
        d.alpha_min,
        d.cooling_ticks as f32,
        d.distance_min,
    ];
    unsafe { std::slice::from_raw_parts_mut(out, PARAM_COUNT) }.copy_from_slice(&values);
}

/// Starts a force simulation on the links of the matrix `csr`; returns its handle, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_new(csr: u32, params: *const f32, seed: u32) -> u32 {
    let params = unsafe { read_params(params) };
    if params.values().iter().any(|v| !v.is_finite()) {
        return fail(&"simulation parameters must be finite");
    }
    with_csr(csr, |m| AnySim::Two(Simulation::new(m, params, seed)))
        .map_or_else(|| fail(&"unknown matrix handle"), store_sim)
}

/// Like `sa_sim_new`, with each link's stiffness multiplied by its weight in `csr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_new_weighted(csr: u32, params: *const f32, seed: u32) -> u32 {
    let params = unsafe { read_params(params) };
    if params.values().iter().any(|v| !v.is_finite()) {
        return fail(&"simulation parameters must be finite");
    }
    with_csr(csr, |m| {
        AnySim::Two(Simulation::with_weights(m, params, seed))
    })
    .map_or_else(|| fail(&"unknown matrix handle"), store_sim)
}

/// Moves every node to `x[i], y[i]` (`n` values each); returns 1, or 0 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_set_positions(
    handle: u32,
    x: *const f32,
    y: *const f32,
    n: u32,
) -> u32 {
    let (x, y) = unsafe { (slice_or_empty(x, n as usize), slice_or_empty(y, n as usize)) };
    match with_sim(handle, |s| s.set_positions(x, y, None)) {
        Some(Ok(())) => 1,
        Some(Err(e)) => fail(&e),
        None => fail(&"unknown simulation handle"),
    }
}

/// Sets the group of each node (`n` values) for the cohesion force; returns 1, or 0 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_set_groups(handle: u32, groups: *const u32, n: u32) -> u32 {
    let groups = unsafe { slice_or_empty(groups, n as usize) };
    match with_sim(handle, |s| s.set_groups(groups)) {
        Some(Ok(())) => 1,
        Some(Err(e)) => fail(&e),
        None => fail(&"unknown simulation handle"),
    }
}

/// Sets the target of each node (`n` values each) for the anchoring force; returns 1, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_set_anchors(
    handle: u32,
    x: *const f32,
    y: *const f32,
    n: u32,
) -> u32 {
    let (x, y) = unsafe { (slice_or_empty(x, n as usize), slice_or_empty(y, n as usize)) };
    match with_sim(handle, |s| s.set_anchors(x, y, None)) {
        Some(Ok(())) => 1,
        Some(Err(e)) => fail(&e),
        None => fail(&"unknown simulation handle"),
    }
}

/// Sets cohesion (0 to 1), anchoring (0 to 1) and the collision radius; returns 1, or 0.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_set_extra(handle: u32, cohesion: f32, anchor: f32, collide: f32) -> u32 {
    with_sim(handle, |s| {
        s.set_cohesion(cohesion);
        s.set_anchor(anchor);
        s.set_collide(collide);
    })
    .map_or_else(|| fail(&"unknown simulation handle"), |()| 1)
}

/// Replaces the parameters of a simulation; returns 1, or 0 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_set_params(handle: u32, params: *const f32) -> u32 {
    let params = unsafe { read_params(params) };
    if params.values().iter().any(|v| !v.is_finite()) {
        return fail(&"simulation parameters must be finite");
    }
    with_sim(handle, |s| s.set_params(params))
        .map_or_else(|| fail(&"unknown simulation handle"), |()| 1)
}

/// Runs up to `ticks` ticks; returns the temperature, or -1 for an unknown handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_step(handle: u32, ticks: u32) -> f32 {
    with_sim(handle, |s| s.step(ticks)).unwrap_or(-1.0)
}

/// Current temperature, or -1 for an unknown handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_alpha(handle: u32) -> f32 {
    with_sim(handle, |s| s.alpha()).unwrap_or(-1.0)
}

/// Kinetic energy, or -1 for an unknown handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_energy(handle: u32) -> f64 {
    with_sim(handle, |s| s.kinetic_energy()).unwrap_or(-1.0)
}

/// Number of nodes (0 for an unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_n(handle: u32) -> u32 {
    with_sim(handle, |s| s.n() as u32).unwrap_or(0)
}

/// Pointer to the `n` horizontal positions (valid until the next call on this handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_x(handle: u32) -> *const f32 {
    with_sim(handle, |s| s.x().as_ptr()).unwrap_or(std::ptr::null())
}

/// Pointer to the `n` vertical positions.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_y(handle: u32) -> *const f32 {
    with_sim(handle, |s| s.y().as_ptr()).unwrap_or(std::ptr::null())
}

/// Fixes node `i` at `(x, y)`; returns 1, or 0 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_pin(handle: u32, i: u32, x: f32, y: f32) -> u32 {
    if !(x.is_finite() && y.is_finite()) {
        return fail(&"pin position must be finite");
    }
    match with_sim(handle, |s| {
        (i as usize) < s.n() && {
            s.pin(i as usize, x, y, None);
            true
        }
    }) {
        Some(true) => 1,
        Some(false) => fail(&"node index out of range"),
        None => fail(&"unknown simulation handle"),
    }
}

/// Releases node `i`; returns 1, or 0 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_unpin(handle: u32, i: u32) -> u32 {
    match with_sim(handle, |s| {
        (i as usize) < s.n() && {
            s.unpin(i as usize);
            true
        }
    }) {
        Some(true) => 1,
        Some(false) => fail(&"node index out of range"),
        None => fail(&"unknown simulation handle"),
    }
}

/// Sets the temperature.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_reheat(handle: u32, alpha: f32) {
    with_sim(handle, |s| s.reheat(alpha));
}

/// Writes the default 3D parameter block (`theta = 0.6`) into `out` (`PARAM_COUNT` values).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_default_params3(out: *mut f32) {
    let d = ForceParams::default_3d();
    let values = [
        d.link_distance,
        d.link_strength,
        d.charge,
        d.theta,
        d.center,
        d.velocity_decay,
        d.alpha_min,
        d.cooling_ticks as f32,
        d.distance_min,
    ];
    unsafe { std::slice::from_raw_parts_mut(out, PARAM_COUNT) }.copy_from_slice(&values);
}

/// Starts a 3D force simulation on the links of `csr` (0 for `params`: the 3D defaults).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_new3(csr: u32, params: *const f32, seed: u32) -> u32 {
    let params = if params.is_null() {
        ForceParams::default_3d()
    } else {
        unsafe { read_params(params) }
    };
    if params.values().iter().any(|v| !v.is_finite()) {
        return fail(&"simulation parameters must be finite");
    }
    with_csr(csr, |m| AnySim::Three(Simulation3::new(m, params, seed)))
        .map_or_else(|| fail(&"unknown matrix handle"), store_sim)
}

/// Like `sa_sim_new3`, with each link's stiffness multiplied by its weight.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_new3_weighted(csr: u32, params: *const f32, seed: u32) -> u32 {
    let params = if params.is_null() {
        ForceParams::default_3d()
    } else {
        unsafe { read_params(params) }
    };
    if params.values().iter().any(|v| !v.is_finite()) {
        return fail(&"simulation parameters must be finite");
    }
    with_csr(csr, |m| {
        AnySim::Three(Simulation3::with_weights(m, params, seed))
    })
    .map_or_else(|| fail(&"unknown matrix handle"), store_sim)
}

/// Number of dimensions of a simulation (2 or 3), or 0 for an unknown handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_dims(handle: u32) -> u32 {
    with_sim(handle, |s| if s.z().is_some() { 3 } else { 2 }).unwrap_or(0)
}

/// Pointer to the `n` third coordinates of a 3D simulation (null in 2D).
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_z(handle: u32) -> *const f32 {
    with_sim(handle, |s| s.z().map_or(std::ptr::null(), <[f32]>::as_ptr))
        .unwrap_or(std::ptr::null())
}

/// Fixes node `i` at `(x, y, z)` (z ignored in 2D); returns 1, or 0 on failure.
#[allow(clippy::many_single_char_names)] // h, i, n, x, y, z: handle, node, count, coordinates
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_pin3(handle: u32, i: u32, x: f32, y: f32, z: f32) -> u32 {
    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
        return fail(&"pin position must be finite");
    }
    match with_sim(handle, |s| {
        (i as usize) < s.n() && {
            s.pin(i as usize, x, y, Some(z));
            true
        }
    }) {
        Some(true) => 1,
        Some(false) => fail(&"node index out of range"),
        None => fail(&"unknown simulation handle"),
    }
}

/// Moves every node to `(x, y, z)` (`n` values each; z ignored in 2D); returns 1, or 0.
#[allow(clippy::many_single_char_names)] // h, i, n, x, y, z: handle, node, count, coordinates
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_set_positions3(
    handle: u32,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    n: u32,
) -> u32 {
    let (x, y, z) = unsafe {
        (
            slice_or_empty(x, n as usize),
            slice_or_empty(y, n as usize),
            slice_or_empty(z, n as usize),
        )
    };
    match with_sim(handle, |s| s.set_positions(x, y, Some(z))) {
        Some(Ok(())) => 1,
        Some(Err(e)) => fail(&e),
        None => fail(&"unknown simulation handle"),
    }
}

/// Sets the target of each node in 3D (`n` values each; z ignored in 2D); returns 1, or 0.
#[allow(clippy::many_single_char_names)] // h, i, n, x, y, z: handle, node, count, coordinates
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_sim_set_anchors3(
    handle: u32,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    n: u32,
) -> u32 {
    let (x, y, z) = unsafe {
        (
            slice_or_empty(x, n as usize),
            slice_or_empty(y, n as usize),
            slice_or_empty(z, n as usize),
        )
    };
    match with_sim(handle, |s| s.set_anchors(x, y, Some(z))) {
        Some(Ok(())) => 1,
        Some(Err(e)) => fail(&e),
        None => fail(&"unknown simulation handle"),
    }
}

/// Releases a simulation.
#[unsafe(no_mangle)]
pub extern "C" fn sa_sim_drop(handle: u32) {
    SIMS.with(|c| {
        if let Some(slot) = c.borrow_mut().get_mut((handle as usize).wrapping_sub(1)) {
            *slot = None;
        }
    });
}
