//! Community detection exports: Leiden, consensus, hierarchy, quality and agreement measures,
//! connected components. Same conventions as the rest of the ABI (see `docs/ABI.md`).
//!
//! Results of `sa_leiden`, `sa_consensus` and `sa_hierarchy` live behind a **partition handle**
//! holding one level (Leiden, consensus) or one level per resolution (hierarchy); the accessors
//! take the handle and a level index.

use crate::{fail, slice, with_csr};
use semantic_atlas_engine::consensus::{ConsensusOptions, consensus, hierarchy};
use semantic_atlas_engine::leiden::{
    Communities, LeidenOptions, Objective, leiden, merge_small_clusters,
};
use semantic_atlas_engine::partition::connected_components;
use semantic_atlas_engine::quality::{
    AmiNormalization, adjusted_mutual_information, adjusted_rand_index, conductance, cpm,
    modularity,
};
use std::cell::RefCell;

/// Number of `f64` values in a community parameter block, see [`sa_leiden_default_params`].
pub const LEIDEN_PARAM_COUNT: usize = 7;

struct Level {
    membership: Vec<u32>,
    clusters: u32,
    quality: f64,
    resolution: f64,
    iterations: u32,
    stable: bool,
    cluster_stability: Vec<f64>,
    node_stability: Vec<f64>,
    parent: Vec<u32>,
    parent_overlap: Vec<f64>,
}

impl Level {
    fn plain(c: Communities, resolution: f64) -> Self {
        Self {
            clusters: c.clusters as u32,
            membership: c.membership,
            quality: c.quality,
            resolution,
            iterations: c.iterations,
            stable: c.stable,
            cluster_stability: Vec::new(),
            node_stability: Vec::new(),
            parent: Vec::new(),
            parent_overlap: Vec::new(),
        }
    }
}

thread_local! {
    static PARTITIONS: RefCell<Vec<Option<Vec<Level>>>> = const { RefCell::new(Vec::new()) };
}

fn store(levels: Vec<Level>) -> u32 {
    PARTITIONS.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(i) = c.iter().position(Option::is_none) {
            c[i] = Some(levels);
            i as u32 + 1
        } else {
            c.push(Some(levels));
            c.len() as u32
        }
    })
}

fn with_level<R>(handle: u32, level: u32, f: impl FnOnce(&Level) -> R) -> Option<R> {
    PARTITIONS.with(|c| {
        c.borrow()
            .get((handle as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .and_then(|levels| levels.get(level as usize))
            .map(f)
    })
}

fn ptr_or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() {
        std::ptr::null()
    } else {
        v.as_ptr()
    }
}

/// Reads an integer parameter stored as `f64`.
fn integer(x: f64, name: &'static str) -> Result<u32, &'static str> {
    if x.is_finite() && x >= 0.0 && x <= f64::from(u32::MAX) && x.fract() == 0.0 {
        Ok(x as u32)
    } else {
        Err(name)
    }
}

/// Reads a parameter block: `objective` (0 modularity, 1 CPM), `resolution`, `theta`,
/// `max_iterations` (0 until stable), `seed`, `min_size`, `runs`. A null pointer gives the defaults.
unsafe fn read_params(ptr: *const f64) -> Result<ConsensusOptions, &'static str> {
    if ptr.is_null() {
        return Ok(ConsensusOptions::default());
    }
    let p = unsafe { slice(ptr, LEIDEN_PARAM_COUNT) };
    let objective = match p[0] {
        0.0 => Objective::Modularity,
        1.0 => Objective::Cpm,
        _ => return Err("objective must be 0 (modularity) or 1 (CPM)"),
    };
    Ok(ConsensusOptions {
        leiden: LeidenOptions {
            objective,
            resolution: p[1],
            theta: p[2],
            max_iterations: integer(p[3], "maxIterations must be a non-negative integer")?,
            seed: integer(p[4], "seed must be an integer in [0, 2^32)")?,
            min_size: integer(p[5], "minSize must be a non-negative integer")?,
        },
        runs: integer(p[6], "runs must be a non-negative integer")?,
    })
}

/// Writes the default parameter block into `out` (`LEIDEN_PARAM_COUNT` values).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_leiden_default_params(out: *mut f64) {
    let d = ConsensusOptions::default();
    let values = [
        0.0,
        d.leiden.resolution,
        d.leiden.theta,
        f64::from(d.leiden.max_iterations),
        f64::from(d.leiden.seed),
        f64::from(d.leiden.min_size),
        f64::from(d.runs),
    ];
    unsafe { std::slice::from_raw_parts_mut(out, LEIDEN_PARAM_COUNT) }.copy_from_slice(&values);
}

/// Leiden on the matrix `csr`; `initial` (`initial_len` labels, `u32::MAX` for none) and `fixed`
/// (`fixed_len` bytes, 0 or 1, `fixed_len` equal to the number of nodes) may be null. Returns a
/// partition handle, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_leiden(
    csr: u32,
    params: *const f64,
    initial: *const u32,
    initial_len: u32,
    fixed: *const u8,
    fixed_len: u32,
) -> u32 {
    let opts = match unsafe { read_params(params) } {
        Ok(o) => o.leiden,
        Err(e) => return fail(&e),
    };
    let initial = (!initial.is_null()).then(|| unsafe { slice(initial, initial_len as usize) });
    let fixed: Option<Vec<bool>> = (!fixed.is_null()).then(|| {
        unsafe { slice(fixed, fixed_len as usize) }
            .iter()
            .map(|&b| b != 0)
            .collect()
    });
    match with_csr(csr, |g| leiden(g, &opts, initial, fixed.as_deref())) {
        None => fail(&"unknown matrix handle"),
        Some(Err(e)) => fail(&e),
        Some(Ok(c)) => store(vec![Level::plain(c, opts.resolution)]),
    }
}

fn consensus_level(c: semantic_atlas_engine::consensus::Consensus, resolution: f64) -> Level {
    Level {
        cluster_stability: c.cluster_stability,
        node_stability: c.node_stability,
        ..Level::plain(c.communities, resolution)
    }
}

/// Consensus of `runs` Leiden runs on the matrix `csr`; returns a partition handle, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_consensus(csr: u32, params: *const f64) -> u32 {
    let opts = match unsafe { read_params(params) } {
        Ok(o) => o,
        Err(e) => return fail(&e),
    };
    match with_csr(csr, |g| consensus(g, &opts)) {
        None => fail(&"unknown matrix handle"),
        Some(Err(e)) => fail(&e),
        Some(Ok(c)) => store(vec![consensus_level(c, opts.leiden.resolution)]),
    }
}

/// Consensus partitions at `levels` strictly increasing resolutions (`f64`), coarse to fine; the
/// `resolution` of `params` is ignored. Returns a partition handle with one level per resolution.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_hierarchy(
    csr: u32,
    params: *const f64,
    resolutions: *const f64,
    levels: u32,
) -> u32 {
    let opts = match unsafe { read_params(params) } {
        Ok(o) => o,
        Err(e) => return fail(&e),
    };
    let resolutions = unsafe { slice(resolutions, levels as usize) };
    match with_csr(csr, |g| hierarchy(g, resolutions, &opts)) {
        None => fail(&"unknown matrix handle"),
        Some(Err(e)) => fail(&e),
        Some(Ok(h)) => store(
            h.into_iter()
                .map(|l| Level {
                    parent: l.parent,
                    parent_overlap: l.parent_overlap,
                    ..consensus_level(l.consensus, l.resolution)
                })
                .collect(),
        ),
    }
}

/// Number of levels of a partition handle (0 for an unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_levels(handle: u32) -> u32 {
    PARTITIONS.with(|c| {
        c.borrow()
            .get((handle as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .map_or(0, |l| l.len() as u32)
    })
}

/// Number of nodes of a level.
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_n(handle: u32, level: u32) -> u32 {
    with_level(handle, level, |l| l.membership.len() as u32).unwrap_or(0)
}

/// Number of clusters of a level.
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_clusters(handle: u32, level: u32) -> u32 {
    with_level(handle, level, |l| l.clusters).unwrap_or(0)
}

/// Pointer to the `n` canonical labels of a level.
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_membership(handle: u32, level: u32) -> *const u32 {
    with_level(handle, level, |l| ptr_or_null(&l.membership)).unwrap_or(std::ptr::null())
}

/// Quality of a level on the input graph (NaN for an unknown handle).
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_quality(handle: u32, level: u32) -> f64 {
    with_level(handle, level, |l| l.quality).unwrap_or(f64::NAN)
}

/// Resolution of a level.
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_resolution(handle: u32, level: u32) -> f64 {
    with_level(handle, level, |l| l.resolution).unwrap_or(f64::NAN)
}

/// Iterations run for a level, plus 2^31 if the last one changed nothing.
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_iterations(handle: u32, level: u32) -> u32 {
    with_level(handle, level, |l| {
        l.iterations | (u32::from(l.stable) << 31)
    })
    .unwrap_or(0)
}

/// Pointer to the `clusters` stability scores of a level (null without consensus).
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_cluster_stability(handle: u32, level: u32) -> *const f64 {
    with_level(handle, level, |l| ptr_or_null(&l.cluster_stability)).unwrap_or(std::ptr::null())
}

/// Pointer to the `n` node stability scores of a level (null without consensus).
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_node_stability(handle: u32, level: u32) -> *const f64 {
    with_level(handle, level, |l| ptr_or_null(&l.node_stability)).unwrap_or(std::ptr::null())
}

/// Pointer to the `clusters` parent labels of a level in the previous level (null for level 0).
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_parent(handle: u32, level: u32) -> *const u32 {
    with_level(handle, level, |l| ptr_or_null(&l.parent)).unwrap_or(std::ptr::null())
}

/// Pointer to the `clusters` shares of each cluster inside its parent (null for level 0).
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_parent_overlap(handle: u32, level: u32) -> *const f64 {
    with_level(handle, level, |l| ptr_or_null(&l.parent_overlap)).unwrap_or(std::ptr::null())
}

/// Releases a partition handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_parts_drop(handle: u32) {
    PARTITIONS.with(|c| {
        if let Some(slot) = c.borrow_mut().get_mut((handle as usize).wrapping_sub(1)) {
            *slot = None;
        }
    });
}

/// A count as returned to the host (the counts are at most the number of nodes, below 2^31).
fn count(k: usize) -> i32 {
    i32::try_from(k).unwrap_or(i32::MAX)
}

fn fail_count(message: &dyn std::fmt::Display) -> i32 {
    fail(message);
    -1
}

fn nan_on_error(r: Option<Result<f64, semantic_atlas_engine::partition::CommunityError>>) -> f64 {
    match r {
        None => {
            fail(&"unknown matrix handle");
            f64::NAN
        }
        Some(Err(e)) => {
            fail(&e);
            f64::NAN
        }
        Some(Ok(x)) => x,
    }
}

/// Modularity of `n` labels on the matrix `csr`; NaN on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_modularity(
    csr: u32,
    membership: *const u32,
    n: u32,
    resolution: f64,
) -> f64 {
    let m = unsafe { slice(membership, n as usize) };
    nan_on_error(with_csr(csr, |g| modularity(g, m, resolution)))
}

/// CPM quality of `n` labels on the matrix `csr`; NaN on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_cpm_quality(
    csr: u32,
    membership: *const u32,
    n: u32,
    resolution: f64,
) -> f64 {
    let m = unsafe { slice(membership, n as usize) };
    nan_on_error(with_csr(csr, |g| cpm(g, m, resolution)))
}

/// Conductance of each label (labels below `n`) into `out` (room for `n` values); returns the
/// number of values written (max label + 1), or -1 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_conductance(
    csr: u32,
    membership: *const u32,
    n: u32,
    out: *mut f64,
) -> i32 {
    let m = unsafe { slice(membership, n as usize) };
    match with_csr(csr, |g| conductance(g, m)) {
        None => fail_count(&"unknown matrix handle"),
        Some(Err(e)) => fail_count(&e),
        Some(Ok(v)) => {
            if !v.is_empty() {
                unsafe { std::slice::from_raw_parts_mut(out, v.len()) }.copy_from_slice(&v);
            }
            count(v.len())
        }
    }
}

/// Adjusted Rand index of two partitions of `n` nodes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_ari(a: *const u32, b: *const u32, n: u32) -> f64 {
    let (a, b) = unsafe { (slice(a, n as usize), slice(b, n as usize)) };
    nan_on_error(Some(adjusted_rand_index(a, b)))
}

/// Adjusted mutual information of two partitions of `n` nodes; `normalization` 0 arithmetic,
/// 1 max. NaN on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_ami(a: *const u32, b: *const u32, n: u32, normalization: u32) -> f64 {
    let norm = match normalization {
        0 => AmiNormalization::Arithmetic,
        1 => AmiNormalization::Max,
        _ => {
            fail(&"normalization must be 0 (arithmetic) or 1 (max)");
            return f64::NAN;
        }
    };
    let (a, b) = unsafe { (slice(a, n as usize), slice(b, n as usize)) };
    nan_on_error(Some(adjusted_mutual_information(a, b, norm)))
}

/// Connected components of the matrix `csr`: labels into `out` (`n` values); returns their
/// number, or -1 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_connected_components(csr: u32, out: *mut u32) -> i32 {
    match with_csr(csr, connected_components) {
        None => fail_count(&"unknown matrix handle"),
        Some(Err(e)) => fail_count(&e),
        Some(Ok((labels, k))) => {
            if !labels.is_empty() {
                unsafe { std::slice::from_raw_parts_mut(out, labels.len()) }
                    .copy_from_slice(&labels);
            }
            count(k)
        }
    }
}

/// Merges the clusters smaller than `min_size` (see the engine's `merge_small_clusters`): canonical
/// labels into `out` (`n` values); returns the number of clusters, or -1 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_merge_small_clusters(
    csr: u32,
    membership: *const u32,
    n: u32,
    min_size: u32,
    out: *mut u32,
) -> i32 {
    let m = unsafe { slice(membership, n as usize) };
    match with_csr(csr, |g| merge_small_clusters(g, m, min_size)) {
        None => fail_count(&"unknown matrix handle"),
        Some(Err(e)) => fail_count(&e),
        Some(Ok(labels)) => {
            let k = labels.iter().max().map_or(0, |&x| count(x as usize + 1));
            if !labels.is_empty() {
                unsafe { std::slice::from_raw_parts_mut(out, labels.len()) }
                    .copy_from_slice(&labels);
            }
            k
        }
    }
}
