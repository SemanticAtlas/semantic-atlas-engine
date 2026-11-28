//! C ABI of the graph and vector measures: kNN graphs, similarity distribution, hubness,
//! centralities, structure, roles and silhouette (see docs/ABI.md and docs/METRICS.md).
//!
//! Same conventions as the rest of the module: the host allocates inputs and outputs with
//! `sa_alloc`, matrices are CSR handles, and a failure returns 0 (or -1 for functions returning
//! a count) with its message at `sa_last_error_ptr()`.

use super::{fail, slice, store, with_csr};
use semantic_atlas_engine::centrality::{self, BetweennessOptions, PagerankOptions};
use semantic_atlas_engine::connected;
use semantic_atlas_engine::graph::Csr;
use semantic_atlas_engine::hubness::{self, HubCorrection};
use semantic_atlas_engine::knn::{
    self, ExactSearch, KnnLists, NeighbourSearch, Path, Symmetrization, VectorSet,
};
use semantic_atlas_engine::roles;
use semantic_atlas_engine::silhouette::{self, Sampling};
use semantic_atlas_engine::similarity::{self, SimilarityDistribution};
use semantic_atlas_engine::structure;
use std::cell::RefCell;

thread_local! {
    static KNNS: RefCell<Vec<Option<KnnLists>>> = const { RefCell::new(Vec::new()) };
}

const UNKNOWN_MATRIX: &str = "unknown matrix handle";
const UNKNOWN_KNN: &str = "unknown kNN handle";

/// Mutable output slice; empty for `len == 0`.
///
/// Safety: `ptr` must point to `len` writable values allocated with `sa_alloc`.
unsafe fn out<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

/// A count as `i32` (the ABI returns -1 on failure).
fn count(len: usize) -> i32 {
    i32::try_from(len).unwrap_or(i32::MAX)
}

/// -1 after recording the error.
fn fail_count(message: &dyn std::fmt::Display) -> i32 {
    fail(message);
    -1
}

fn store_knn(lists: KnnLists) -> u32 {
    KNNS.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(i) = c.iter().position(Option::is_none) {
            c[i] = Some(lists);
            i as u32 + 1
        } else {
            c.push(Some(lists));
            c.len() as u32
        }
    })
}

fn with_knn<R>(handle: u32, f: impl FnOnce(&KnnLists) -> R) -> Option<R> {
    KNNS.with(|c| {
        c.borrow()
            .get((handle as usize).wrapping_sub(1))
            .and_then(Option::as_ref)
            .map(f)
    })
}

/// Safety: `ptr` must point to `n * dims` values.
unsafe fn vectors<'a>(
    ptr: *const f32,
    n: u32,
    dims: u32,
) -> Result<VectorSet<'a>, semantic_atlas_engine::measure::MeasureError> {
    let len = (n as usize).saturating_mul(dims as usize);
    VectorSet::new(unsafe { slice(ptr, len) }, n as usize, dims as usize)
}

/// Default `k` for `n` nodes: `round(sqrt(n))` clamped to `[5, 15]`.
#[unsafe(no_mangle)]
pub extern "C" fn sa_knn_default_k(n: u32) -> u32 {
    knn::default_k(n as usize) as u32
}

/// Exact kNN lists of `n` vectors of `dims` values (`path` 0: fastest kernel, 1: portable);
/// returns a kNN handle, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_knn_new(
    vectors_ptr: *const f32,
    n: u32,
    dims: u32,
    k: u32,
    path: u32,
) -> u32 {
    let search = match path {
        0 => ExactSearch::default(),
        1 => ExactSearch::with_path(Path::Portable),
        _ => return fail(&"unknown kernel path"),
    };
    match unsafe { vectors(vectors_ptr, n, dims) }.and_then(|v| search.all_knn(&v, k as usize)) {
        Ok(lists) => store_knn(lists),
        Err(e) => fail(&e),
    }
}

/// Number of nodes of a kNN handle (0 if unknown).
#[unsafe(no_mangle)]
pub extern "C" fn sa_knn_n(handle: u32) -> u32 {
    with_knn(handle, |l| l.n() as u32).unwrap_or(0)
}

/// Neighbours per node of a kNN handle (0 if unknown).
#[unsafe(no_mangle)]
pub extern "C" fn sa_knn_k(handle: u32) -> u32 {
    with_knn(handle, |l| l.k() as u32).unwrap_or(0)
}

/// Pointer to the `n * k` neighbour indices, row by row, most similar first.
#[unsafe(no_mangle)]
pub extern "C" fn sa_knn_ids(handle: u32) -> *const u32 {
    with_knn(handle, |l| l.ids().as_ptr()).unwrap_or(std::ptr::null())
}

/// Pointer to the `n * k` similarities.
#[unsafe(no_mangle)]
pub extern "C" fn sa_knn_sims(handle: u32) -> *const f32 {
    with_knn(handle, |l| l.similarities().as_ptr()).unwrap_or(std::ptr::null())
}

/// Directed kNN graph of a kNN handle, as a new matrix handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_knn_directed(handle: u32) -> u32 {
    with_knn(handle, KnnLists::to_csr).map_or_else(|| fail(&UNKNOWN_KNN), store)
}

/// Symmetric kNN graph (`mode` 0: union, 1: mutual), as a new matrix handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_knn_symmetric(handle: u32, mode: u32) -> u32 {
    let mode = match mode {
        0 => Symmetrization::Union,
        1 => Symmetrization::Mutual,
        _ => return fail(&"unknown symmetrisation mode"),
    };
    with_knn(handle, |l| l.symmetric(mode)).map_or_else(|| fail(&UNKNOWN_KNN), store)
}

/// Releases a kNN handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_knn_drop(handle: u32) {
    KNNS.with(|c| {
        if let Some(slot) = c.borrow_mut().get_mut((handle as usize).wrapping_sub(1)) {
            *slot = None;
        }
    });
}

/// Sorted similarities of `pairs` random pairs (every pair if there are at most `pairs`) into
/// `out_sample` (room for `pairs` values), and centiles 0 to 100 into `out_centiles` (101
/// `f64`). Returns the sample size, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_similarity_sample(
    vectors_ptr: *const f32,
    n: u32,
    dims: u32,
    pairs: u32,
    seed: u32,
    out_sample: *mut f32,
    out_centiles: *mut f64,
) -> i32 {
    let dist = unsafe { vectors(vectors_ptr, n, dims) }
        .and_then(|v| SimilarityDistribution::sample(&v, pairs as usize, seed));
    match dist {
        Ok(d) => {
            unsafe { out(out_sample, d.len()) }.copy_from_slice(d.values());
            unsafe { out(out_centiles, 101) }.copy_from_slice(&d.centiles());
            count(d.len())
        }
        Err(e) => fail_count(&e),
    }
}

/// Centiles (`f64`, in `[0, 100]`) of `m` similarities against a sorted sample of `len`
/// values. Returns 1, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_similarity_centile_of(
    sample: *const f32,
    len: u32,
    sims: *const f32,
    m: u32,
    out_centiles: *mut f64,
) -> u32 {
    let sample = unsafe { slice(sample, len as usize) }.to_vec();
    match SimilarityDistribution::from_sorted(sample) {
        Ok(d) => {
            let sims = unsafe { slice(sims, m as usize) };
            for (o, &s) in unsafe { out(out_centiles, m as usize) }
                .iter_mut()
                .zip(sims)
            {
                *o = d.centile_of(s);
            }
            1
        }
        Err(e) => fail(&e),
    }
}

/// Near-duplicate pairs of the directed kNN graph `knn`: similarity at least
/// `max(floor, quantile(centile / 100))` of the sorted sample. Returns a matrix handle with one
/// entry `a -> b`, `a < b`, per pair (weight = similarity), and writes the threshold.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_near_duplicates(
    knn_csr: u32,
    sample: *const f32,
    len: u32,
    centile: f64,
    floor: f32,
    out_threshold: *mut f32,
) -> u32 {
    let sample = unsafe { slice(sample, len as usize) }.to_vec();
    let dist = match SimilarityDistribution::from_sorted(sample) {
        Ok(d) => d,
        Err(e) => return fail(&e),
    };
    if !(centile.is_finite() && floor.is_finite()) {
        return fail(&"centile and floor must be finite");
    }
    let Some((threshold, pairs)) = with_csr(knn_csr, |g| {
        similarity::near_duplicates(g, &dist, centile, floor)
    }) else {
        return fail(&UNKNOWN_MATRIX);
    };
    unsafe { out(out_threshold, 1)[0] = threshold };
    let rows: Vec<u32> = pairs.iter().map(|p| p.a).collect();
    let cols: Vec<u32> = pairs.iter().map(|p| p.b).collect();
    let vals: Vec<f32> = pairs.iter().map(|p| p.similarity).collect();
    let n = with_csr(knn_csr, Csr::n).unwrap_or(0);
    match Csr::from_triplets(n, &rows, &cols, &vals) {
        Ok(m) => store(m),
        Err(e) => fail(&e),
    }
}

/// Isolation `1 - s` (nearest similarity of each row of `knn`) into `out` (`n` `f32`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_isolation(knn_csr: u32, out_values: *mut f32) -> u32 {
    with_csr(knn_csr, |g| {
        let v = similarity::isolation(g);
        unsafe { out(out_values, v.len()) }.copy_from_slice(&v);
    })
    .map_or_else(|| fail(&UNKNOWN_MATRIX), |()| 1)
}

/// k-occurrence of the best `k` entries of each row (`k = 0`: whole rows) into `out_counts`
/// (`n` `u32`), and `skewness, mean, std, max, antihubs` into `out_stats` (5 `f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_hubness(
    csr: u32,
    k: u32,
    out_counts: *mut u32,
    out_stats: *mut f64,
) -> u32 {
    with_csr(csr, |g| {
        let h = hubness::hubness(g, k as usize);
        unsafe { out(out_counts, h.counts.len()) }.copy_from_slice(&h.counts);
        unsafe { out(out_stats, 5) }.copy_from_slice(&[
            h.skewness,
            h.mean,
            h.std,
            f64::from(h.max),
            h.antihubs as f64,
        ]);
    })
    .map_or_else(|| fail(&UNKNOWN_MATRIX), |()| 1)
}

/// Hubness correction of the candidate kNN graph `csr` keeping `k` per node (`method` 0:
/// mutual, 1: shared neighbours, 2: local scaling). Returns the symmetric graph if `symmetric`
/// is 1, the directed corrected lists if 0, as a new matrix handle.
#[unsafe(no_mangle)]
pub extern "C" fn sa_correct_hubs(csr: u32, k: u32, method: u32, symmetric: u32) -> u32 {
    let method = match method {
        0 => HubCorrection::Mutual,
        1 => HubCorrection::SharedNeighbours,
        2 => HubCorrection::LocalScaling,
        _ => return fail(&"unknown hubness correction"),
    };
    with_csr(csr, |g| {
        let c = hubness::correct_hubs(g, k as usize, method);
        if symmetric == 0 {
            c.directed
        } else {
            c.symmetric
        }
    })
    .map_or_else(|| fail(&UNKNOWN_MATRIX), store)
}

/// In and out degrees (`u32`) and strengths (`f64`), `n` values each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_degrees(
    csr: u32,
    in_degree: *mut u32,
    out_degree: *mut u32,
    in_strength: *mut f64,
    out_strength: *mut f64,
) -> u32 {
    with_csr(csr, |g| {
        let d = centrality::degrees(g);
        let n = g.n();
        unsafe {
            out(in_degree, n).copy_from_slice(&d.in_degree);
            out(out_degree, n).copy_from_slice(&d.out_degree);
            out(in_strength, n).copy_from_slice(&d.in_strength);
            out(out_strength, n).copy_from_slice(&d.out_strength);
        }
    })
    .map_or_else(|| fail(&UNKNOWN_MATRIX), |()| 1)
}

/// `PageRank` scores into `out_scores` (`n` `f64`). `personalization` points to `n` `f64`, or
/// is 0 for the uniform distribution. Returns the number of iterations, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_pagerank(
    csr: u32,
    damping: f64,
    tolerance: f64,
    max_iterations: u32,
    weighted: u32,
    personalization: *const f64,
    out_scores: *mut f64,
) -> i32 {
    let result = with_csr(csr, |g| {
        let opts = PagerankOptions {
            damping,
            tolerance,
            max_iterations: max_iterations as usize,
            weighted: weighted != 0,
            personalization: (!personalization.is_null())
                .then(|| unsafe { slice(personalization, g.n()) }.to_vec()),
        };
        centrality::pagerank(g, &opts)
    });
    match result {
        None => fail_count(&UNKNOWN_MATRIX),
        Some(Err(e)) => fail_count(&e),
        Some(Ok(pr)) => {
            unsafe { out(out_scores, pr.scores.len()) }.copy_from_slice(&pr.scores);
            count(pr.iterations)
        }
    }
}

/// Betweenness into `out_values` (`n` `f64`). `flags`: 1 weighted (weights are lengths),
/// 2 normalised, 4 directed. `sources` 0 uses every node, otherwise that many sampled with
/// `seed`. Returns 1, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_betweenness(
    csr: u32,
    flags: u32,
    sources: u32,
    seed: u32,
    out_values: *mut f64,
) -> u32 {
    let opts = BetweennessOptions {
        weighted: flags & 1 != 0,
        normalized: flags & 2 != 0,
        directed: flags & 4 != 0,
        sources: (sources != 0).then_some(sources as usize),
        seed,
    };
    match with_csr(csr, |g| centrality::betweenness(g, &opts)) {
        None => fail(&UNKNOWN_MATRIX),
        Some(Err(e)) => fail(&e),
        Some(Ok(b)) => {
            unsafe { out(out_values, b.len()) }.copy_from_slice(&b);
            1
        }
    }
}

/// Core numbers into `out_cores` (`n` `u32`). Returns 1, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_core_numbers(csr: u32, out_cores: *mut u32) -> u32 {
    with_csr(csr, |g| {
        let c = structure::core_numbers(g);
        unsafe { out(out_cores, c.len()) }.copy_from_slice(&c);
    })
    .map_or_else(|| fail(&UNKNOWN_MATRIX), |()| 1)
}

/// Articulation points, sorted, into `out_nodes` (room for `n` `u32`). Returns their number,
/// or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_articulation_points(csr: u32, out_nodes: *mut u32) -> i32 {
    with_csr(csr, |g| {
        let a = structure::articulation_points(g);
        unsafe { out(out_nodes, a.len()) }.copy_from_slice(&a);
        count(a.len())
    })
    .unwrap_or_else(|| fail_count(&UNKNOWN_MATRIX))
}

/// Bridges as `(a, b)` pairs, `a < b`, sorted, into `out_pairs` (room for `2 (n - 1)` `u32`).
/// Returns their number, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_bridges(csr: u32, out_pairs: *mut u32) -> i32 {
    with_csr(csr, |g| {
        let b = structure::bridges(g);
        let flat: Vec<u32> = b.iter().flat_map(|&(x, y)| [x, y]).collect();
        unsafe { out(out_pairs, flat.len()) }.copy_from_slice(&flat);
        count(b.len())
    })
    .unwrap_or_else(|| fail_count(&UNKNOWN_MATRIX))
}

/// Connected components (direction ignored): labels into `out_labels` (`n` `u32`). Returns
/// their number, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_metrics_components(csr: u32, out_labels: *mut u32) -> i32 {
    with_csr(csr, |g| {
        let c = connected::connected_components(g);
        unsafe { out(out_labels, c.labels.len()) }.copy_from_slice(&c.labels);
        count(c.count)
    })
    .unwrap_or_else(|| fail_count(&UNKNOWN_MATRIX))
}

/// Participation coefficient and within-module z-score (`n` `f64` each), role R1 to R7 and
/// simplified role (0 core, 1 connector, 2 peripheral) (`n` `u8` each) for the partition
/// `labels` (`n` `u32`). Returns 1, or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sa_roles(
    csr: u32,
    labels: *const u32,
    weighted: u32,
    out_participation: *mut f64,
    out_z: *mut f64,
    out_roles: *mut u8,
    out_simple: *mut u8,
) -> u32 {
    let result = with_csr(csr, |g| {
        let labels = unsafe { slice(labels, g.n()) };
        roles::roles(g, labels, weighted != 0)
    });
    match result {
        None => fail(&UNKNOWN_MATRIX),
        Some(Err(e)) => fail(&e),
        Some(Ok(r)) => {
            let n = r.roles.len();
            unsafe {
                out(out_participation, n).copy_from_slice(&r.participation);
                out(out_z, n).copy_from_slice(&r.within_module_z);
                for (o, role) in out(out_roles, n).iter_mut().zip(&r.roles) {
                    *o = *role as u8;
                }
                for (o, role) in out(out_simple, n).iter_mut().zip(&r.roles) {
                    *o = role.simple() as u8;
                }
            }
            1
        }
    }
}

/// Silhouette with the cosine distance of `n` vectors for the partition `labels` (`n` `u32`,
/// `c = max + 1` clusters). `sample` 0 evaluates every node, otherwise that many drawn with
/// `seed`. Writes the evaluated nodes (`u32`) and their values (`f64`) (room for `n` each), the
/// mean (`f64`) and evaluated size (`u32`) of each cluster (`c` each) and the overall mean.
/// Returns the number of evaluated nodes, or -1.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sa_silhouette(
    vectors_ptr: *const f32,
    n: u32,
    dims: u32,
    labels: *const u32,
    sample: u32,
    seed: u32,
    out_nodes: *mut u32,
    out_values: *mut f64,
    out_clusters: *mut f64,
    out_sizes: *mut u32,
    out_mean: *mut f64,
) -> i32 {
    let sampling = if sample == 0 {
        Sampling::Exact
    } else {
        Sampling::Nodes {
            count: sample as usize,
            seed,
        }
    };
    let labels = unsafe { slice(labels, n as usize) };
    let result = unsafe { vectors(vectors_ptr, n, dims) }
        .and_then(|v| silhouette::silhouette(&v, labels, sampling));
    match result {
        Err(e) => fail_count(&e),
        Ok(s) => {
            let (m, c) = (s.nodes.len(), s.clusters.len());
            unsafe {
                out(out_nodes, m).copy_from_slice(&s.nodes);
                out(out_values, m).copy_from_slice(&s.values);
                out(out_clusters, c).copy_from_slice(&s.clusters);
                out(out_sizes, c).copy_from_slice(&s.cluster_sizes);
                out(out_mean, 1)[0] = s.mean;
            }
            count(m)
        }
    }
}
