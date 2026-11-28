# WebAssembly ABI (engine version 1, embedding version 1)

The module exports plain C functions and its `memory`. It imports nothing. It is single-threaded.

## Conventions

- Inputs: the host allocates memory with `sa_alloc(bytes)` (8-byte aligned), copies its typed arrays in, calls the function, then frees the memory with `sa_free(ptr, bytes)`, giving the same size.
- Results stay behind **handles** (`u32`). `0` means failure. The UTF-8 message of the last failure is at `sa_last_error_ptr()`, with length `sa_last_error_len()`.
- The pointers returned by the accessors are valid until the handle is dropped. Any call may grow the memory, so the host creates its typed-array views just before reading, and copies the data out.
- `sa_abi_version()` returns `1`. The loader refuses any other version.

## Functions

| Function | Role |
|---|---|
| `sa_abi_version() -> u32` | ABI version |
| `sa_alloc(bytes) -> ptr`, `sa_free(ptr, bytes)` | Memory for inputs and outputs |
| `sa_last_error_ptr() -> ptr`, `sa_last_error_len() -> usize` | Message of the last failure |
| `sa_csr_from_triplets(n, rows, cols, vals, m) -> handle` | CSR matrix from `m` triplets (`u32`, `u32`, `f32`) |
| `sa_csr_transpose(h) -> handle`, `sa_csr_symmetrize(h) -> handle` | New matrix derived from `h` |
| `sa_csr_n(h)`, `sa_csr_nnz(h)` | Number of rows and of entries |
| `sa_csr_offsets(h)`, `sa_csr_targets(h)`, `sa_csr_weights(h)` | Pointers to the `n + 1` offsets, the `nnz` targets and the `nnz` weights |
| `sa_csr_drop(h)` | Releases a matrix |
| `sa_rng_fill(seed, out, len)` | First `len` outputs of the generator (cross-language checks) |
| `sa_sim_default_params(out)` | Writes the 9 default parameters (`f32`) |
| `sa_sim_new(csr, params, seed) -> handle` | Force simulation on the links of matrix `csr`; `params` points to 9 `f32` (`link_distance, link_strength, charge, theta, center, velocity_decay, alpha_min, cooling_ticks, distance_min`), or 0 for the defaults |
| `sa_sim_set_params(h, params) -> 1/0` | Replaces the parameters |
| `sa_sim_step(h, ticks) -> alpha` | Runs up to `ticks` ticks (fewer once stable); −1 for an unknown handle |
| `sa_sim_alpha(h)`, `sa_sim_energy(h)` | Temperature (`f32`), kinetic energy (`f64`) |
| `sa_sim_n(h)`, `sa_sim_x(h)`, `sa_sim_y(h)` | Number of nodes, pointers to the `n` positions (valid until the next call on `h`) |
| `sa_sim_pin(h, i, x, y) -> 1/0`, `sa_sim_unpin(h, i) -> 1/0` | Fixes or releases node `i` |
| `sa_sim_reheat(h, alpha)` | Sets the temperature |
| `sa_sim_drop(h)` | Releases a simulation |
| `sa_sim_new_weighted(csr, params, seed) -> handle` | Like `sa_sim_new`, each link's stiffness multiplied by its weight |
| `sa_sim_set_positions(h, x, y, n) -> 1/0` | Moves every node (`n` `f32` each) |
| `sa_sim_set_groups(h, groups, n) -> 1/0` | Group of each node (`u32`), for cohesion |
| `sa_sim_set_anchors(h, x, y, n) -> 1/0` | Target of each node, for anchoring |
| `sa_sim_set_extra(h, cohesion, anchor, collide) -> 1/0` | Cohesion and anchoring (0 to 1, clamped), collision radius |
| `sa_sim_default_params3(out)` | Writes the 9 default 3D parameters (`theta = 0.6`) |
| `sa_sim_new3(csr, params, seed) -> handle` | 3D force simulation (0 for `params`: the 3D defaults); every `sa_sim_*` function works on it |
| `sa_sim_new3_weighted(csr, params, seed) -> handle` | Same, each link's stiffness multiplied by its weight |
| `sa_sim_dims(h) -> 2/3` | Dimensions of a simulation, 0 for an unknown handle |
| `sa_sim_z(h) -> ptr` | The `n` third coordinates of a 3D simulation (null in 2D), valid until the next call |
| `sa_sim_pin3(h, i, x, y, z) -> 1/0` | Fixes node `i` in 3D (`z` ignored in 2D); `sa_sim_pin` on a 3D simulation keeps the node's `z` |
| `sa_sim_set_positions3(h, x, y, z, n) -> 1/0` | Moves every node in 3D (`z` ignored in 2D); `sa_sim_set_positions` on a 3D simulation keeps the `z` |
| `sa_sim_set_anchors3(h, x, y, z, n) -> 1/0` | Targets in 3D (`z` ignored in 2D); `sa_sim_set_anchors` on a 3D simulation puts them at `z = 0` |

## Graph and vector measures (`engine.wasm`, ABI version 1)

Added in version 1 (functions only, nothing changed). Definitions, cost and limits: [METRICS.md](METRICS.md). Output arrays are allocated by the host with `sa_alloc` and written by the call; functions returning a count return `-1` on failure, the others `0`, with the message at `sa_last_error_ptr()`. Matrices are CSR handles (`sa_csr_*`); undirected graphs are symmetric matrices.

| Function | Role |
|---|---|
| `sa_knn_default_k(n) -> u32` | `round(sqrt(n))` clamped to `[5, 15]` |
| `sa_knn_new(vectors, n, dims, k, path) -> handle` | Exact kNN lists of `n x dims` `f32` vectors (L2-normalised; cosine = dot product), `k` capped at `n - 1`. `path` 0: fastest kernel (`simd128`), 1: portable (same bits) |
| `sa_knn_n(h)`, `sa_knn_k(h)` | Nodes and neighbours per node (0 for an unknown handle) |
| `sa_knn_ids(h)`, `sa_knn_sims(h)` | Pointers to the `n * k` neighbour indices (`u32`) and similarities (`f32`), row by row, most similar first, ties by lower index |
| `sa_knn_directed(h) -> csr` | Directed kNN graph, weights = similarities |
| `sa_knn_symmetric(h, mode) -> csr` | Symmetric kNN graph: `mode` 0 union (`max`), 1 mutual (`min`) |
| `sa_knn_drop(h)` | Releases kNN lists |
| `sa_similarity_sample(vectors, n, dims, pairs, seed, out_sample, out_centiles) -> count` | Sorted similarities of `pairs` random pairs (all pairs when there are at most `pairs`) into `out_sample` (room for `pairs` `f32`), centiles 0 to 100 into `out_centiles` (101 `f64`); returns the sample size |
| `sa_similarity_centile_of(sample, len, sims, m, out) -> 1/0` | Centiles (mid-rank, `f64` in `[0, 100]`) of `m` similarities against a sorted sample |
| `sa_near_duplicates(knn, sample, len, centile, floor, out_threshold) -> csr` | Pairs of the directed kNN graph `knn` with similarity at least `max(floor, quantile(centile / 100))`: one entry `a -> b`, `a < b`, per pair, weight = similarity; writes the threshold (`f32`) |
| `sa_isolation(knn, out) -> 1/0` | `1 - nearest similarity` of each row (`n` `f32`) |
| `sa_hubness(csr, k, out_counts, out_stats) -> 1/0` | k-occurrence of the best `k` entries of each row (`k = 0`: whole rows) (`n` `u32`), and `skewness, mean, std, max, antihubs` (5 `f64`) |
| `sa_correct_hubs(csr, k, method, symmetric) -> csr` | Hubness correction of a candidate kNN graph, `k` kept per node: `method` 0 mutual, 1 shared neighbours, 2 local scaling; the symmetric graph if `symmetric` is 1, the corrected directed lists if 0 |
| `sa_degrees(csr, in_degree, out_degree, in_strength, out_strength) -> 1/0` | `n` `u32`, `n` `u32`, `n` `f64`, `n` `f64` |
| `sa_pagerank(csr, damping, tolerance, max_iterations, weighted, personalization, out) -> iterations` | Scores (`n` `f64`); `personalization` points to `n` `f64` or is 0 (uniform); returns the iterations, `-1` on failure or no convergence |
| `sa_betweenness(csr, flags, sources, seed, out) -> 1/0` | `n` `f64`. `flags`: 1 weighted (weights are lengths, > 0), 2 normalised, 4 directed (otherwise the matrix must be symmetric). `sources` 0: exact, otherwise that many sampled sources (scaled by `n / sources`) |
| `sa_core_numbers(csr, out) -> 1/0` | Core numbers of the undirected pattern (`n` `u32`) |
| `sa_articulation_points(csr, out) -> count` | Sorted articulation points into `out` (room for `n` `u32`) |
| `sa_bridges(csr, out) -> count` | Bridges as `(a, b)` pairs, `a < b`, sorted, into `out` (room for `2 (n - 1)` `u32`) |
| `sa_metrics_components(csr, out) -> count` | Connected components of the undirected pattern: labels (`n` `u32`), numbered by smallest node; returns their number |
| `sa_roles(csr, labels, weighted, out_p, out_z, out_roles, out_simple) -> 1/0` | Participation and within-module z-score (`n` `f64` each), role 1 to 7 (R1 to R7) and simplified role (0 core, 1 connector, 2 peripheral) (`n` `u8` each) for `labels` (`n` `u32`) |
| `sa_silhouette(vectors, n, dims, labels, sample, seed, out_nodes, out_values, out_clusters, out_sizes, out_mean) -> count` | Cosine silhouette for `labels` (`n` `u32`, `c = max + 1` cluster ids). `sample` 0: every node, otherwise that many seeded nodes. Writes the evaluated nodes (`u32`) and values (`f64`) (room for `n`), per-cluster means (`f64`) and evaluated sizes (`u32`) (`c` each) and the overall mean (`f64`); returns the number of evaluated nodes |

The TypeScript loader wraps them in the `Engine` object (`npm/src/metrics.ts`): `defaultK`, `knnGraph(vectors, n, dims, k?, { symmetrize, portable })`, `similarityCentiles(vectors, n, dims, { pairs, seed })` (with `centileOf` and `centilesOf`), `nearDuplicates(knn, distribution, { centile, floor })`, `hubness(graph, k?)`, `correctHubs(candidates, k, 'mutual' | 'snn' | 'localScaling')`, `degrees`, `pagerank(graph, { damping, tolerance, maxIterations, weighted, personalization })`, `betweenness(graph, { weighted, normalized, directed, sources, seed })`, `coreNumbers`, `articulationPoints`, `bridges`, `roles(graph, labels, { weighted })`, `silhouette(vectors, n, dims, labels, { sample, seed })`, `isolation(knn)`. Functions taking a kNN graph accept the `KnnGraph` returned by `knnGraph` (its directed matrix is used) or a `CsrMatrix`.
### Community detection

Added in version 1 without breaking anything (the ABI version stays 1). The graph is always a matrix handle, which must be symmetric, without self-loops and with non-negative weights (as made by `sa_csr_symmetrize`); otherwise the call fails with a message. Membership vectors are `u32` labels, one per node.

A **parameter block** is 7 `f64`: `objective` (0 modularity, 1 CPM), `resolution`, `theta`, `max_iterations` (0: until stable), `seed` (integer below 2^32), `min_size` (0 or 1: off), `runs` (consensus and hierarchy only). A null pointer gives the defaults `0, 1, 0.01, 0, 0, 0, 10`.

Leiden, consensus and hierarchy return a **partition handle** holding one level (Leiden, consensus) or one level per resolution (hierarchy). Its accessors take the handle and a level index; pointers stay valid until `sa_parts_drop`.

| Function | Role |
|---|---|
| `sa_leiden_default_params(out)` | Writes the 7 default parameters (`f64`) |
| `sa_leiden(csr, params, initial, initial_len, fixed, fixed_len) -> handle` | Leiden; `initial` (warm start, `u32::MAX` or missing entries start alone) and `fixed` (`n` bytes, nonzero = fixed) may be null |
| `sa_consensus(csr, params) -> handle` | Consensus of `runs` Leiden runs, with stability scores |
| `sa_hierarchy(csr, params, resolutions, levels) -> handle` | One consensus per resolution (`levels` strictly increasing `f64`, coarse to fine); the `resolution` parameter is ignored |
| `sa_parts_levels(h)` | Number of levels (0 for an unknown handle) |
| `sa_parts_n(h, l)`, `sa_parts_clusters(h, l)` | Number of nodes and of clusters of level `l` |
| `sa_parts_membership(h, l)` | Pointer to the `n` canonical labels (`u32`) |
| `sa_parts_quality(h, l)`, `sa_parts_resolution(h, l)` | Quality on the input graph (modularity or CPM, `f64`), resolution |
| `sa_parts_iterations(h, l)` | Iterations run, plus 2^31 if the last one changed nothing |
| `sa_parts_cluster_stability(h, l)`, `sa_parts_node_stability(h, l)` | Pointers to the `clusters` and `n` stability scores (`f64`); null for a plain Leiden result |
| `sa_parts_parent(h, l)`, `sa_parts_parent_overlap(h, l)` | Pointers to the `clusters` parents in level `l − 1` (`u32`) and overlaps (`f64`); null for level 0 |
| `sa_parts_drop(h)` | Releases a partition handle |
| `sa_modularity(csr, membership, n, resolution) -> f64`, `sa_cpm_quality(...)` | Quality of a partition; NaN on failure |
| `sa_conductance(csr, membership, n, out) -> i32` | Conductance of each label (labels below `n`) into `out` (room for `n` `f64`); returns max label + 1, or −1 |
| `sa_ari(a, b, n) -> f64`, `sa_ami(a, b, n, normalization) -> f64` | Agreement of two partitions; `normalization` 0 arithmetic, 1 max; NaN on failure |
| `sa_connected_components(csr, out) -> i32` | Component labels into `out` (`n` `u32`); returns their number, or −1 |
| `sa_merge_small_clusters(csr, membership, n, min_size, out) -> i32` | Merged canonical labels into `out` (`n` `u32`); returns the number of clusters, or −1 |

The TypeScript loader exposes them on the engine object (`npm/src/communities.ts`):

```ts
const g = engine.symmetrize(engine.csrFromTriplets(n, rows, cols, weights));
const p = engine.leiden(g, { resolution: 1, seed: 7 });           // { membership, clusterCount, quality, resolution, iterations, stable }
const warm = engine.leiden(g2, { initialMembership: p.membership }); // nodes beyond p.membership.length start alone
const c = engine.consensus(g, { runs: 10, minSize: 5 });          // + clusterStability, nodeStability
const levels = engine.hierarchy(g, [0.25, 1, 4]);                 // + parent, parentOverlap per level
engine.modularity(g, p.membership, 1); engine.cpmQuality(g, p.membership, 0.1);
engine.conductance(g, p.membership); engine.ari(a, b); engine.ami(a, b, 'max');
engine.connectedComponents(g); engine.mergeSmallClusters(g, p.membership, 5);
```

## Projections (`engine.wasm`, ABI version 1)

Added in 0.4.0 (functions only, the ABI version is unchanged). Algorithms and defaults: [PROJECTIONS.md](PROJECTIONS.md). Outputs (`n * out_dims` `f32`) are allocated by the host. Options are arrays of 10 `f64` where NaN means the default. Optional pointers (`init`, `weights`) may be 0. Functions return 1, or 0 with the message at `sa_last_error_ptr()`.

| Function | Role |
|---|---|
| `sa_pca(vectors, n, dims, out_dims, seed, out) -> 1/0` | Scores on the first `out_dims` principal components |
| `sa_tsne(knn, params, init, out) -> 1/0` | t-SNE of the kNN matrix `knn`; `params`: `out_dims, perplexity, iterations, early_exaggeration, exaggeration_iterations, learning_rate, theta, seed, warm_start, -` |
| `sa_umap(knn, params, init, out) -> 1/0` | UMAP; `params`: `out_dims, min_dist, spread, epochs, negative_sample_rate, learning_rate, repulsion, seed, warm_start, -` |
| `sa_pacmap(vectors, n, dims, params, init, out) -> 1/0` | PaCMAP; `params`: `out_dims, n_neighbors, mn_ratio, fp_ratio, iterations, learning_rate, seed, warm_start, -, -` |
| `sa_procrustes(reference, moving, n, out_dims, weights, out) -> 1/0` | `moving` aligned on `reference` |
| `sa_projection_quality(vectors, n, dims, embedding, out_dims, k, sample, seed, out) -> 1/0` | Writes 4 `f64`: trustworthiness, continuity, kNN preservation, points evaluated (`sample` 0: all) |
| `sa_place_among(knn, out_dims, positions, placed, seed, out) -> 1/0` | Places the nodes with `placed[i] == 0` (`u8`) among their placed neighbours |

## Embedding module (`embed.wasm`, ABI version 1)

A separate module, loaded only by an embedding worker (`loadEmbedder` in `@semanticatlas/engine/embed`). Same conventions as above: plain C functions, its `memory`, no imports, single-threaded, `sa_alloc` / `sa_free` for inputs, handles with `0` for failure and the message at `sa_last_error_ptr()` / `sa_last_error_len()`. `sa_embed_abi_version()` returns `1`; the loader refuses any other version, and a module without this export (such as `engine.wasm`).

| Function | Role |
|---|---|
| `sa_embed_abi_version() -> u32` | ABI version of the embedding module |
| `sa_alloc(bytes) -> ptr`, `sa_free(ptr, bytes)` | Memory for inputs and outputs (8-byte aligned) |
| `sa_heap_bytes() -> usize` | Bytes currently allocated on the heap (the linear memory itself never shrinks) |
| `sa_last_error_ptr() -> ptr`, `sa_last_error_len() -> usize` | Message of the last failure |
| `sa_text_ptr() -> ptr` | UTF-8 text written by the last call returning a text length |
| `sa_embed_load(w, w_len, config, config_len, options, options_len) -> handle` | Loads a model from GGUF or safetensors bytes (detected from the content). The weights buffer (`sa_alloc(w_len)`) **belongs to the module from this call on**, even on failure. `config` is the model's `config.json` (may be empty for a GGUF file that stores it); `options` is a JSON object, empty for the defaults: `pooling` (`"cls"` / `"mean"`), `linear` (`"q8"` / `"f32"`), `q8Attention` (bool), `quantize` (bool, safetensors only), `maxTokens` |
| `sa_embed_dims(h)`, `sa_embed_max_tokens(h)` | Size of the vectors, longest accepted sequence (0 for an unknown handle) |
| `sa_embed_model_bytes(h) -> usize` | Bytes held by the weights and work buffers of a model |
| `sa_embed_info(h) -> len` | JSON description at `sa_text_ptr()`: `modelType`, `dims`, `maxTokens`, `layers`, `vocabSize`, `pooling`, `linear`, `q8Attention`, `format`, `weightBytes`, `sourceRepo`, `sourceRevision`, `sourceSha256` |
| `sa_embed_run(h, ids, n, out, truncate) -> used` | Embeds `n` token ids (`u32`, special tokens included) into `out` (`dims` floats, pooled and L2-normalised). Without `truncate`, more than `max_tokens` ids is an error; with it, the first `max_tokens - 1` ids and the last one are used. Returns the number of ids used (the host compares it with `n` to report truncation), 0 on failure |
| `sa_embed_drop(h)` | Releases a model and its weights |
| `sa_q8_quantize(x, rows, cols, out) -> bytes` | Q8_0 bytes of a `rows x cols` `f32` matrix (`cols` a multiple of 32), for tests and tools |
| `sa_threads_start(n) -> count` | Starts kernel threads until `n` helpers run beside the caller; returns how many there are (always 0 in `embed.wasm`). In `embed-mt.wasm` each one is spawned through the `wasi.thread-spawn` import |
| `sa_threads() -> count` | Kernel threads started |
| `sa_q8_matmul(x, m, w, n, k, out, path) -> 1/0` | `out (m x n) = x (m x k) * w^T`, `w` in Q8_0: `path` 0 the fastest compiled kernel, 1 the portable one, 2 the naive reference. For tests and benchmarks |

A trap (out of memory, or a bug) leaves the instance unusable: the worker should be restarted.

**`embed-mt.wasm`** has the same functions and results, built for `wasm32-wasip1-threads`. Unlike `embed.wasm` it imports `env.memory` (shared, its limits in the import section), `wasi.thread-spawn` and seven WASI functions (`random_get`, `environ_get`, `environ_sizes_get`, `clock_time_get`, `fd_write`, `proc_exit`, `sched_yield`), and exports `wasi_thread_start(tid, arg)`, which a new instance on the same memory calls to run a thread. `loadEmbedder` and `runEmbedThread` in `@semanticatlas/engine/embed` provide all of these.
