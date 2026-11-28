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
| `sa_q8_matmul(x, m, w, n, k, out, path) -> 1/0` | `out (m x n) = x (m x k) * w^T`, `w` in Q8_0: `path` 0 the fastest compiled kernel, 1 the portable one, 2 the naive reference. For tests and benchmarks |

A trap (out of memory, or a bug) leaves the instance unusable: the worker should be restarted.
