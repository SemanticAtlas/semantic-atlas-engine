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
