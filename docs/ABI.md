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
