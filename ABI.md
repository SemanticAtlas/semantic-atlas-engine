# WebAssembly ABI (version 1)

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
