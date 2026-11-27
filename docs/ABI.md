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
