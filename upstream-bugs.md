# Upstream bugs

Problems found in dependencies, with the workaround used here.

## getrandom 0.4.3: the `unsupported` and `custom` backends do not compile when the `wasm_js` feature is enabled

- **Where**: `getrandom` 0.4.3, `src/error.rs` (`Error::internal_desc`).
- **What**: on `wasm32-unknown-unknown`, `error.rs` refers to `Error::WEB_CRYPTO` whenever the `wasm_js` feature is enabled, but the constant is defined in `backends/wasm_js.rs`, which is only compiled when no `getrandom_backend` cfg is set. With `--cfg getrandom_backend="unsupported"` (or `"custom"`) and the feature enabled by any crate in the graph, compilation fails with `E0599: no associated function or constant named WEB_CRYPTO found for struct Error`.
- **Why it matters here**: `zip` 9.8.2 (a dependency of `candle-core` 0.11.1) enables `getrandom/wasm_js` on this target, so no other backend can be chosen, and `wasm_js` links `wasm-bindgen`, whose exports import JavaScript glue.
- **Workaround**: use the `wasm_js` backend for both getrandom 0.3 and 0.4 (`crates/embed/Cargo.toml`), and remove the `wasm-bindgen` exports and the resulting imports with binaryen `wasm-metadce` (`scripts/build-wasm.sh`). Inference never asks for random numbers.
- **Fix to propose upstream**: guard the `WEB_CRYPTO` arm with the same condition as the `wasm_js` backend module (no `getrandom_backend` cfg).

## candle-core 0.11.1: `zip` and `rand` are unconditional dependencies

- **What**: `candle-core` with `default-features = false` still depends on `zip` (for `.npz` files) and `rand` (random tensors), which pull `getrandom` and, on `wasm32-unknown-unknown`, `wasm-bindgen`. A module that only runs inference cannot avoid linking them.
- **Workaround**: as above (dead-code elimination of the exports after the build).
- **Fix to propose upstream**: optional features for `npy`/`npz` support and random initialisation.

## npm 11.5.1: `npm install <package>` drops the optional platform bindings of other platforms from the lockfile

- **What**: adding `@huggingface/tokenizers` with `npm install --save-dev` (also with `--package-lock-only`) removed the optional `@rolldown/binding-*` entries of other platforms (565 lines) from `package-lock.json`; `npm ci` then installed no native binding and Vitest failed to start (`Cannot find native binding`). Known as npm/cli#4828.
- **Workaround**: the entry was added to `package-lock.json` by hand (version, resolved URL and integrity from the registry), then `npm ci` checked it.

## networkx 2.8.8: `LFR_benchmark_graph` overshoots the mixing parameter and the average degree, and adds self-loops

- **Where**: `networkx/generators/community.py`, `LFR_benchmark_graph`, the final loop that adds the edges of each community.
- **What**: each node `u` adds internal edges `while G.degree(u) < round(deg_seq[u] * (1 - mu))`, then external edges `while G.degree(u) < deg_seq[u]`. `G.degree(u)` already counts the edges added earlier by other nodes (internal and external), so nodes processed late add fewer internal edges than intended while their external edges keep arriving from others; `v = seed.choice(list(c))` can also pick `u` itself, a self-loop that counts twice in the degree. With n = 1000, τ1 = 2.5, τ2 = 1.5, average degree 20, maximal degree 50, communities of 20 to 100 nodes and seed 1, asking for μ = 0.3 gives a measured mixing (mean share of external edges per node) of 0.47, μ = 0.5 gives 0.73, the average degree is 28 instead of 20, and there are 104 to 223 self-loops.
- **Why it matters here**: the LFR thresholds of the community tests are stated for μ; the graphs networkx labels μ = 0.5 are much harder than LFR graphs with μ = 0.5.
- **Workaround**: `scripts/make-community-fixtures.py` removes self-loops, measures the mixing, and keeps both the nominal graphs and calibrated ones (requested μ = 0.19 and 0.33 with average degree 15, measured 0.299 and 0.498, degree 19); the thresholds apply to the measured mixing, and the results on the nominal graphs are reported too ([docs/METRICS.md](docs/METRICS.md#measured-results)).
- **Fix to propose upstream**: count only the edges added by `u` itself for each phase (or follow the configuration-model construction of Lancichinetti, Fortunato and Radicchi, 2008), and draw `v` from `c - {u}`.

