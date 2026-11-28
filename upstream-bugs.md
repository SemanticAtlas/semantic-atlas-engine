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
