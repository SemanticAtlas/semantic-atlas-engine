# Architecture

| Crate or folder | Role |
|---|---|
| `crates/engine` | Pure Rust library, with no platform code: `graph` (CSR), `rng` |
| `crates/engine-wasm` | WebAssembly bindings with a plain C ABI ([ABI.md](ABI.md)) |
| `npm/` | Package `@semanticatlas/engine`: TypeScript loader and the built `engine.wasm` |

Planned modules: nearest neighbours (exact and HNSW), Leiden with consensus, centralities, t-SNE, UMAP and PaCMAP, Barnes-Hut force physics, and embedding inference. See [the specification](https://github.com/SemanticAtlas/semantic-atlas/blob/main/docs/SPEC.md).

## Build settings

- `opt-level = "s"`, `lto`, `codegen-units = 1`, `panic = "abort"`, `strip`: a small, deterministic module.
- `+simd128` on the WebAssembly target (Chromium, Firefox, Safari and iOS 16.4 or later).
- The toolchain is pinned (`rust-toolchain.toml`), and `Cargo.lock` is committed.
