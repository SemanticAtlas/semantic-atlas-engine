# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Weekly Dependabot updates for Cargo, npm tooling and GitHub Actions.

## [0.2.0] - 2026-11-28

### Added

- `crates/embed`: local sentence embeddings for multilingual-e5-small (BERT, mean pooling) and granite-embedding-97m-multilingual-r2 (ModernBERT, CLS pooling, `hidden_activation` honoured, global and sliding-window attention, rotary positions), pooled and L2-normalised; truncation to `max_tokens` is refused or reported, never silent.
- A Q8_0 x Q8 matrix kernel for WebAssembly `simd128` (`i32x4.dot_i16x8_s`, 2 x 4 tiles), with an SSE2 path and a portable path, all bit-identical to a naive reference (property tests, natively and inside `embed.wasm`); 8-bit attention products for sequences of 64 tokens or more.
- Weights from our GGUF files (Q8_0 read in place) or from safetensors (F32, F16, BF16), quantized at load or kept in `f32`.
- `semantic-atlas-convert`: deterministic safetensors to GGUF Q8_0 conversion recording the configuration, the pooling and the source repository, revision, size and SHA-256.
- `embed.wasm`: a separate WebAssembly module with its own plain C ABI (version 1, no imports, reproducible), 270 KB gzipped; `engine.wasm` is unchanged.
- `@semanticatlas/engine/embed`: `loadEmbedder`, `createModel`, `embed`, `embedTruncating`, memory reporting, `dispose`.
- Tiny random BERT and ModernBERT test models with a float64 NumPy reference (`scripts/make-tiny-models.py`), real-model parity tests that skip when the files are absent, `scripts/prepare-models.mjs` and the benchmark `scripts/bench-embed.mjs`.
- Measured in Node 24 on one P-core: 708 tok/s for e5-small and 640 tok/s for granite-r2 (cosine to fp32 at least 0.99982 and 0.99958), 135 and 120 MiB of WebAssembly memory ([docs/EMBEDDINGS.md](docs/EMBEDDINGS.md)).
- `upstream-bugs.md`.

### Changed

- `scripts/build-wasm.sh` also builds `embed.wasm` (fetching the pinned binaryen once), and `scripts/check-reproducible.sh` checks both modules.

## [0.1.0] - 2026-11-28

### Added

- `graph::Csr`: weighted sparse matrices in CSR form, built from triplets (duplicates summed in a fixed order, inputs validated), `transpose`, `symmetrize` (self-loops removed), `total_weight`.
- `rng::Rng`: xoshiro128** seeded with splitmix32, giving the same sequence as the TypeScript generator of `@semanticatlas/core`; unbiased bounded integers, floats, shuffle, saved state.
- `physics::Simulation`: 2D force simulation modelled on d3-force (link springs, Barnes-Hut many-body repulsion, centre force, alpha cooling, pinning, reheating, live parameters), deterministic bit for bit; 2.7 ms per tick for 2,000 nodes in WebAssembly.
- WebAssembly module with a plain C ABI (version 1), with no imports, SIMD enabled, reproducible build, about 75 KB (29 KB gzipped).
- npm package `@semanticatlas/engine`: TypeScript loader taking the module bytes (`csrFromTriplets`, `transpose`, `symmetrize`, `rngSequence`, `createSimulation`), with cross-language tests.

[Unreleased]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/releases/tag/v0.1.0
