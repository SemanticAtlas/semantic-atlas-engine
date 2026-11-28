# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `knn`: exact k nearest neighbours of L2-normalised vectors (cosine = dot product), ties broken by index, as lists, a directed CSR weighted by similarity, and its union or mutual symmetrisation; `default_k(n) = clamp(round(sqrt(n)), 5, 15)`; a blocked 2 x 4 dot-product kernel with WebAssembly `simd128`, SSE2 and portable paths, bit-identical; the `NeighbourSearch` trait for a later approximate index.
- `similarity`: distribution of the similarities of seeded random pairs (exact when there are few pairs), centiles, centile of a similarity, near duplicates (above a high centile and an absolute floor, from the kNN lists), isolation (`1 -` nearest similarity).
- `hubness`: k-occurrence, its skewness, and three corrections that re-rank candidate kNN lists (mutual kNN, shared nearest neighbours, local scaling), returning the corrected lists and a weighted symmetric CSR.
- `centrality`: in and out degrees and strengths, PageRank (damping, uniform dangling mass, optional personalisation, networkx stopping rule), betweenness (Brandes; unweighted and weighted; networkx rescaling) and its estimate from seeded sampled sources.
- `structure`: k-core numbers, articulation points and bridges (iterative depth-first search); `connected`: connected components.
- `roles`: participation coefficient, within-module degree z-score and the roles R1 to R7 of Guimera and Amaral (2005), with a core / connector / peripheral simplification.
- `silhouette`: cosine silhouette per node, per cluster and overall, exact in O(n K d) through cluster sums, or for a seeded sample of nodes.
- C ABI of these measures in `engine.wasm` (still ABI version 1) and their TypeScript wrappers (`knnGraph`, `similarityCentiles`, `nearDuplicates`, `hubness`, `correctHubs`, `degrees`, `pagerank`, `betweenness`, `coreNumbers`, `articulationPoints`, `bridges`, `roles`, `silhouette`, `isolation`, `defaultK`), with loader tests against the networkx references and the native results (bit for bit).
- Benchmarks of the measures, native and WebAssembly (`just bench-metrics`): exact kNN of 5,000 x 384 vectors in 0.96 s in `engine.wasm`, 20,000 in 15 s; on 20,000 nodes and 442,580 links, PageRank in 10 ms, betweenness from 512 sampled sources in 3.0 s, k-core in 0.14 s, exact silhouette (50 clusters) in 0.27 s.
- `docs/METRICS.md`: definition, input, complexity, validity and reference of every measure.
- networkx 2.8.8 reference values (`scripts/make-graph-references.py`, committed JSON fixture) and a native fixture of every measure on one small case.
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
