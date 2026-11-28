# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-11-28

### Added

- `embed-mt.wasm`: the embedding module with kernel threads on a shared memory (target `wasm32-wasip1-threads`, stable toolchain). Matrix products are split by groups of output columns and Qwen3's causal attention by head; results are the bits of `embed.wasm`. Qwen3-Embedding-0.6B, 256 tokens, in Node: ×1.88 with 2 threads, ×3.32 with 4.
- Thread pool `semantic_atlas_embed::par` (`start`, `for_each`, `sequential`, `threads`): one job at a time, the caller works too, panics raised in the caller; tested natively with real threads.
- C ABI (version unchanged): `sa_threads_start`, `sa_threads`. TypeScript: `loadEmbedder(bytes, { threads: { helpers, spawn } })`, `Embedder.threads`, `runEmbedThread`, `isThreadedEmbedModule`, type `EmbedThreadStart`; package export `./embed-mt.wasm`.

## [0.7.0] - 2026-11-28

### Added

- Qwen3 embedding models (Qwen3-Embedding-0.6B), read from Qwen's official llama.cpp GGUF as it is (configuration from the `qwen3.*` metadata): causal grouped-query attention (`ops::causal_attention`), RMS normalisation (`ops::rms_norm`), last-token pooling (`Pooling::Last`, `"last"`). Parity with transformers float32: cosine ≥ 0.9989 on 12 French and English inputs, native and wasm (spike S5, decision D14). The release-only Qwen3 tests need the model files and skip without them.

## [0.6.0] - 2026-11-28

### Added

- 3D force simulation (`physics3d::Simulation3`): links, repulsion by Barnes-Hut on an octree, centre, velocity decay, temperature, weighted links, cohesion, anchoring and position-based collision, starting on a spiral of a ball. `ForceParams::default_3d()` uses `theta = 0.6`, with which the kinetic energy decreases steadily once cool (at 0.9, 94 % of the ticks with cohesion and anchoring).
- C ABI (version unchanged): `sa_sim_default_params3`, `sa_sim_new3`, `sa_sim_new3_weighted`, `sa_sim_dims`, `sa_sim_z`, `sa_sim_pin3`, `sa_sim_set_positions3`, `sa_sim_set_anchors3`. TypeScript: `createSimulation(m, params, seed, { dims: 3 })`, `Simulation.dims`, `positions()` with `z`, `positionsInto(x, y, z)`, `pin(i, x, y, z)`, `setPositions(x, y, z)`, `setAnchors(x, y, z)`, `defaultForceParams(3)`.
- `tests/fixtures/physics-native.json`: 2D and 3D runs with every force, compared bit for bit with `engine.wasm`; the 2D results are those of 0.5.0.
- `just bench-physics` (`scripts/bench-physics.mjs`): milliseconds per tick for 2,000 and 5,000 nodes, 2D and 3D.

## [0.5.0] - 2026-11-28

### Added

- Forces for the free physics view: weighted links (`Simulation::with_weights`, `createSimulation(..., { weighted: true })`), cluster cohesion (`set_groups`, `set_cohesion`), anchoring to target positions with the other forces fading (`set_anchors`, `set_anchor`), position-based collision (`set_collide`) and starting positions (`set_positions`). C ABI: `sa_sim_new_weighted`, `sa_sim_set_positions`, `sa_sim_set_groups`, `sa_sim_set_anchors`, `sa_sim_set_extra` (ABI version unchanged). TypeScript: `setPositions`, `setGroups`, `setAnchors`, `setForces`, `forces`.
- Tests of the specification's simulation thresholds with every force on (energy, cooling, cohesion, anchoring).

## [0.4.0] - 2026-11-28

### Added

- `projection`: maps of note vectors in 2D or 3D, deterministic for a seed (natively and in WebAssembly, bit for bit; native fixture `tests/fixtures/projections-native.json` checked by the loader tests):
  - principal components by subspace iteration (`pca`);
  - t-SNE with sparse affinities from the kNN graph and Barnes-Hut repulsion (quadtree, octree), early exaggeration, gains and momentum (`tsne`);
  - UMAP: fuzzy simplicial set from the kNN graph, `(a, b)` fitted like `find_ab_params`, the reference stochastic gradient descent with negative sampling (`umap`, `find_ab`);
  - PaCMAP: near, mid-near and further pairs, three-phase weights, Adam (`pacmap`);
  - warm start of all three from a previous map, out-of-sample placement among the kNN neighbours (`place_among`), weighted Procrustes alignment (`procrustes`);
  - quality: trustworthiness, continuity and preservation of the k nearest neighbours, on every point or a seeded sample (`projection_quality`).
- C ABI of the projections in `engine.wasm` (ABI version still 1) and their TypeScript wrappers (`pca`, `tsne`, `umap`, `pacmap`, `procrustes`, `projectionQuality`, `placeAmong`).
- `docs/PROJECTIONS.md` (API, algorithms, defaults, measured results, limits) and the cards of the quality measures in `docs/METRICS.md`.
- `just bench-projections` (native example and Node script) on the spike S3 vectors when present: trustworthiness@10 0.924 (t-SNE), 0.930 (UMAP), 0.915 (PaCMAP), continuity ≥ 0.89, 10-NN kept ≥ 0.44, in 1.2, 0.6 and 0.3 s for 480 notes in `engine.wasm`; after adding 5 % of notes, old points move 1.3 to 4.3 % of the map's diameter.

### Changed

- `engine.wasm` grows from 262 KB (88 KB gzipped) to 343 KB (112 KB gzipped).

## [0.3.0] - 2026-11-28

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
- `leiden`: Leiden community detection (Traag, Waltman and van Eck, 2019) with fast local moving, refinement into well-connected sub-communities (randomness θ, default 0.01) and aggregation, for modularity with resolution γ and the constant Potts model; iterations until stable or `max_iterations`; warm start from a previous membership (new nodes start alone), fixed nodes, merging of clusters smaller than `min_size` (`merge_small_clusters`, whole components stay apart). Deterministic for a seed, bit for bit, natively and in WebAssembly.
- `consensus`: consensus of several Leiden runs (default 10) through the co-assignment restricted to the edges, with a stability score per cluster and per node; `hierarchy`: consensus partitions at increasing resolutions, each cluster linked to its parent by maximal overlap.
- `quality`: modularity (any γ), CPM quality, conductance per cluster, adjusted Rand index and adjusted mutual information (Vinh, Epps and Bailey, 2010; arithmetic or max normalisation), checked against networkx and scikit-learn; `partition`: input validation, canonical labels, cluster sizes, connected components; `detmath`: `exp` and `ln` that give the same bits on every platform.
- `docs/METRICS.md`: definition, input, cost, validity and reference of every measure, and the measured benchmark results (karate club, planted partition, LFR graphs).
- Test fixtures made by `scripts/make-community-fixtures.py` (`just community-fixtures`): LFR graphs from networkx with their ground truth, reference values from networkx and scikit-learn; the native benchmark `examples/bench_communities.rs` (20,000-node kNN-like graph: 1.16 s per Leiden run, 30 s for a 3-level hierarchy of 10-run consensuses).
- `upstream-bugs.md`: networkx 2.8.8 `LFR_benchmark_graph` overshoots the mixing parameter.
- `engine.wasm`: community detection exports (`sa_leiden`, `sa_consensus`, `sa_hierarchy` and the partition handle accessors `sa_parts_*`, `sa_modularity`, `sa_cpm_quality`, `sa_conductance`, `sa_ari`, `sa_ami`, `sa_connected_components`, `sa_merge_small_clusters`), added to ABI version 1 without changing existing functions ([docs/ABI.md](docs/ABI.md#community-detection)).
- `@semanticatlas/engine`: `leiden`, `consensus`, `hierarchy`, `modularity`, `cpmQuality`, `conductance`, `ari`, `ami`, `connectedComponents`, `mergeSmallClusters`, `defaultLeidenOptions` on the engine object; loader tests on the karate club and LFR graphs, compared bit for bit with the native results (`crates/engine/tests/fixtures/native-results.json`); `scripts/bench-communities.mjs` and `just bench-communities` (1.38 s per Leiden run and 37 s for the 3-level hierarchy in Node on the 20,000-node graph).

### Changed

- `engine.wasm` grows from 75 KB (29 KB gzipped) to 146 KB (54 KB gzipped).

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

[Unreleased]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/releases/tag/v0.1.0
