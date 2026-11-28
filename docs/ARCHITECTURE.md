# Architecture

| Crate or folder | Role |
|---|---|
| `crates/engine` | Pure Rust library, with no platform code: `graph` (CSR), `rng`, `physics` (2D force simulation), and the measures ([METRICS.md](METRICS.md)): `knn`, `similarity`, `hubness`, `centrality`, `structure`, `connected`, `roles`, `silhouette` |
| `crates/engine-wasm` | WebAssembly bindings with a plain C ABI ([ABI.md](ABI.md)) |
| `crates/embed` | Embedding inference: BERT and ModernBERT encoders, GGUF and safetensors loading, the Q8_0 x Q8 kernel ([EMBEDDINGS.md](EMBEDDINGS.md)) |
| `crates/embed-wasm` | `embed.wasm`, a separate module with its own C ABI, loaded only by an embedding worker |
| `crates/convert` | `semantic-atlas-convert`: deterministic safetensors to GGUF Q8_0 conversion |
| `npm/` | Package `@semanticatlas/engine`: TypeScript loaders (`.` and `./embed`) and the built `engine.wasm` and `embed.wasm` |

## Force simulation (`physics`)

The model follows d3-force, so layouts behave like the graph views users know:

- links pull towards `link_distance`, with a strength of `1 / min(degree)` times `link_strength`; the correction is shared according to the degrees;
- nodes repel with a force proportional to `charge / distance`. A Barnes-Hut quadtree approximates a cell of width `w` at distance `d` when `w / d < theta`, and `theta = 0` is exact;
- a centre force pulls towards the origin, and velocity decays at each tick;
- the temperature `alpha` falls from 1 to `alpha_min` in `cooling_ticks` ticks. Once stable, the simulation no longer moves until it is reheated, so it costs nothing at rest.

Nodes start on a phyllotaxis spiral, which is deterministic. The seed only drives the tiny moves that separate coincident nodes. Everything is computed in `f32` in a fixed order, so the same input gives the same positions bit for bit. Measured in WebAssembly (Node 24, one core): 2.7 ms per tick for 2,000 nodes.

Tests cover: determinism, cooling within `cooling_ticks`, kinetic energy decreasing on at least 95 % of the ticks once `alpha < 0.3`, link distance, repulsion, Barnes-Hut against exact forces, pinning and reheating, the centre force, empty and single-node graphs, and no NaN on random graphs with coincident nodes.

## Measures (`knn`, `similarity`, `hubness`, `centrality`, `structure`, `connected`, `roles`, `silhouette`)

Definitions, complexity, limits and references are in [METRICS.md](METRICS.md). Design points:

- **Exact kNN** visits every pair once by blocks (32 query rows x 128 candidate rows, 2 x 4 tiles of dot products) and offers each similarity to both rows' bounded sorted lists. The dot product has one fixed order, computed with `simd128` in WebAssembly, SSE2 natively, or a portable path, all bit-identical, so `s_ij == s_ji` and the lists are the same on every platform. Measured: 5,000 x 384 vectors in 0.96 s in WebAssembly (one thread), 20,000 in 15 s. The `NeighbourSearch` trait is where an approximate index (HNSW) will plug in; every downstream measure takes the lists or a CSR.
- **Hubness corrections** re-rank a candidate kNN graph (about `3k` candidates per node) by the corrected weight and keep `k`: with only `k` candidates a correction could merely reorder the lists.
- **Centralities** follow networkx 2.8.8 (PageRank stopping rule, betweenness rescaling, sampled sources scaled by `n / k`) and are checked against its values; the depth-first searches (articulation points, bridges) use an explicit stack.
- **Silhouette** uses the identity `mean over C of (1 - u_i . u_j) = 1 - u_i . (sum over C of u_j) / |C|`, exact in O(n K d).
- Connected components live in their own module (`connected`) so that they can be merged with another components routine.
- The C ABI of the measures is in `crates/engine-wasm/src/metrics.rs` and the TypeScript wrappers in `npm/src/metrics.ts`.

Planned modules: HNSW nearest neighbours, Leiden with consensus, t-SNE, UMAP and PaCMAP, and 3D physics. Embedding inference is in `crates/embed` (see [EMBEDDINGS.md](EMBEDDINGS.md)). See [the specification](https://github.com/SemanticAtlas/semantic-atlas/blob/main/docs/SPEC.md).

## Build settings

- `opt-level = "s"`, `lto`, `codegen-units = 1`, `panic = "abort"`, `strip`: a small, deterministic module. `embed.wasm` uses the `release-embed` profile (`opt-level = 3`), then binaryen `wasm-metadce` and `wasm-opt -O3` (pinned version_133).
- `+simd128` on the WebAssembly target (Chromium, Firefox, Safari and iOS 16.4 or later).
- The toolchain is pinned (`rust-toolchain.toml`), and `Cargo.lock` is committed.
