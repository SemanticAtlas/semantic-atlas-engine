# Architecture

| Crate or folder | Role |
|---|---|
| `crates/engine` | Pure Rust library, with no platform code: `graph` (CSR), `rng`, `physics` (2D force simulation) |
| `crates/engine-wasm` | WebAssembly bindings with a plain C ABI ([ABI.md](ABI.md)) |
| `npm/` | Package `@semanticatlas/engine`: TypeScript loader and the built `engine.wasm` |

## Force simulation (`physics`)

The model follows d3-force, so layouts behave like the graph views users know:

- links pull towards `link_distance`, with a strength of `1 / min(degree)` times `link_strength`; the correction is shared according to the degrees;
- nodes repel with a force proportional to `charge / distance`. A Barnes-Hut quadtree approximates a cell of width `w` at distance `d` when `w / d < theta`, and `theta = 0` is exact;
- a centre force pulls towards the origin, and velocity decays at each tick;
- the temperature `alpha` falls from 1 to `alpha_min` in `cooling_ticks` ticks. Once stable, the simulation no longer moves until it is reheated, so it costs nothing at rest.

Nodes start on a phyllotaxis spiral, which is deterministic. The seed only drives the tiny moves that separate coincident nodes. Everything is computed in `f32` in a fixed order, so the same input gives the same positions bit for bit. Measured in WebAssembly (Node 24, one core): 2.7 ms per tick for 2,000 nodes.

Tests cover: determinism, cooling within `cooling_ticks`, kinetic energy decreasing on at least 95 % of the ticks once `alpha < 0.3`, link distance, repulsion, Barnes-Hut against exact forces, pinning and reheating, the centre force, empty and single-node graphs, and no NaN on random graphs with coincident nodes.

Planned modules: nearest neighbours (exact and HNSW), Leiden with consensus, centralities, t-SNE, UMAP and PaCMAP, 3D physics, and embedding inference (Candle, see spike S1 in semantic-atlas-core). See [the specification](https://github.com/SemanticAtlas/semantic-atlas/blob/main/docs/SPEC.md).

## Build settings

- `opt-level = "s"`, `lto`, `codegen-units = 1`, `panic = "abort"`, `strip`: a small, deterministic module.
- `+simd128` on the WebAssembly target (Chromium, Firefox, Safari and iOS 16.4 or later).
- The toolchain is pinned (`rust-toolchain.toml`), and `Cargo.lock` is committed.
