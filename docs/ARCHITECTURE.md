# Architecture

| Crate or folder | Role |
|---|---|
| `crates/engine` | Pure Rust library, with no platform code: `graph` (CSR), `rng`, `physics` (2D force simulation), `physics3d` (3D force simulation), and the measures ([METRICS.md](METRICS.md)): `knn`, `similarity`, `hubness`, `centrality`, `structure`, `connected`, `roles`, `silhouette` |
| `crates/engine` | Pure Rust library, with no platform code: `graph` (CSR), `rng`, `physics` (2D force simulation), `physics3d` (3D force simulation), `leiden`, `consensus`, `quality`, `partition` (community detection and measures, [METRICS.md](METRICS.md)), `detmath` (platform-independent `exp` and `ln`) |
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

Forces for the free physics view (engine 0.5.0), all optional:

- **weighted links** (`Simulation::with_weights`, `createSimulation(m, params, seed, { weighted: true })`): each link's stiffness is multiplied by its weight, for example the similarity of two notes;
- **cohesion**, 0 to 1: each node is pulled towards the current centre of its group (`set_groups`) by `0.1 × cohesion × alpha` of the gap per tick;
- **anchoring**, 0 to 1: each node is pulled towards its target (`set_anchors`, for example a projection) by `anchor × alpha` of the gap, while the other forces fade by `1 − 0.95 × anchor`. At 1 the nodes stay at their targets (mean deviation under 2 % of the map in the tests) and still move a little; at 0 only the physics acts;
- **collision**: nodes are kept `2 × radius` apart, using a grid of cells of that size. The correction moves positions rather than velocities, so it adds no kinetic energy and the energy keeps decreasing with every force on;
- **starting positions** (`set_positions`), for example from a projection.

Nodes start on a phyllotaxis spiral, which is deterministic, unless positions are given. The seed only drives the tiny moves that separate coincident nodes. Everything is computed in `f32` in a fixed order, so the same input gives the same positions bit for bit. Measured in WebAssembly (Node 24, one core): 2.7 ms per tick for 2,000 nodes.

Tests cover: determinism (with every force), the specification's thresholds (section 8.4: energy decreasing on at least 95 % of the ticks once `alpha < 0.3` and stable within 300 ticks with every force on; cohesion 0 to 1 lowering the intra / inter group distance ratio by more than 30 %; anchoring 1 within 2 % of the map's diameter), collision, weighted links, cooling within `cooling_ticks`, kinetic energy decreasing on at least 95 % of the ticks once `alpha < 0.3`, link distance, repulsion, Barnes-Hut against exact forces, pinning and reheating, the centre force, empty and single-node graphs, and no NaN on random graphs with coincident nodes.

### 3D (`physics3d`, engine 0.6.0)

`Simulation3` is the same model in three dimensions, as d3-force-3d: links, repulsion by Barnes-Hut on an **octree**, centre, velocity decay, temperature, and the forces of the free physics view (weighted links, cohesion, anchoring with the other forces fading, position-based collision on a grid of 27 neighbouring cells). Nodes start on a spiral of a ball (radius ∝ cube root of the rank, two golden angles), which is deterministic, unless positions are given. It is a separate type, so that the 2D results stay bit for bit those of 0.5.0 (checked against the published `engine.wasm`).

**Barnes-Hut accuracy in 3D.** An octree cell holds more points than a quadtree cell, so at d3's `theta = 0.9` the approximation jumps as cells open and close: with cohesion and anchoring on, the kinetic energy decreased on only 94 % of the cool ticks (233 of 247), below the specification's 95 %. With the exact forces (`theta = 0`) it decreased on all of them, so the jumps were the cause. `ForceParams::default_3d()` (and `defaultForceParams(3)`, the default of `createSimulation(..., { dims: 3 })`) therefore uses `theta = 0.6`: at least 99 % of the cool ticks, even with anchors scattered against the groups.

**Speed** (`just bench-physics`: random graph of about 10 links per node in 20 groups, WebAssembly in Node 24, pinned to one core; "all" adds weighted links, cohesion, anchoring and collision). Two runs on a **heavily loaded shared machine** (load average 11 to 14), so the range is wide; on a quiet machine the 2D plain case measured 2.7 ms per tick for 2,000 nodes, about half of the figures below.

| Nodes | 2D plain | 2D all | 3D plain | 3D all |
|--:|--:|--:|--:|--:|
| 2,000 | 5.0 to 5.2 ms | 8.0 to 9.2 ms | 16.5 to 25.7 ms | 23.5 to 35.4 ms |
| 5,000 | 21 to 26 ms | 17 to 23 ms | 77 to 92 ms | 79 to 111 ms |

3D costs 3 to 4 times 2D (octree cells of 8 children, finer `theta`). A simulation cools in 300 ticks; a worker can step several ticks per rendered frame in 2D, fewer in 3D.

Tests (`tests/physics3d.rs`): the specification's thresholds in 3D (energy decreasing on at least 95 % of the cool ticks and stable within 300 ticks with every force on, cohesion 0 to 1 lowering the intra / inter group distance ratio by more than 30 %, anchoring 1 within 2 % of the anchors' diameter), determinism, octree with `theta = 0` against the exact forces, Barnes-Hut against the exact layout, link distance, pinning, collision, wrong input lengths, empty and single-node graphs, and no NaN with coincident nodes (property test). `tests/physics_reference.rs` records a 2D and a 3D run with every force in `tests/fixtures/physics-native.json`, which the loader tests compare bit for bit with `engine.wasm`.

## Measures (`knn`, `similarity`, `hubness`, `centrality`, `structure`, `connected`, `roles`, `silhouette`)

Definitions, complexity, limits and references are in [METRICS.md](METRICS.md). Design points:

- **Exact kNN** visits every pair once by blocks (32 query rows x 128 candidate rows, 2 x 4 tiles of dot products) and offers each similarity to both rows' bounded sorted lists. The dot product has one fixed order, computed with `simd128` in WebAssembly, SSE2 natively, or a portable path, all bit-identical, so `s_ij == s_ji` and the lists are the same on every platform. Measured: 5,000 x 384 vectors in 0.96 s in WebAssembly (one thread), 20,000 in 15 s. The `NeighbourSearch` trait is where an approximate index (HNSW) will plug in; every downstream measure takes the lists or a CSR.
- **Hubness corrections** re-rank a candidate kNN graph (about `3k` candidates per node) by the corrected weight and keep `k`: with only `k` candidates a correction could merely reorder the lists.
- **Centralities** follow networkx 2.8.8 (PageRank stopping rule, betweenness rescaling, sampled sources scaled by `n / k`) and are checked against its values; the depth-first searches (articulation points, bridges) use an explicit stack.
- **Silhouette** uses the identity `mean over C of (1 - u_i . u_j) = 1 - u_i . (sum over C of u_j) / |C|`, exact in O(n K d).
- Connected components live in their own module (`connected`) so that they can be merged with another components routine.
- The C ABI of the measures is in `crates/engine-wasm/src/metrics.rs` and the TypeScript wrappers in `npm/src/metrics.ts`.

Planned modules: HNSW nearest neighbours, Leiden with consensus, t-SNE, UMAP and PaCMAP. Embedding inference is in `crates/embed` (see [EMBEDDINGS.md](EMBEDDINGS.md)). See [the specification](https://github.com/SemanticAtlas/semantic-atlas/blob/main/docs/SPEC.md).
Planned modules: nearest neighbours (exact and HNSW), centralities, t-SNE, UMAP and PaCMAP. Embedding inference is in `crates/embed` (see [EMBEDDINGS.md](EMBEDDINGS.md)). See [the specification](https://github.com/SemanticAtlas/semantic-atlas/blob/main/docs/SPEC.md).

## Community detection

`leiden` implements the Leiden algorithm of Traag, Waltman and van Eck (2019) on undirected weighted graphs, for modularity with a resolution γ and for the constant Potts model (definitions in [METRICS.md](METRICS.md)). Both are optimised through the same gain: moving node v into community C gains e(v, C) − ρ a_v A_C, where a_v is the node weight (strength for modularity, number of original nodes for CPM), A_C the total weight of C, and ρ = γ / 2W for modularity, γ for CPM. Each iteration, from the current partition P of the original graph:

1. **Fast local moving**: nodes are taken from a queue, initially a seeded random permutation; each moves to the neighbouring or empty community with the largest gain, if it is positive, and its neighbours outside the new community are queued again.
2. **Refinement**: within each community of P, from singletons, a node still alone and well connected to its community (e(v, S − v) ≥ ρ a_v (A_S − a_v)) joins a well-connected sub-community chosen at random with probability ∝ exp(gain / θ) among the non-negative gains (staying alone has gain 0). The refined communities are γ-connected subsets of the communities of P.
3. **Aggregation** by the refined partition; the aggregate nodes start in the community of P that holds them, and the next level starts again at 1. A level stops when every community is a single node, or when the refinement merged nothing (as `leidenalg` does).

Iterations repeat until one moves no node (at most 1000), or for `max_iterations`. Modularity and CPM never decrease across iterations (checked by property tests).

Choices worth knowing:

- **Determinism.** One seeded xoshiro128** generator drives the permutations and the refinement draws; node orders, candidate orders and floating-point sums are fixed, and the exponential is `detmath::exp`, a port of fdlibm with basic operations only, because the platform `exp` of glibc and of the WebAssembly libm can differ in the last bit. The same seed gives the same partition natively and in `engine.wasm`, bit for bit (`npm/tests/communities.test.ts` compares with `crates/engine/tests/fixtures/native-results.json`).
- **θ** (default 0.01) applies to the unnormalised gains, in units of edge weight, as in the reference Java implementation of the authors (networkanalysis); `θ = 0` merges greedily. The softmax is shifted by the largest gain, so it never overflows (the Java code falls back to the best cluster when it does): same distribution.
- **Rounding guard**: a move must gain more than 10⁻¹⁰ times the magnitude of the terms it compares, so rounding noise cannot make nodes oscillate.
- **Nodes of weight zero** (isolated nodes under modularity) gain 0 everywhere; a node with no edge into its community leaves it for an empty one, which keeps communities connected without changing the quality.
- **Connectivity safeguard**: after the last iteration, any community that is not connected is split into its connected parts (always a strict quality gain). The result reports how many splits happened (`splits`); 20,000 random property cases and every benchmark gave 0, so it is a guard, not part of the method.
- **Warm start**: `initial` gives any labels; nodes beyond its length or labelled `u32::MAX` start alone (nodes added since the previous run). Starting from a local optimum, the first iteration moves nothing and the partition is returned unchanged.
- **Fixed nodes** never move in local moving (at every level, an aggregate holding a fixed node is fixed). Fixed nodes that start together stay together, fixed nodes that start apart stay apart, and other nodes may still join or leave their communities. Communities holding fixed nodes are exempt from the connectivity safeguard, so they may be disconnected when the constraint asks for it.
- **Small clusters** (`min_size`): clusters smaller than `min_size` merge, smallest first, into the neighbouring cluster with the largest total edge weight to them; a small cluster with no edge leaving it (a whole component) stays apart.
- **Labels** are canonical (by decreasing size), so they do not carry over between runs.

`consensus` runs Leiden R times (default 10) with seeds drawn from the base seed, computes the co-assignment c_ij (share of runs putting i and j together) **on the edges only**, and runs Leiden once more on the graph reweighted by A_ij · c_ij, keeping the null model of the original graph (its node strengths and 2W for modularity, unit node weights for CPM) and the same γ. Reweighting rather than using c_ij alone keeps the unit of γ; keeping the original null model makes a partition all runs agree on a fixed point (with the null model of the reweighted graph, modularity would split communities once their outside edges vanish). Edges the runs always cut vanish, so consensus communities are connected in the original graph. Stability scores per cluster and per node are defined in [METRICS.md](METRICS.md#consensus-stability). `min_size` applies to the consensus partition, not to the runs. On the hard LFR graph (mixing 0.73), the consensus reaches ARI 0.656 where single runs reach 0.40 to 0.49.

`hierarchy` computes one consensus per resolution, strictly increasing (coarse to fine), each with its own seed, and links every cluster to the cluster of the previous level that holds most of its nodes (`parent`, `parent_overlap`). Levels are not forced to nest.

`quality` holds modularity, CPM, conductance, ARI and AMI; `partition` holds validation, canonical labels, cluster sizes and connected components. All sorts use `u64` keys and `sort_unstable`, so `engine.wasm` carries one sort instantiation.

Measured on a kNN-like graph (`cargo run --release -p semantic-atlas-engine --example bench_communities 20000 10 1.0`, then `node scripts/bench-communities.mjs --cpu 5`): 20,000 points from 100 overlapping Gaussian clusters in 8 dimensions, 10 nearest neighbours each, symmetrised (mean degree 14.0), modularity γ = 1, until stable (29 to 38 iterations), one core:

| Call | Native (release) | `engine.wasm`, Node 24 | Target |
|---|--:|--:|--:|
| Leiden, one run (median of seeds 0 to 4) | 1.16 s | 1.38 s (first run 2.0 s) | about 1 to 2 s |
| Consensus, 10 runs + the consensus run | 12.6 s | 15.1 s | |
| Hierarchy, 3 levels (γ = 0.25, 1, 4) × consensus of 10 runs | 30.0 s | 36.7 s | under 45 s |

Load average 1.6 to 2.5 on 6 cores during the measurements; WebAssembly memory 18 MiB. Natively and in WebAssembly the qualities are the same bit for bit (0.6685596160152976 for seed 0; 3, 30 and 132 clusters for the hierarchy). Each iteration after the first costs about 31 ms natively on this graph, and most of the gain comes early: `max_iterations = 2` takes 0.115 s for Q = 0.659 to 0.663, 10 iterations take 0.37 s for Q = 0.667 to 0.671, and running until stable gives Q = 0.669 to 0.672 (seed to seed variation is of the same order).

Tests cover: the karate club, a planted partition, four LFR graphs, reference values of networkx and scikit-learn, connectivity, monotone quality, determinism, relabelling invariance, warm start, fixed nodes, small clusters, consensus stability, hierarchy parents, degenerate graphs, invalid input, and the refinement and aggregation invariants (unit tests).

## Build settings

- `opt-level = "s"`, `lto`, `codegen-units = 1`, `panic = "abort"`, `strip`: a small, deterministic module. `embed.wasm` uses the `release-embed` profile (`opt-level = 3`), then binaryen `wasm-metadce` and `wasm-opt -O3` (pinned version_133).
- `+simd128` on the WebAssembly target (Chromium, Firefox, Safari and iOS 16.4 or later).
- The toolchain is pinned (`rust-toolchain.toml`), and `Cargo.lock` is committed.
