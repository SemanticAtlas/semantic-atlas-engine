# Projections

Maps of note vectors in 2D or 3D (`engine.wasm`, module `projection` of the Rust crate). Every map is a row-major `Float32Array` of `n * outDims` values. Every random step takes an explicit seed and every `exp`, `ln` and power goes through `detmath`, so a map is the same, **bit for bit**, natively and in WebAssembly, for the same input and seed (checked by `crates/engine/tests/projection_reference.rs` and `npm/tests/projections.test.ts`).

## API (TypeScript)

```ts
const knn = engine.knnGraph(vectors, n, dims, k);           // exact kNN, weights = cosine
const start = engine.pca(vectors, n, dims, 2, seed);        // principal components
const tsne = engine.tsne(knn, { init: start, seed });       // or { outDims: 3, ... }
const umap = engine.umap(knn, { init: start, seed });
const pacmap = engine.pacmap(vectors, n, dims, { seed });   // starts from its own PCA
const q = engine.projectionQuality(vectors, n, dims, tsne, 2, { k: 10, sample: 2000 });
// q = { trustworthiness, continuity, knnPreservation, evaluated }

// Recompute after the vault changed, keeping the map in place:
const placed = Uint8Array.from(ids, (id) => (previous.has(id) ? 1 : 0));
const startNew = engine.placeAmong(knnNew, 2, previousPositionsOrZeros, placed, seed);
const next = engine.tsne(knnNew, { init: startNew, warmStart: true, seed });
const aligned = engine.procrustes(previousOfTheSameNotes, nextOfTheSameNotes, m, 2);
```

| Function | Input | Defaults | Cost |
|---|---|---|---|
| `pca(vectors, n, dims, outDims = 2, seed = 0)` | L2-normalised vectors | 100 subspace iterations at most | O(n d m) per iteration |
| `tsne(knn, options)` | kNN graph (or its `directed` matrix) | perplexity `clamp(k / 3, 2, 30)`, 750 iterations (250 exaggerated by 12), learning rate `max(n / 48, 50)`, θ = 0.5 | O(n log n) per iteration |
| `umap(knn, options)` | kNN graph | `minDist` 0.1, `spread` 1, 500 epochs (200 above 10,000 nodes), 5 negative samples | O(n k) per epoch |
| `pacmap(vectors, n, dims, options)` | L2-normalised vectors | 10 near pairs, `mnRatio` 0.5, `fpRatio` 2, 450 iterations | O(n² d) once (exact neighbours), then O(n) per iteration |
| `procrustes(reference, moving, n, outDims, weights?)` | two maps of the same points | equal weights | O(n) |
| `projectionQuality(vectors, n, dims, map, outDims, { k, sample, seed })` | vectors and map | k = 10, every point | O(q n (d + log n)) for q evaluated points |
| `placeAmong(knn, outDims, positions, placed, seed)` | kNN graph, positions of the placed nodes | 10 passes | O(n k) per pass |

Options common to `tsne`, `umap` and `pacmap`: `outDims` (2 or 3; 1 allowed), `seed`, `init` (starting positions) and `warmStart`.

- Without `warmStart`, `init` is a start to rescale: t-SNE centres it and scales its first axis to a standard deviation of 1e-4 (openTSNE), UMAP to `[-10, 10]`, PaCMAP to 0.01. Give `pca(...)`: it is better than the random start used otherwise (PaCMAP computes it itself).
- With `warmStart`, `init` is a previous map, used as it is: t-SNE skips the exaggeration and runs 400 iterations, UMAP 150 epochs at a quarter of the learning rate, PaCMAP its last phase (250 iterations) at a tenth. New points should first be placed with `placeAmong`.

## Algorithms

- **Principal components**: subspace iteration on the centred vectors without forming the covariance matrix, then a Rayleigh-Ritz rotation (Jacobi) to order the components; each component's largest loading is made positive, so the result does not depend on the seed beyond rounding.
- **t-SNE** (van der Maaten and Hinton, 2008; van der Maaten, 2014): conditional affinities on the kNN rows only, distances `2 (1 - cos)`, precision found by bisection on the entropy (each row's perplexity is capped at its number of neighbours minus one), symmetrised `P = (P_cond + P_condᵀ) / 2n`. Gradient with Barnes-Hut repulsion (quadtree in 2D, octree in 3D; cells of exact duplicates are not split beyond depth 48), gains (+0.2 / ×0.8, floor 0.01) and momentum 0.5 then 0.8, as scikit-learn. The map is re-centred after each step.
- **UMAP** (McInnes, Healy and Melville, 2018): `ρ_i` = distance to the nearest neighbour, `σ_i` by bisection so that the memberships sum to `log2(k + 1)` (the point itself counted, as the reference implementation), fuzzy union `w = a + aᵀ - a∘aᵀ`, edges pruned below `max / epochs`, then the reference stochastic gradient descent: each edge sampled in proportion to its weight, both ends moved, negative samples moving the head only, gradients clipped at 4, learning rate decreasing linearly. The curve parameters `(a, b)` are fitted by Levenberg-Marquardt like `find_ab_params` (`(1.577, 0.895)` for the defaults).
- **PaCMAP** (Wang, Huang, Rudin and Shaposhnik, 2021): near pairs among the 50 + `nNeighbors` exact neighbours ranked by the scaled distance `d²_ij / (σ_i σ_j)` (`σ` = mean distance to the 4th to 6th neighbours), mid-near pairs (second closest of six random points), further pairs (random non-neighbours); losses `d̃ / (10 + d̃)`, `d̃ / (10⁴ + d̃)`, `1 / (1 + d̃)` with `d̃ = 1 + |y_i - y_j|²` and the three-phase weights (near 2, 3, 1; mid-near 1000 → 3, 3, 0; further 1); Adam (β = 0.9, 0.999).
- **Procrustes**: weighted centring, rotation (or reflection) from the polar factor of the cross-covariance `M (MᵀM)^(-1/2)`, scale `trace(S) / Σ w |b - b̄|²`.
- **Placement**: unplaced nodes go, in passes, to the mean of their placed neighbours weighted by `max(cos, 0) + 1e-6`, plus a seeded jitter of 1e-3 times the spread of the map; nodes without placed neighbours go to the centre.

## Measured results

`just bench-projections`, on the 480 multilingual Wikipedia introductions of spike S3 (granite-embedding-97m-multilingual-r2 vectors, 384 dimensions, `defaultK` = 15), `engine.wasm` in Node 24 on one core:

| Method | kNN k | Time (s) | Trustworthiness@10 | Continuity@10 | 10-NN kept |
|---|---|---|---|---|---|
| PCA | - | 0.32 | - | - | - |
| t-SNE | 15 | 1.16 | 0.924 | 0.904 | 0.476 |
| t-SNE | 90 | 0.94 | 0.923 | 0.891 | 0.500 |
| UMAP | 15 | 0.64 | 0.930 | 0.915 | 0.492 |
| PaCMAP | - | 0.33 | 0.915 | 0.909 | 0.445 |

Targets of the specification (§8.3): trustworthiness ≥ 0.90 for t-SNE and ≥ 0.85 for UMAP and PaCMAP, continuity ≥ 0.85, 10-NN preservation ≥ 0.35: met. Times are below the budget (3 s for t-SNE, 2 s for UMAP or PaCMAP, at 500 notes). The native build gives the same values in about 0.6 to 0.8 of the time.

**Stability**: the first 95 % of the vectors are mapped, then all of them from that map (warm start, new points placed among their neighbours, Procrustes alignment). Mean move of the old points, as a share of the map's diameter: t-SNE 1.3 % (2.2 % with k = 15), UMAP 4.3 %, PaCMAP 4.3 % (target ≤ 5 %).

The integration tests (`crates/engine/tests/projection.rs`) check the same thresholds on seeded synthetic clusters (6 × 50 points in 24 dimensions, and 3D maps), the bit-for-bit determinism, and the stability (t-SNE 0.9 %, UMAP 3.9 %, PaCMAP 1.8 %).

## Limits

- Quality measures are relative to the kNN of the original vectors: they say whether neighbours stay neighbours, not whether distances between far groups mean anything. On a t-SNE or UMAP map, the distance between distant groups and the size of a group are not reliable.
- `pacmap` and `projectionQuality` compute exact neighbours, O(n² d): above a few thousand points, project a sample and place the rest with `placeAmong`, and evaluate a `sample` of points.
- A warm start keeps the map in place only if the vault changed a little; after large changes, recompute from principal components.
