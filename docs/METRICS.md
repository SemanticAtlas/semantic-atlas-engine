# Measures

Every measure computed by the engine, with its definition, the graph it expects, its cost, the limits of its validity and a reference. `n` is the number of nodes, `m` the number of stored links, `d` the dimension of the vectors, `k` the neighbours per node.

Conventions shared by all measures:

- A graph is a CSR matrix (`graph::Csr`): row `i` holds the links `i -> j`. An undirected graph is a symmetric matrix (both directions stored). Where a measure needs an undirected graph and only uses the pattern (k-core, articulation points, bridges, components), the pattern is symmetrised first: `i - j` exists when `i -> j` or `j -> i` is stored; weights and self-loops are ignored.
- Vectors are `n x d` `f32` values, row by row. The cosine similarity of L2-normalised vectors is their dot product; the embedding models of the engine return normalised vectors.
- Every random step takes a seed (`rng::Rng`), so results are reproducible, and native and WebAssembly results are identical bit for bit: the native results of every measure on one small case (`crates/engine/tests/fixtures/metrics-native.json`) are compared with `engine.wasm` by the loader tests.
- Values are computed in `f64` (similarities and kNN weights in `f32`), in a fixed order.

Reference values: `scripts/make-graph-references.py` (networkx 2.8.8) writes `crates/engine/tests/fixtures/graph-references.json`: Zachary's karate club (weighted, with its two clubs as partition), a directed graph with dangling nodes and an isolated node, a weighted graph with tied shortest paths, a weighted directed graph, a path, a star, two triangles joined by a bridge, a disconnected graph, and two random graphs.

<!-- Section: kNN graph, similarity, hubness (feat/graph-metrics) -->

## kNN graph and similarities

### Exact kNN graph (`knn`)

- **Definition**: for each node `i`, the `k` nodes `j != i` with the highest similarity `s_ij = v_i . v_j`, sorted by decreasing similarity, ties broken by the lower index. `k` is capped at `n - 1`. Returned as lists (`KnnLists`), as a directed CSR with the similarities as weights, and symmetrised: **union** (`i - j` if either lists the other, weight `max(w_ij, w_ji)`) or **mutual** (both list each other, weight `min`). For a kNN graph both directions carry the same similarity.
- **Default k**: `round(sqrt(n))` clamped to `[5, 15]` (`knn::default_k`).
- **Input**: L2-normalised vectors. With other vectors the measure is the dot product, not the cosine.
- **Algorithm**: every pair `i < j` once, by blocks of 32 query rows x 128 candidate rows, with 2 x 4 tiles of dot products; the similarity is offered to both rows' bounded sorted lists. Each dot product has one fixed order (four lane sums over coordinates `4t + l`, reduced as `(l0 + l1) + (l2 + l3)`, then the remaining coordinates), computed with WebAssembly `simd128` (`f32x4`), SSE2 natively, or a portable path: all give the same bits, so `s_ij == s_ji` exactly and the lists do not depend on the platform.
- **Complexity**: O(n^2 d) time, O(n k) memory. Measured: 5,000 x 384 vectors in 0.96 s in WebAssembly, 20,000 in 15 s (see the end of this page).
- **Validity**: exact. The quadratic cost limits it to some tens of thousands of nodes; an approximate index (HNSW) can implement the `NeighbourSearch` trait later, and every measure below takes lists or a CSR, not the search.
- **Tests**: equality with a naive O(n^2) search on random data with many exact ties (proptest, every compiled path), bit-for-bit symmetry of the dot product, determinism, the naive search re-implemented in JavaScript against `engine.wasm`.

### Similarity distribution (`similarity::SimilarityDistribution`)

- **Definition**: the sorted similarities of `p` pairs `(i, j)`, `i != j`, drawn uniformly with replacement with the seeded generator (default `p = 20,000`). When there are at most `p` distinct pairs, every pair is used once and the distribution is exact. **Centiles** 0 to 100 by linear interpolation between order statistics (the default of `numpy.quantile`). **Centile of a similarity** `s`: `100 (#{x < s} + #{x = s} / 2) / p` (mid-rank), in `[0, 100]`.
- **Purpose**: embedding models do not spread similarities over `[-1, 1]` (unrelated texts can score 0.7), so a similarity is read against the collection's own distribution.
- **Complexity**: O(p d + p log p).
- **Validity**: a sampled centile `q` has a standard error of about `sqrt(q (1 - q) / p)` in rank: 0.16 centile points at the median and 0.022 at the 99.9th centile for `p = 20,000`; but the 99.9th centile rests on the 20 largest sampled values, so its similarity value is noisy. Sampling the pairs, not the nodes, gives each pair the same weight.
- **Reference**: Hyndman and Fan (1996), "Sample quantiles in statistical packages", *The American Statistician* 50(4), definition 7.

### Near duplicates (`similarity::near_duplicates`)

- **Definition**: pairs `(a, b)`, `a < b`, of the directed kNN graph whose similarity is at least `max(floor, quantile(centile / 100))`; defaults `centile = 99.9`, `floor = 0.95`. Sorted by decreasing similarity, then `(a, b)`.
- **Why both**: the centile adapts to the model (a high but ordinary similarity is not a duplicate); the floor prevents a collection of very different notes from reporting its closest ordinary pairs.
- **Complexity**: O(n k log(n k)).
- **Validity**: only pairs present in the kNN lists are found: a node with more than `k` duplicates reports `k` of them.

### Isolation (`similarity::isolation`)

- **Definition**: `1 - s`, `s` the similarity of the nearest neighbour (the highest weight of the row of the directed kNN graph). 1 for a node without neighbours.
- **Complexity**: O(n k).
- **Validity**: in `[0, 2]`; read it against the similarity distribution (a value is only unusual relative to the collection).

## Hubness

### k-occurrence and skewness (`hubness::hubness`)

- **Definition**: the k-occurrence `N_k(x)` is the number of kNN lists that hold `x` (the in-degree of the directed kNN graph). For a weighted graph, each row is first re-ranked by weight (ties: lower index) and its best `k` entries kept; `k = 0` keeps whole rows. Hubness is the skewness of `N_k`, `m3 / m2^(3/2)` with population moments (`scipy.stats.skew`, `bias=True`); also reported: mean (= `k` for a kNN graph), standard deviation, maximum, number of anti-hubs (`N_k = 0`).
- **Complexity**: O(m log d) for the re-ranking, O(n) for the moments.
- **Validity**: the skewness needs `n` much larger than `k`. A skewness above 1 is commonly taken as strong hubness.
- **Reference**: Radovanovic, Nanopoulos and Ivanovic (2010), "Hubs in space: popular nearest neighbors in high-dimensional data", *JMLR* 11.

### Corrections (`hubness::correct_hubs`)

All three take a **candidate** kNN graph with `K >= k` entries per row (directed, weights = similarities; `K = 3k` recommended, `hubness::CANDIDATE_FACTOR`), compute a corrected weight for each candidate pair, re-rank each row by it (ties: higher similarity, then lower index), keep the best `k`, and return these lists (`directed`) and their union as a weighted symmetric CSR (`symmetric`). With `K = k`, the shared-neighbour and local-scaling corrections can only reorder the lists, so they leave the k-occurrence unchanged (tested): the extra candidates are what lets a hub leave a list.

- **(a) Mutual kNN**: keep `i - j` only when each is among the other's `k` best candidates; weight = similarity. Degrees are at most `k`; isolated nodes can appear. O(n K log K).
- **(b) Shared nearest neighbours**: weight `|C+(i) ∩ C+(j)| / (K + 1)`, where `C+(i)` holds the `K` candidates of `i` and `i` itself (so two nodes listing each other share at least 2). Values in `(0, 1]`, symmetric. O(n K^2). Reference: Jarvis and Patrick (1973), "Clustering using a similarity measure based on shared near neighbors", *IEEE Trans. Computers* C-22(11); its hub reduction: Flexer and Schnitzer (2013), "Can shared nearest neighbors reduce hubness in high-dimensional spaces?", ICDM Workshops.
- **(c) Local scaling**: weight `exp(-d_ij^2 / (sigma_i sigma_j))`, with `d = 1 - s` (cosine distance) and `sigma_i` the distance from `i` to its k-th neighbour (at least `1e-6`, so duplicates stay finite). Values in `(0, 1]`, symmetric. O(n K log K). Reference: Zelnik-Manor and Perona (2004), "Self-tuning spectral clustering", *NIPS* 17; its hub reduction: Schnitzer, Flexer, Schedl and Widmer (2012), "Local and global scaling reduce hubs in space", *JMLR* 13.
- **Validity**: the corrections only reorder within the `K` candidates; with an exact search over all pairs they would reduce hubness further (mutual proximity in particular, not implemented: a prototype with a Gaussian approximation from 200 sampled distances per node reduced the skewness from 4.2 to 0.9 with `K = 3k`, close to local scaling's 1.3).
- **Tests**: on 1,500 normalised Gaussian vectors of dimension 100 around a common direction (`k = 10`, `K = 30`; centred Gaussian vectors would be uniform on the sphere once normalised, without hubs), the skewness falls from 3.74 to 0.66 (mutual), 1.77 (shared neighbours) and 1.13 (local scaling); hand-computed weights on small graphs.

<!-- Section: centralities and structure (feat/graph-metrics) -->

## Centralities

### Degrees and strengths (`centrality::degrees`)

- **Definition**: in and out degrees (number of links `j -> i`, `i -> j`) and strengths (sums of their weights); a self-loop counts once in each direction. For a symmetric matrix, in = out.
- **Complexity**: O(n + m).

### PageRank (`centrality::pagerank`)

- **Definition**: power iteration from the uniform vector, `x' = alpha (x P + (sum of x over dangling nodes) / n) + (1 - alpha) p`, where `P` follows each out-link in proportion to its weight (or uniformly with `weighted: false`), `alpha` the damping (default 0.85) and `p` the personalisation (uniform by default, normalised). Dangling nodes (no out-link, or only zero weights) spread their mass **uniformly**, also with a personalisation. Stops when the L1 change of an iteration is below `n * tolerance` (default `1e-6`, at most 100 iterations, as networkx); not converging is an error. The scores sum to 1.
- **Input**: any graph with non-negative weights (directed: rows are out-links); an undirected graph as a symmetric matrix. Self-loops are followed.
- **Complexity**: O(n + m) per iteration.
- **Validity**: the stopping rule bounds the change between iterations, not the error (about `alpha / (1 - alpha)` times larger at worst); tighten `tolerance` when the values themselves matter. Deviation from networkx: with a personalisation, networkx spreads dangling mass like the personalisation unless `dangling=` is given; the references use `dangling` = uniform.
- **Tests**: networkx references within 1e-6 (measured: at most 6e-17 with `tolerance = 1e-13`); sum to 1; relabelling invariance; no NaN on random graphs.
- **Reference**: Page, Brin, Motwani and Winograd (1999), "The PageRank citation ranking: bringing order to the Web", Stanford InfoLab.

### Betweenness (`centrality::betweenness`)

- **Definition**: `b(v) = sum over s != v != t of sigma_st(v) / sigma_st`, the share of shortest `s - t` paths through `v`, endpoints excluded, computed by Brandes' accumulation. **Unweighted**: breadth-first search, every link has length 1. **Weighted**: Dijkstra, weights are lengths (strictly positive); two paths are equally short when their `f64` sums are equal, as in networkx. Rescaling as networkx: normalised (default) divides by `(n - 1)(n - 2)` (for `n > 2`); unnormalised halves the values of an undirected graph.
- **Input**: `directed: false` (default) needs a symmetric matrix (checked); `directed: true` uses rows as out-links. For a similarity graph, convert similarities to lengths first (for example `1 - s`).
- **Complexity**: O(n m) unweighted, O(n m + n^2 log n) weighted; O(n + m) memory.
- **Tests**: networkx references (exact, weighted, normalised and not, directed and undirected) within 1e-9; relabelling invariance; no NaN.
- **Reference**: Brandes (2001), "A faster algorithm for betweenness centrality", *J. Math. Sociology* 25(2).

### Sampled betweenness (`BetweennessOptions::sources`)

- **Definition**: the same accumulation from `k` distinct sources drawn with the seeded generator (partial Fisher-Yates), scaled by `n / k`, as networkx's `k=` option (the sample itself differs: the generators differ). `k >= n` is the exact computation.
- **Complexity**: O(k m) unweighted, O(k (m + n log n)) weighted.
- **Validity**: an unbiased estimate whose error falls like `1 / sqrt(k)`: on a 400-node random graph, the mean relative L1 error over 8 seeds is 0.79, 0.45 and 0.20 for 8, 32 and 128 sources (test). Large values are estimated much better than small ones.
- **Reference**: Brandes and Pich (2007), "Centrality estimation in large networks", *Int. J. Bifurcation and Chaos* 17(7).

## Structure

### k-core decomposition (`structure::core_numbers`)

- **Definition**: the core number of a node is the largest `k` such that it belongs to a subgraph where every node has at least `k` neighbours.
- **Input**: undirected pattern (direction, weights and self-loops ignored; networkx refuses self-loops).
- **Complexity**: O(n + m) (bucket sort), after O(m log m) to build the pattern.
- **Tests**: equal to networkx `core_number` on every undirected reference graph; relabelling invariance.
- **Reference**: Batagelj and Zaversnik (2003), "An O(m) algorithm for cores decomposition of networks", arXiv cs/0310049.

### Articulation points and bridges (`structure::articulation_points`, `structure::bridges`)

- **Definition**: an articulation point is a node whose removal increases the number of connected components; a bridge is a link whose removal does. Bridges are returned as `(a, b)`, `a < b`, sorted.
- **Input**: undirected pattern.
- **Algorithm**: Hopcroft-Tarjan low-link depth-first search with an explicit stack (no recursion): a path of 300,000 nodes runs on a 256 KiB thread stack (test).
- **Complexity**: O(n + m) after building the pattern.
- **Tests**: equal to networkx on every undirected reference graph; on random graphs, removing an articulation point increases the number of components.
- **Reference**: Hopcroft and Tarjan (1973), "Algorithm 447: efficient algorithms for graph manipulation", *CACM* 16(6); Tarjan (1974), "A note on finding the bridges of a graph", *Inf. Process. Lett.* 2(6).

### Connected components (`connected::connected_components`)

- **Definition**: components of the undirected pattern, numbered `0..count` in the order of their smallest node; sizes on request.
- **Complexity**: O(n + m), breadth-first, no recursion.
- **Note**: kept in its own module (`connected.rs`, ABI `sa_metrics_components`) so that it can be merged with another components routine of the engine.

## Partitions

### Participation coefficient and within-module degree z-score (`roles::roles`)

- **Definition**: for a partition into modules, `k_i` the degree of `i` (strength with `weighted`), `k_is` its links into module `s`: participation `P_i = 1 - sum_s (k_is / k_i)^2` (0 without links), within-module z-score `z_i = (k_i,m - mean_m) / std_m` over the nodes of the module `m` of `i` (population standard deviation; 0 when it is 0).
- **Input**: a symmetric matrix for an undirected graph (rows are read as neighbourhoods), self-loops ignored, non-negative weights; one module id per node, below `n`.
- **Complexity**: O(m log d).
- **Tests**: equal within 1e-12 to the definition written independently in `scripts/make-graph-references.py` (unweighted and weighted).
- **Reference**: Guimera and Amaral (2005), "Functional cartography of complex metabolic networks", *Nature* 433.

### Roles (`roles::Role`)

- **Definition**: hubs have `z >= 2.5`. Non-hubs: R1 ultra-peripheral (`P <= 0.05`), R2 peripheral (`<= 0.62`), R3 connector (`<= 0.80`), R4 kinless. Hubs: R5 provincial (`P <= 0.30`), R6 connector (`<= 0.75`), R7 kinless. Simplification (`Role::simple`): **core** = R5 (hub of its own module), **connector** = R3, R4, R6, R7 (links spread over several modules), **peripheral** = R1, R2.
- **Validity**: the thresholds were set by Guimera and Amaral on metabolic networks; with small modules the z-score is coarse (a module of 3 nodes cannot reach 2.5).

### Silhouette (`silhouette::silhouette`)

- **Definition**: with the cosine distance `d(i, j) = 1 - cos(v_i, v_j)`, `a(i)` the mean distance to the other members of its cluster, `b(i)` the smallest mean distance to another cluster, `s(i) = (b - a) / max(a, b)`; 0 for a node alone in its cluster (as scikit-learn). Means per cluster and overall.
- **Algorithm**: the mean cosine distance from `i` to a cluster `C` is `1 - u_i . (sum of u_j over C) / |C|`, `u` the normalised vectors, so the cluster sums give the **exact** silhouette in O(n K d) for `K` clusters instead of O(n^2 d). **Sampled**: the values of `s` nodes drawn without replacement with a seed, each exact; the cluster and overall means are then estimates (standard error about `std(s) / sqrt(s)`), in O((n + s K) d). Useful when `K` is large.
- **Input**: vectors (normalised here), one cluster id per node below `n`; at least two non-empty clusters; no zero vector.
- **Tests**: equal within 1e-9 to the pairwise definition (with a singleton and empty cluster ids); sampled values equal to the exact ones; values in `[-1, 1]`; invariance to relabelling nodes and clusters.
- **Reference**: Rousseeuw (1987), "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis", *J. Comput. Appl. Math.* 20.

## Projections

Definitions of the map quality measures (`projection::projection_quality`); the projections themselves are described in [PROJECTIONS.md](PROJECTIONS.md). Neighbours are ranked by cosine similarity in the original space and by Euclidean distance on the map, ties by lower index; `r(i, j)` is the rank of `j` seen from `i` in the original space (1 = nearest), `r̂(i, j)` on the map, `N_k(i)` and `N̂_k(i)` the k nearest.

### Trustworthiness (`ProjectionQuality::trustworthiness`)

- **Definition**: `T(k) = 1 - 2 / (q k (2n - 3k - 1)) Σ_i Σ_{j ∈ N̂_k(i) \ N_k(i)} (r(i, j) - k)`, over `q` evaluated points (`q = n` without sampling). Penalises points shown as neighbours that are far in the original space.
- **Input**: L2-normalised vectors, a map of the same `n` points, `k ≥ 1` with `2n - 3k - 1 > 0`; `sample` evaluates that many seeded points (ranks still over all points).
- **Cost**: O(q n (d + log n)).
- **Validity**: 1 is perfect; a random map gives about 0.5. With sampling, the value is an estimate (standard error about `std / sqrt(q)`).
- **Tests**: 1 for an order-preserving map of points on an arc, below 0.8 for a shuffled one; same value on a sample of a perfect map.
- **Reference**: Venna and Kaski (2001), "Neighborhood preservation in nonlinear projection methods: an experimental study", *ICANN*; same normalisation as `sklearn.manifold.trustworthiness`.

### Continuity (`ProjectionQuality::continuity`)

- **Definition**: `C(k) = 1 - 2 / (q k (2n - 3k - 1)) Σ_i Σ_{j ∈ N_k(i) \ N̂_k(i)} (r̂(i, j) - k)`. Penalises true neighbours shown far apart.
- **Input, cost, validity**: as trustworthiness.
- **Reference**: Venna and Kaski (2001).

### Preservation of the k nearest neighbours (`ProjectionQuality::knn_preservation`)

- **Definition**: mean over evaluated points of `|N_k(i) ∩ N̂_k(i)| / k`.
- **Input, cost**: as trustworthiness.
- **Validity**: in `[0, 1]`; a random map gives about `k / n`. Stricter than trustworthiness: a neighbour at rank `k + 1` counts as lost. The specification's target is 0.35 at k = 10.
- **Reference**: Lee and Verleysen (2009), "Quality assessment of dimensionality reduction: rank-based criteria", *Neurocomputing* 72 (the `Q_NX(k)` curve at one k).

### Displacement after an update

- **Definition**: mean distance between the old positions and the new ones of the same points after Procrustes alignment (`projection::procrustes`), divided by the diameter of the old map (diagonal of its bounding box).
- **Use**: stability of a map recomputed from the previous one after the vault changed (target ≤ 5 % after adding 5 % of notes). Measured in [PROJECTIONS.md](PROJECTIONS.md#measured-results).

<!-- Section: measured performance of the graph measures (feat/graph-metrics) -->

## Performance of the kNN graph and graph measures

`just bench-metrics` runs `crates/engine/examples/bench_metrics.rs` (native, release profile) and `scripts/bench-metrics.mjs` (`engine.wasm` in Node 24.7 through the TypeScript loader, copies included), one thread pinned to CPU 0 (a P-core of an Intel Pentium Gold 8505, its hyperthread sibling busy). Vectors: `n x 384` Gaussian values around a common direction, L2-normalised (hubby like real embeddings; the native and JavaScript generators differ in the last bits, hence 442,580 and 442,582 links). Graph measures on the union kNN graph of 20,000 nodes, `k = 15` (442,580 stored links, 22 per node). Times in ms, median of 1 to 5 runs. The machine was shared: load average 6.7 to 8.1 during this run.

| Step | native | engine.wasm |
|---|---:|---:|
| kNN exact, n = 1,000, d = 384, k = 15 | 49 | 55 |
| kNN exact, n = 5,000 | 817 | 956 |
| kNN exact, n = 20,000 | 13,506 | 14,799 |
| kNN exact, n = 5,000, portable kernel | | 6,655 |
| similarity centiles, 20,000 pairs | 9 | 19 |
| hubness correction, n = 5,000, K = 45 -> k = 15: mutual | 15 | 40 |
| shared nearest neighbours | 144 | 344 |
| local scaling | 22 | 62 |
| PageRank, default tolerance (3 iterations) | 3 | 10 |
| PageRank, tolerance 1e-10 (11 iterations) | 8 | 17 |
| betweenness, 512 sampled sources, unweighted | 2,623 | 3,037 |
| betweenness, 512 sampled sources, weighted (Dijkstra) | 5,244 | 4,836 |
| k-core | 110 | 141 |
| articulation points | 122 | 134 |
| bridges | 107 | 120 |
| connected components | 84 | |
| hubness (k-occurrence, skewness) | 14 | 6 |
| roles, 50 modules | 12 | 21 |
| silhouette, exact, 50 clusters | 236 | 265 |
| silhouette, 2,000 sampled nodes, 50 clusters | 33 | 43 |

- **Target met**: 5,000 x 384 vectors in under 1 s in WebAssembly (0.94 to 1.09 s over three runs), "a few seconds" was asked; `simd128` is 7 times faster than the portable kernel. 20,000 nodes take 15 s, which is the limit of an exact search; beyond, an approximate index is needed.
- Hubness on these vectors: skewness 1.93 for `k = 15`; after correction -0.15 (mutual), 1.00 (shared neighbours), 0.66 (local scaling).
- The default PageRank stopping rule (L1 change below `n * 1e-6`, as networkx) stops after 3 iterations at this size; use a smaller tolerance for accurate values (11 iterations at `1e-10`).
- k-core, articulation points, bridges and components are dominated by building the undirected pattern (a sort of the links).
- Other runs at load 3.2 to 4.2 gave the same kNN times within 15 % (5,000: 0.75 to 0.83 s native, 0.93 to 1.09 s wasm; 20,000: 13.1 s native, 14.8 to 16.8 s wasm) and 2.6 to 5.8 s for the unweighted sampled betweenness natively: the measures that walk the graph are sensitive to the load of the hyperthread sibling.

<!-- Section: community detection (feat/leiden) -->

## Community detection

The community measures expect graphs that are **undirected and weighted**: a symmetric CSR matrix (`w(i, j) = w(j, i)`, bit for bit), without self-loops, with non-negative weights, as built by `symmetrize`. Other input is refused with an error. Notation: n nodes, m stored entries (twice the number of edges), A the weight matrix, k_i = Σ_j A_ij the strength of node i, 2W = Σ_i k_i the total weight, c_i the cluster of node i, δ the Kronecker delta.

Partitions are membership vectors. Results of the engine use **canonical labels**: 0..k−1 by decreasing cluster size, ties broken by the smallest node of each cluster.

Reference values are produced by [`scripts/make-community-fixtures.py`](../scripts/make-community-fixtures.py) (networkx 2.8.8, scikit-learn 1.5.2, seeded) and stored in [`crates/engine/tests/fixtures/communities-reference.json`](../crates/engine/tests/fixtures/communities-reference.json); the largest deviations measured are given below.

### Modularity

- **Definition**: Q = 1/(2W) Σ_ij (A_ij − γ k_i k_j / (2W)) δ(c_i, c_j), with resolution γ ≥ 0 (γ = 1: Newman and Girvan). Computed per cluster as Σ_c [L_c / (2W) − γ (K_c / (2W))²], where L_c is the weight inside c (ordered pairs) and K_c its total strength.
- **Graph**: undirected weighted. A graph without edge weight gives 0.
- **Cost**: O(n log n + m).
- **Validity**: Q ≤ 1; comparable only between partitions of the same graph and γ. Modularity has a resolution limit (Fortunato and Barthélemy, 2007): at γ = 1 it may merge communities smaller than about √(2W); raise γ to see them.
- **Reference**: Newman and Girvan (2004), Phys. Rev. E 69:026113; resolution: Reichardt and Bornholdt (2006), Phys. Rev. E 74:016110. Matches `networkx.community.modularity` within 1.2e-16 (karate club, 4 partitions, weighted and unweighted, γ = 0.5, 1, 2).

### Constant Potts model (CPM)

- **Definition**: H = Σ_ij (A_ij − γ n_i n_j) δ(c_i, c_j) over **ordered pairs, i = j included**, that is Σ_c (L_c − γ N_c²), with unit node weights n_i (aggregates of Leiden carry the number of nodes they hold). This is `leidenalg`'s `CPMVertexPartition.quality()` minus the constant γ n.
- **Graph**: undirected weighted; γ in units of edge weight (a cluster is favoured when its internal density exceeds γ).
- **Cost**: O(n log n + m).
- **Validity**: no resolution limit (Traag et al., 2011); the scale of γ depends on the weights, so a γ chosen on one graph does not transfer to a graph with other weights.
- **Reference**: Traag, Van Dooren and Nesterov (2011), Phys. Rev. E 84:016114. Matches the double sum written out in Python within 1.4e-12 (values of order 10² to 10³).

### Conductance

- **Definition**: φ(C) = cut(C) / min(vol(C), vol(V \ C)), where cut(C) is the weight of the edges leaving C and vol(S) = Σ_{i∈S} k_i. One value per label 0..max(label).
- **Graph**: undirected weighted; labels below n.
- **Cost**: O(n + m).
- **Validity**: in [0, 1]; low is well separated. A label without nodes gives NaN; a cluster with no edge leaving it gives 0, also when the denominator is 0 (isolated node, or the whole graph), where networkx raises a division by zero.
- **Reference**: Kannan, Vempala and Vetta (2004), J. ACM 51:497. Matches `networkx.conductance` within 1e-14.

### Cluster count and sizes

- **Definition**: number of distinct labels; nodes per label 0..max(label) (`cluster_sizes`, labels below n).
- **Cost**: O(n), O(n log n) for the canonical labels.

### Adjusted Rand index (ARI)

- **Definition**: the Rand index corrected for chance under the permutation model, computed from the pair confusion matrix like scikit-learn: ARI = 2 (tp·tn − fn·fp) / ((tp + fn)(fn + tn) + (tp + fp)(fp + tn)), counts in exact 128-bit integers. 1 for identical partitions up to labels (including both all-singletons), about 0 for independent ones, possibly negative.
- **Input**: two membership vectors of the same length, any labels.
- **Cost**: O(n log n).
- **Validity**: dominated by large clusters; prefer AMI when the partitions have many small clusters. Exact up to about 2^31 nodes, then computed in `f64`.
- **Reference**: Hubert and Arabie (1985), J. Classif. 2:193. Matches `sklearn.metrics.adjusted_rand_score` exactly (bit for bit) on 13 cases.

### Adjusted mutual information (AMI)

- **Definition**: AMI = (MI − E[MI]) / (avg(H(U), H(V)) − E[MI]), natural logarithm, where E[MI] is the expected mutual information of two random partitions with the same cluster sizes under the hypergeometric model. `avg` is the **arithmetic mean** (default, scikit-learn's default) or the **maximum** (`AmiNormalization::Max`, recommended by Vinh et al.). As in scikit-learn, the denominator is clipped to ±ε. Identical partitions (up to labels) give exactly 1, including all singletons, where scikit-learn divides 0 by 0 (a deliberate difference).
- **Input**: two membership vectors of the same length, any labels.
- **Cost**: O(n log n) plus E[MI]: Σ over pairs of distinct cluster sizes (a, b) of min(a, b) terms (clusters of equal size share their terms, unlike scikit-learn), plus a table of ln k! for k ≤ n (exact sums below 20, Stirling's series above).
- **Validity**: about 0 for independent partitions, can be slightly negative; E[MI] is costly for two partitions with many clusters of many distinct sizes.
- **Reference**: Vinh, Epps and Bailey (2010), J. Mach. Learn. Res. 11:2837. Matches `sklearn.metrics.adjusted_mutual_info_score` within 1.4e-13, both normalisations.

### Connected components

- **Definition**: classes of the reachability relation; edges of weight 0 count. Labels 0..k−1 in order of their smallest node.
- **Cost**: O(n + m).

### Leiden partition

Not a measure but the procedure behind the partitions; see [ARCHITECTURE.md](ARCHITECTURE.md#community-detection). It maximises modularity or CPM, and its communities are connected (γ-connected in the sense of Traag et al., 2019) except, with fixed nodes, communities holding fixed nodes.

- **Cost**: about O(m) per pass of local moving, a few passes per level, a few levels per iteration; measured below.
- **Reference**: Traag, Waltman and van Eck (2019), Sci. Rep. 9:5233.

### Consensus stability

- **Cluster stability** of a consensus cluster K over R runs: the mean, over the runs, of the share of the pairs of members of K that the run puts in the same cluster: (1/R) Σ_r Σ_c C(|K ∩ c|, 2) / C(|K|, 2), over all member pairs (not only edges). 1 for a single node.
- **Node stability** of node i in K: (1/R) Σ_r (|K ∩ c_r(i)| − 1) / (|K| − 1), the mean share of the other members of K that the run keeps with i; for |K| = 1, the share of the runs that also leave i alone. For |K| ≥ 2, the mean node stability of K is its cluster stability.
- **Input**: the consensus partition and the R run partitions of the same graph.
- **Cost**: O(R n log n), never O(n²).
- **Validity**: in [0, 1]. Measures agreement between runs, not correctness: a partition every run finds is stable even if it is far from a ground truth. Depends on θ (the randomness of the refinement) and on the number of runs.

### Hierarchy parent overlap

- **Definition**: for a cluster F of a finer level, its parent is the cluster P of the previous, coarser level that holds most of its nodes (ties to the smallest label), and the overlap is |F ∩ P| / |F|.
- **Cost**: O(n log n) per level.
- **Validity**: 1 when the levels nest; levels are computed independently, so values below 1 show where they do not.

### Measured results

Tests in `crates/engine/tests` (native) and `npm/tests/communities.test.ts` (WebAssembly, the same values bit for bit):

| Benchmark | Measure | Target | Result |
|---|---|---|---|
| Karate club, modularity γ = 1, seeds 0 to 19 | Q | ≥ 0.415 | 0.41979, the known optimum (4 communities), for all 20 seeds |
| Karate club, γ = 0.5 (0.3 to 0.6 also give 2 communities) | ARI to the two factions | ≥ 0.77 | 0.7716, 2 communities, every seed |
| Planted partition, 10 × 100 nodes, p_in = 0.2, p_out = 0.01 | ARI | ≥ 0.95 | 1.0 |
| LFR n = 1000, measured mixing 0.30 | ARI, 5 seeds | ≥ 0.90 | 0.9985 |
| LFR n = 1000, measured mixing 0.50 | ARI, 5 seeds | ≥ 0.70 | 0.955 to 0.980; consensus 0.980 |
| LFR n = 1000, networkx μ = 0.3 (measured 0.47) | ARI, 5 seeds | ≥ 0.90 | 0.995 |
| LFR n = 1000, networkx μ = 0.5 (measured 0.73) | ARI, 5 seeds | ≥ 0.70 | **0.40 to 0.49: missed**; consensus of 10 runs 0.656 |

The LFR graphs come from `networkx.generators.community.LFR_benchmark_graph` (n = 1000, τ1 = 2.5, τ2 = 1.5, maximal degree 50, communities of 20 to 100 nodes, seed 1, self-loops removed). networkx 2.8.8 overshoots the requested mixing parameter by about half and the average degree by about 40 % ([upstream-bugs.md](../upstream-bugs.md)), so two pairs of graphs are kept: **calibrated** ones (`lfr-mu0.30`, `lfr-mu0.50`: requested μ = 0.19 and 0.33 with average degree 15, measured mixing 0.299 and 0.498, average degree 19.0 and 19.5) and **nominal** ones (`lfr-nominal-mu0.3`, `lfr-nominal-mu0.5`: requested μ = 0.3 and 0.5 with average degree 20, measured 0.473 and 0.735, average degree 28). The measured mixing is the mean over nodes of the share of their edges leaving their community, which is what μ means in LFR. Beyond a mixing of about 0.5, communities are no longer denser inside than outside, and modularity-based methods lose them (Lancichinetti and Fortunato, 2009).
