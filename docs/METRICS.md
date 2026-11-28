# Measures

Every measure computed by the engine, with its definition, the graph it expects, its cost, where it stops being meaningful and its reference. Graphs are **undirected and weighted**: a symmetric CSR matrix (`w(i, j) = w(j, i)`, bit for bit), without self-loops, with non-negative weights, as built by `symmetrize`. Other input is refused with an error. Notation: n nodes, m stored entries (twice the number of edges), A the weight matrix, k_i = Σ_j A_ij the strength of node i, 2W = Σ_i k_i the total weight, c_i the cluster of node i, δ the Kronecker delta.

Partitions are membership vectors. Results of the engine use **canonical labels**: 0..k−1 by decreasing cluster size, ties broken by the smallest node of each cluster.

Reference values are produced by [`scripts/make-community-fixtures.py`](../scripts/make-community-fixtures.py) (networkx 2.8.8, scikit-learn 1.5.2, seeded) and stored in [`crates/engine/tests/fixtures/communities-reference.json`](../crates/engine/tests/fixtures/communities-reference.json); the largest deviations measured are given below.

## Modularity

- **Definition**: Q = 1/(2W) Σ_ij (A_ij − γ k_i k_j / (2W)) δ(c_i, c_j), with resolution γ ≥ 0 (γ = 1: Newman and Girvan). Computed per cluster as Σ_c [L_c / (2W) − γ (K_c / (2W))²], where L_c is the weight inside c (ordered pairs) and K_c its total strength.
- **Graph**: undirected weighted. A graph without edge weight gives 0.
- **Cost**: O(n log n + m).
- **Validity**: Q ≤ 1; comparable only between partitions of the same graph and γ. Modularity has a resolution limit (Fortunato and Barthélemy, 2007): at γ = 1 it may merge communities smaller than about √(2W); raise γ to see them.
- **Reference**: Newman and Girvan (2004), Phys. Rev. E 69:026113; resolution: Reichardt and Bornholdt (2006), Phys. Rev. E 74:016110. Matches `networkx.community.modularity` within 1.2e-16 (karate club, 4 partitions, weighted and unweighted, γ = 0.5, 1, 2).

## Constant Potts model (CPM)

- **Definition**: H = Σ_ij (A_ij − γ n_i n_j) δ(c_i, c_j) over **ordered pairs, i = j included**, that is Σ_c (L_c − γ N_c²), with unit node weights n_i (aggregates of Leiden carry the number of nodes they hold). This is `leidenalg`'s `CPMVertexPartition.quality()` minus the constant γ n.
- **Graph**: undirected weighted; γ in units of edge weight (a cluster is favoured when its internal density exceeds γ).
- **Cost**: O(n log n + m).
- **Validity**: no resolution limit (Traag et al., 2011); the scale of γ depends on the weights, so a γ chosen on one graph does not transfer to a graph with other weights.
- **Reference**: Traag, Van Dooren and Nesterov (2011), Phys. Rev. E 84:016114. Matches the double sum written out in Python within 1.4e-12 (values of order 10² to 10³).

## Conductance

- **Definition**: φ(C) = cut(C) / min(vol(C), vol(V \ C)), where cut(C) is the weight of the edges leaving C and vol(S) = Σ_{i∈S} k_i. One value per label 0..max(label).
- **Graph**: undirected weighted; labels below n.
- **Cost**: O(n + m).
- **Validity**: in [0, 1]; low is well separated. A label without nodes gives NaN; a cluster with no edge leaving it gives 0, also when the denominator is 0 (isolated node, or the whole graph), where networkx raises a division by zero.
- **Reference**: Kannan, Vempala and Vetta (2004), J. ACM 51:497. Matches `networkx.conductance` within 1e-14.

## Cluster count and sizes

- **Definition**: number of distinct labels; nodes per label 0..max(label) (`cluster_sizes`, labels below n).
- **Cost**: O(n), O(n log n) for the canonical labels.

## Adjusted Rand index (ARI)

- **Definition**: the Rand index corrected for chance under the permutation model, computed from the pair confusion matrix like scikit-learn: ARI = 2 (tp·tn − fn·fp) / ((tp + fn)(fn + tn) + (tp + fp)(fp + tn)), counts in exact 128-bit integers. 1 for identical partitions up to labels (including both all-singletons), about 0 for independent ones, possibly negative.
- **Input**: two membership vectors of the same length, any labels.
- **Cost**: O(n log n).
- **Validity**: dominated by large clusters; prefer AMI when the partitions have many small clusters. Exact up to about 2^31 nodes, then computed in `f64`.
- **Reference**: Hubert and Arabie (1985), J. Classif. 2:193. Matches `sklearn.metrics.adjusted_rand_score` exactly (bit for bit) on 13 cases.

## Adjusted mutual information (AMI)

- **Definition**: AMI = (MI − E[MI]) / (avg(H(U), H(V)) − E[MI]), natural logarithm, where E[MI] is the expected mutual information of two random partitions with the same cluster sizes under the hypergeometric model. `avg` is the **arithmetic mean** (default, scikit-learn's default) or the **maximum** (`AmiNormalization::Max`, recommended by Vinh et al.). As in scikit-learn, the denominator is clipped to ±ε. Identical partitions (up to labels) give exactly 1, including all singletons, where scikit-learn divides 0 by 0 (a deliberate difference).
- **Input**: two membership vectors of the same length, any labels.
- **Cost**: O(n log n) plus E[MI]: Σ over pairs of distinct cluster sizes (a, b) of min(a, b) terms (clusters of equal size share their terms, unlike scikit-learn), plus a table of ln k! for k ≤ n (exact sums below 20, Stirling's series above).
- **Validity**: about 0 for independent partitions, can be slightly negative; E[MI] is costly for two partitions with many clusters of many distinct sizes.
- **Reference**: Vinh, Epps and Bailey (2010), J. Mach. Learn. Res. 11:2837. Matches `sklearn.metrics.adjusted_mutual_info_score` within 1.4e-13, both normalisations.

## Connected components

- **Definition**: classes of the reachability relation; edges of weight 0 count. Labels 0..k−1 in order of their smallest node.
- **Cost**: O(n + m).

## Leiden partition

Not a measure but the procedure behind the partitions; see [ARCHITECTURE.md](ARCHITECTURE.md#community-detection). It maximises modularity or CPM, and its communities are connected (γ-connected in the sense of Traag et al., 2019) except, with fixed nodes, communities holding fixed nodes.

- **Cost**: about O(m) per pass of local moving, a few passes per level, a few levels per iteration; measured below.
- **Reference**: Traag, Waltman and van Eck (2019), Sci. Rep. 9:5233.

## Consensus stability

- **Cluster stability** of a consensus cluster K over R runs: the mean, over the runs, of the share of the pairs of members of K that the run puts in the same cluster: (1/R) Σ_r Σ_c C(|K ∩ c|, 2) / C(|K|, 2), over all member pairs (not only edges). 1 for a single node.
- **Node stability** of node i in K: (1/R) Σ_r (|K ∩ c_r(i)| − 1) / (|K| − 1), the mean share of the other members of K that the run keeps with i; for |K| = 1, the share of the runs that also leave i alone. For |K| ≥ 2, the mean node stability of K is its cluster stability.
- **Input**: the consensus partition and the R run partitions of the same graph.
- **Cost**: O(R n log n), never O(n²).
- **Validity**: in [0, 1]. Measures agreement between runs, not correctness: a partition every run finds is stable even if it is far from a ground truth. Depends on θ (the randomness of the refinement) and on the number of runs.

## Hierarchy parent overlap

- **Definition**: for a cluster F of a finer level, its parent is the cluster P of the previous, coarser level that holds most of its nodes (ties to the smallest label), and the overlap is |F ∩ P| / |F|.
- **Cost**: O(n log n) per level.
- **Validity**: 1 when the levels nest; levels are computed independently, so values below 1 show where they do not.

## Measured results

Tests in `crates/engine/tests` (native) and `npm/tests/communities.test.ts` (WebAssembly, the same values bit for bit):

| Benchmark | Measure | Target | Result |
|---|---|---|---|
| Karate club, modularity γ = 1, seeds 0 to 19 | Q | ≥ 0.415 | 0.4198 (the known optimum, 4 communities) or above 0.415 for every seed |
| Karate club, γ = 0.5 (0.3 to 0.6 also give 2 communities) | ARI to the two factions | ≥ 0.77 | 0.7716, 2 communities, every seed |
| Planted partition, 10 × 100 nodes, p_in = 0.2, p_out = 0.01 | ARI | ≥ 0.95 | 1.0 |
| LFR n = 1000, measured mixing 0.30 | ARI, 5 seeds | ≥ 0.90 | 0.9985 |
| LFR n = 1000, measured mixing 0.50 | ARI, 5 seeds | ≥ 0.70 | 0.965 to 0.980; consensus 0.980 |
| LFR n = 1000, networkx μ = 0.3 (measured 0.47) | ARI, 5 seeds | ≥ 0.90 | 0.995 |
| LFR n = 1000, networkx μ = 0.5 (measured 0.73) | ARI, 5 seeds | ≥ 0.70 | **0.41 to 0.48: missed**; consensus of 10 runs 0.65 |

The LFR graphs come from `networkx.generators.community.LFR_benchmark_graph` (n = 1000, τ1 = 2.5, τ2 = 1.5, maximal degree 50, communities of 20 to 100 nodes, seed 1, self-loops removed). networkx 2.8.8 overshoots the requested mixing parameter by about half and the average degree by about 40 % ([upstream-bugs.md](../upstream-bugs.md)), so two pairs of graphs are kept: **calibrated** ones (`lfr-mu0.30`, `lfr-mu0.50`: requested μ = 0.19 and 0.33 with average degree 15, measured mixing 0.299 and 0.498, average degree 19.0 and 19.5) and **nominal** ones (`lfr-nominal-mu0.3`, `lfr-nominal-mu0.5`: requested μ = 0.3 and 0.5 with average degree 20, measured 0.473 and 0.735, average degree 28). The measured mixing is the mean over nodes of the share of their edges leaving their community, which is what μ means in LFR. Beyond a mixing of about 0.5, communities are no longer denser inside than outside, and modularity-based methods lose them (Lancichinetti and Fortunato, 2009).
