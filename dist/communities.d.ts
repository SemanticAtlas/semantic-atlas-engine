/**
 * Community detection of the engine: Leiden, consensus of several runs with stability scores,
 * hierarchies over resolutions, quality and agreement measures, connected components.
 *
 * Every call copies the matrix and its inputs into the engine, runs, copies the results out and
 * frees everything: nothing stays allocated between calls. Labels returned by the engine are
 * canonical (0..k-1, by decreasing cluster size, ties by smallest node). See docs/ABI.md.
 */
import type { CsrMatrix } from './index.js';
export interface CommunityExports {
    memory: WebAssembly.Memory;
    sa_alloc(bytes: number): number;
    sa_free(ptr: number, bytes: number): void;
    sa_last_error_ptr(): number;
    sa_last_error_len(): number;
    sa_csr_from_triplets(n: number, rows: number, cols: number, vals: number, m: number): number;
    sa_csr_drop(handle: number): void;
    sa_leiden_default_params(out: number): void;
    sa_leiden(csr: number, params: number, initial: number, initialLen: number, fixed: number, fixedLen: number): number;
    sa_consensus(csr: number, params: number): number;
    sa_hierarchy(csr: number, params: number, resolutions: number, levels: number): number;
    sa_parts_levels(h: number): number;
    sa_parts_n(h: number, level: number): number;
    sa_parts_clusters(h: number, level: number): number;
    sa_parts_membership(h: number, level: number): number;
    sa_parts_quality(h: number, level: number): number;
    sa_parts_resolution(h: number, level: number): number;
    sa_parts_iterations(h: number, level: number): number;
    sa_parts_cluster_stability(h: number, level: number): number;
    sa_parts_node_stability(h: number, level: number): number;
    sa_parts_parent(h: number, level: number): number;
    sa_parts_parent_overlap(h: number, level: number): number;
    sa_parts_drop(h: number): void;
    sa_modularity(csr: number, membership: number, n: number, resolution: number): number;
    sa_cpm_quality(csr: number, membership: number, n: number, resolution: number): number;
    sa_conductance(csr: number, membership: number, n: number, out: number): number;
    sa_ari(a: number, b: number, n: number): number;
    sa_ami(a: number, b: number, n: number, normalization: number): number;
    sa_connected_components(csr: number, out: number): number;
    sa_merge_small_clusters(csr: number, membership: number, n: number, minSize: number, out: number): number;
}
/** Quality function optimised by Leiden. */
export type Objective = 'modularity' | 'cpm';
export interface LeidenOptions {
    /** Modularity with resolution (default) or the constant Potts model. */
    objective?: Objective;
    /** Resolution γ ≥ 0 (default 1): larger values give smaller communities. */
    resolution?: number;
    /** Randomness θ ≥ 0 of the refinement, in units of edge weight (default 0.01). */
    theta?: number;
    /** Maximal number of iterations; 0 (default) runs until an iteration changes nothing. */
    maxIterations?: number;
    /** Seed (low 32 bits used; default 0). */
    seed?: number;
    /** Clusters smaller than this merge into their most connected neighbour (default 0: off). */
    minSize?: number;
}
export interface LeidenRunOptions extends LeidenOptions {
    /** Warm start: a previous membership (any labels; 0xffffffff or missing entries start alone). */
    initialMembership?: ArrayLike<number>;
    /** Nodes that keep their starting community (length n). */
    fixed?: ArrayLike<boolean | number>;
}
export interface ConsensusOptions extends LeidenOptions {
    /** Number of Leiden runs (default 10); 1 gives the single run with stabilities of 1. */
    runs?: number;
}
export interface Partition {
    /** Canonical cluster label of each node. */
    membership: Uint32Array;
    clusterCount: number;
    /** Quality on the input graph: modularity, or CPM. */
    quality: number;
    resolution: number;
    iterations: number;
    /** Whether the last iteration changed nothing. */
    stable: boolean;
}
export interface ConsensusPartition extends Partition {
    /** Mean share of the runs keeping each pair of members together, per cluster. */
    clusterStability: Float64Array;
    /** Mean share of a node's cluster that the runs keep with it, per node. */
    nodeStability: Float64Array;
}
export interface HierarchyLevel extends ConsensusPartition {
    /** Parent of each cluster in the previous, coarser level (empty for the first level). */
    parent: Uint32Array;
    /** Share of each cluster's nodes that lie in its parent (empty for the first level). */
    parentOverlap: Float64Array;
}
export type AmiNormalization = 'arithmetic' | 'max';
export interface CommunityApi {
    defaultLeidenOptions(): Required<LeidenOptions> & {
        runs: number;
    };
    /** Leiden communities of a symmetric matrix (see `symmetrize`). */
    leiden(m: CsrMatrix, options?: LeidenRunOptions): Partition;
    /** Consensus of several Leiden runs, with stability scores. */
    consensus(m: CsrMatrix, options?: ConsensusOptions): ConsensusPartition;
    /** One consensus per resolution, strictly increasing (coarse to fine), linked by parents. */
    hierarchy(m: CsrMatrix, resolutions: readonly number[], options?: ConsensusOptions): HierarchyLevel[];
    modularity(m: CsrMatrix, membership: ArrayLike<number>, resolution?: number): number;
    cpmQuality(m: CsrMatrix, membership: ArrayLike<number>, resolution: number): number;
    /** Conductance of each label 0..max (labels below n; NaN for an unused label). */
    conductance(m: CsrMatrix, membership: ArrayLike<number>): Float64Array;
    /** Adjusted Rand index. */
    ari(a: ArrayLike<number>, b: ArrayLike<number>): number;
    /** Adjusted mutual information (Vinh, Epps and Bailey, 2010). */
    ami(a: ArrayLike<number>, b: ArrayLike<number>, normalization?: AmiNormalization): number;
    connectedComponents(m: CsrMatrix): {
        count: number;
        labels: Uint32Array;
    };
    mergeSmallClusters(m: CsrMatrix, membership: ArrayLike<number>, minSize: number): {
        count: number;
        labels: Uint32Array;
    };
}
export declare function communityApi(x: CommunityExports): CommunityApi;
