/**
 * Graph and vector measures of the engine: kNN graphs, similarity distribution, near duplicates,
 * hubness and its corrections, centralities, structure, roles, silhouette and isolation.
 * Definitions, complexity and limits: docs/METRICS.md. C ABI: docs/ABI.md.
 */
import type { CsrMatrix } from './index.js';
/** What the loader of `index.ts` shares with this file. */
export interface MetricsContext {
    exports: WebAssembly.Exports;
    /** Message of the last failure. */
    lastError(): string;
    /** Copies a matrix out of the engine and drops its handle (throws on handle 0). */
    take(handle: number): CsrMatrix;
}
/** Exact kNN graph of a vector set. */
export interface KnnGraph {
    n: number;
    /** Neighbours per node: min(k, n - 1). */
    k: number;
    /** n * k neighbour indices, row by row, most similar first (ties: lower index). */
    neighbours: Uint32Array;
    /** n * k similarities (dot products), matching `neighbours`. */
    similarities: Float32Array;
    /** i -> j for each neighbour j of i, weighted by the similarity. */
    directed: CsrMatrix;
    /** Undirected version (union or mutual), self-loops removed. */
    symmetric: CsrMatrix;
}
export interface KnnOptions {
    /** 'union' (default): i - j if either lists the other; 'mutual': if both do. */
    symmetrize?: 'union' | 'mutual';
    /** Use the portable kernel instead of simd128 (same bits; for tests). */
    portable?: boolean;
}
/** Similarities of random pairs of distinct nodes. */
export interface SimilarityDistribution {
    /** Sorted similarities. */
    sample: Float32Array;
    /** True when every pair was used (n (n - 1) / 2 <= pairs). */
    exhaustive: boolean;
    /** Centiles 0 to 100 (linear interpolation, as numpy.quantile). */
    centiles: Float64Array;
    /** Centile in [0, 100] of a similarity (mid-rank). */
    centileOf(similarity: number): number;
    /** Centiles of many similarities. */
    centilesOf(similarities: Float32Array): Float64Array;
}
export interface NearDuplicate {
    /** Lower node index. */
    a: number;
    b: number;
    similarity: number;
}
export interface HubnessReport {
    /** k-occurrence N_k of every node. */
    counts: Uint32Array;
    skewness: number;
    mean: number;
    std: number;
    max: number;
    /** Nodes in no list. */
    antihubs: number;
}
export type HubCorrection = 'mutual' | 'snn' | 'localScaling';
export interface Degrees {
    inDegree: Uint32Array;
    outDegree: Uint32Array;
    inStrength: Float64Array;
    outStrength: Float64Array;
}
export interface PagerankOptions {
    /** Default 0.85. */
    damping?: number;
    /** Stop when the L1 change is below n * tolerance (default 1e-6). */
    tolerance?: number;
    /** Default 100; throws if not converged. */
    maxIterations?: number;
    /** Follow links in proportion to their weight (default true). */
    weighted?: boolean;
    /** Teleportation weights (n values, normalised); uniform by default. */
    personalization?: Float64Array;
}
export interface BetweennessOptions {
    /** Weights are lengths (> 0), Dijkstra; default false (each link has length 1). */
    weighted?: boolean;
    /** Divide by (n - 1)(n - 2), as networkx (default true). */
    normalized?: boolean;
    /** Directed graph (default false: the matrix must be symmetric). */
    directed?: boolean;
    /** Number of sampled sources (default: every node, exact). */
    sources?: number;
    /** Seed of the source sample (default 0). */
    seed?: number;
}
/** Guimera-Amaral roles: 1 to 7 (R1 to R7); simple roles: 0 core, 1 connector, 2 peripheral. */
export interface Roles {
    participation: Float64Array;
    withinModuleZ: Float64Array;
    roles: Uint8Array;
    simpleRoles: Uint8Array;
}
export interface Silhouette {
    /** Evaluated nodes, increasing (every node unless sampled). */
    nodes: Uint32Array;
    /** Silhouette of each evaluated node, in [-1, 1]. */
    values: Float64Array;
    /** Mean of the evaluated members of each cluster id (max label + 1 values). */
    clusters: Float64Array;
    clusterSizes: Uint32Array;
    mean: number;
}
export interface Metrics {
    /** round(sqrt(n)) clamped to [5, 15]. */
    defaultK(n: number): number;
    /** Exact k nearest neighbours of n L2-normalised vectors (cosine = dot product). */
    knnGraph(vectors: Float32Array, n: number, dims: number, k?: number, options?: KnnOptions): KnnGraph;
    /** Similarities of `pairs` random pairs (default 20,000, seed 0). */
    similarityCentiles(vectors: Float32Array, n: number, dims: number, options?: {
        pairs?: number;
        seed?: number;
    }): SimilarityDistribution;
    /** kNN pairs above max(floor, centile of the distribution); defaults 99.9 and 0.95. */
    nearDuplicates(knn: KnnGraph | CsrMatrix, distribution: SimilarityDistribution, options?: {
        centile?: number;
        floor?: number;
    }): {
        threshold: number;
        pairs: NearDuplicate[];
    };
    /** k-occurrence of the best k entries of each row (k = 0 or omitted: whole rows). */
    hubness(graph: KnnGraph | CsrMatrix, k?: number): HubnessReport;
    /** Corrects the hubness of a candidate kNN graph (about 3k entries per node), keeping k per node. */
    correctHubs(candidates: KnnGraph | CsrMatrix, k: number, method: HubCorrection): {
        directed: CsrMatrix;
        symmetric: CsrMatrix;
    };
    degrees(graph: CsrMatrix): Degrees;
    pagerank(graph: CsrMatrix, options?: PagerankOptions): {
        scores: Float64Array;
        iterations: number;
    };
    betweenness(graph: CsrMatrix, options?: BetweennessOptions): Float64Array;
    /** k-core numbers of the undirected pattern. */
    coreNumbers(graph: CsrMatrix): Uint32Array;
    articulationPoints(graph: CsrMatrix): Uint32Array;
    /** Bridges as [a, b] with a < b, sorted. */
    bridges(graph: CsrMatrix): [number, number][];
    /** Participation coefficient, within-module z-score and roles for a partition. */
    roles(graph: CsrMatrix, labels: Uint32Array, options?: {
        weighted?: boolean;
    }): Roles;
    /** Cosine silhouette; `sample` evaluates that many seeded nodes only. */
    silhouette(vectors: Float32Array, n: number, dims: number, labels: Uint32Array, options?: {
        sample?: number;
        seed?: number;
    }): Silhouette;
    /** 1 - similarity to the nearest neighbour. */
    isolation(knn: KnnGraph | CsrMatrix): Float32Array;
}
export declare function createMetrics(ctx: MetricsContext): Metrics;
