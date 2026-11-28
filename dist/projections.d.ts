/**
 * Maps of note vectors: principal components, t-SNE, UMAP and PaCMAP, Procrustes alignment,
 * out-of-sample placement and quality measures. Definitions: docs/PROJECTIONS.md and
 * docs/METRICS.md. C ABI: docs/ABI.md.
 *
 * Embeddings are row-major `Float32Array`s of `n * outDims` values. Every result is the same,
 * bit for bit, for the same input and seed (natively too).
 */
import type { CsrMatrix } from './index.js';
import type { KnnGraph } from './metrics.js';
export interface ProjectionExports {
    memory: WebAssembly.Memory;
    sa_alloc(bytes: number): number;
    sa_free(ptr: number, bytes: number): void;
    sa_csr_from_triplets(n: number, rows: number, cols: number, vals: number, m: number): number;
    sa_csr_drop(handle: number): void;
    sa_pca(vectors: number, n: number, dims: number, outDims: number, seed: number, out: number): number;
    sa_tsne(knn: number, params: number, init: number, out: number): number;
    sa_umap(knn: number, params: number, init: number, out: number): number;
    sa_pacmap(vectors: number, n: number, dims: number, params: number, init: number, out: number): number;
    sa_procrustes(reference: number, moving: number, n: number, outDims: number, weights: number, out: number): number;
    sa_projection_quality(vectors: number, n: number, dims: number, embedding: number, outDims: number, k: number, sample: number, seed: number, out: number): number;
    sa_place_among(knn: number, outDims: number, positions: number, placed: number, seed: number, out: number): number;
}
interface Common {
    /** 2 (default) or 3; 1 is allowed. */
    outDims?: number;
    seed?: number;
    /** Starting positions (`n * outDims`), for example `pca(...)`, or a previous map with `warmStart`. */
    init?: Float32Array;
    /** Continue from `init`: no rescaling and a shorter, gentler optimisation. */
    warmStart?: boolean;
}
export interface TsneOptions extends Common {
    /** Default clamp(k / 3, 2, 30) for k neighbours per row. */
    perplexity?: number;
    /** Default 750 (400 for a warm start), exaggeration included. */
    iterations?: number;
    /** Default 12. */
    earlyExaggeration?: number;
    /** Default 250 (0 for a warm start). */
    exaggerationIterations?: number;
    /** Default max(n / 12 / 4, 50). */
    learningRate?: number;
    /** Barnes-Hut angle, default 0.5 (0: exact). */
    theta?: number;
}
export interface UmapOptions extends Common {
    /** Default 0.1. */
    minDist?: number;
    /** Default 1. */
    spread?: number;
    /** Default 500 up to 10,000 nodes, else 200; 150 for a warm start. */
    epochs?: number;
    /** Default 5. */
    negativeSampleRate?: number;
    /** Default 1 (0.25 for a warm start). */
    learningRate?: number;
    /** Weight of the negative samples, default 1. */
    repulsion?: number;
}
export interface PacmapOptions extends Common {
    /** Near pairs per point, default 10. */
    nNeighbors?: number;
    /** Default 0.5. */
    mnRatio?: number;
    /** Default 2. */
    fpRatio?: number;
    /** Default 450 (phases of 100, 100, 250; a warm start runs the last). */
    iterations?: number;
    /** Adam learning rate, default 1 (0.1 for a warm start). */
    learningRate?: number;
}
export interface ProjectionQuality {
    /** Map neighbours that are true neighbours (1 is best). */
    trustworthiness: number;
    /** True neighbours that stay neighbours on the map (1 is best). */
    continuity: number;
    /** Mean share of the k nearest neighbours kept on the map. */
    knnPreservation: number;
    /** Points evaluated. */
    evaluated: number;
}
export interface ProjectionApi {
    /** Scores on the first `outDims` principal components (largest variance first). */
    pca(vectors: Float32Array, n: number, dims: number, outDims?: number, seed?: number): Float32Array;
    /** t-SNE from a kNN graph (`knnGraph`, or its `directed` matrix). */
    tsne(knn: KnnGraph | CsrMatrix, options?: TsneOptions): Float32Array;
    /** UMAP from a kNN graph. */
    umap(knn: KnnGraph | CsrMatrix, options?: UmapOptions): Float32Array;
    /** PaCMAP of L2-normalised vectors (principal components as start by default). */
    pacmap(vectors: Float32Array, n: number, dims: number, options?: PacmapOptions): Float32Array;
    /** `moving` rotated (or reflected), scaled and shifted onto `reference`. */
    procrustes(reference: Float32Array, moving: Float32Array, n: number, outDims: number, weights?: Float32Array): Float32Array;
    /** Trustworthiness, continuity and k-NN preservation (k default 10; `sample` points, default all). */
    projectionQuality(vectors: Float32Array, n: number, dims: number, embedding: Float32Array, outDims: number, options?: {
        k?: number;
        sample?: number;
        seed?: number;
    }): ProjectionQuality;
    /** Places the nodes with `placed[i] === 0` among their placed kNN neighbours. */
    placeAmong(knn: KnnGraph | CsrMatrix, outDims: number, positions: Float32Array, placed: Uint8Array, seed?: number): Float32Array;
}
export declare function projectionApi(x: ProjectionExports, lastError: () => string): ProjectionApi;
export {};
