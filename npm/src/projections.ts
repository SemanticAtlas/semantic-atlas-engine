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
	projectionQuality(
		vectors: Float32Array,
		n: number,
		dims: number,
		embedding: Float32Array,
		outDims: number,
		options?: { k?: number; sample?: number; seed?: number },
	): ProjectionQuality;
	/** Places the nodes with `placed[i] === 0` among their placed kNN neighbours. */
	placeAmong(knn: KnnGraph | CsrMatrix, outDims: number, positions: Float32Array, placed: Uint8Array, seed?: number): Float32Array;
}

type View = Uint8Array | Uint32Array | Float32Array | Float64Array;

const directedOf = (g: KnnGraph | CsrMatrix): CsrMatrix => ('directed' in g ? g.directed : g);
const nan = (v: number | undefined): number => (v === undefined ? Number.NaN : v);
const flag = (b: boolean | undefined): number => (b ? 1 : 0);

export function projectionApi(x: ProjectionExports, lastError: () => string): ProjectionApi {
	const alloc = (bytes: number): number => {
		const ptr = x.sa_alloc(bytes);
		if (ptr === 0) throw new Error('Engine out of memory');
		return ptr;
	};

	/** Buffers in (typed arrays), sizes out (numbers), or absent (null pointer). */
	const withBuffers = <R>(buffers: (View | number | undefined)[], f: (ptrs: number[]) => R): R => {
		const sizes = buffers.map((b) => (b === undefined ? 0 : typeof b === 'number' ? b : b.byteLength));
		const ptrs: number[] = [];
		try {
			for (const [i, b] of buffers.entries()) {
				if (b === undefined) {
					ptrs.push(0);
					continue;
				}
				const ptr = alloc(Math.max(sizes[i]!, 8));
				ptrs.push(ptr);
				if (typeof b !== 'number') new Uint8Array(x.memory.buffer, ptr, b.byteLength).set(new Uint8Array(b.buffer, b.byteOffset, b.byteLength));
			}
			return f(ptrs);
		} finally {
			ptrs.forEach((ptr, i) => {
				if (ptr !== 0) x.sa_free(ptr, Math.max(sizes[i]!, 8));
			});
		}
	};

	const check = (ok: number): void => {
		if (ok === 0) throw new Error(lastError());
	};
	const readF32 = (ptr: number, len: number): Float32Array => new Float32Array(x.memory.buffer, ptr, len).slice();

	const withCsr = <R>(m: CsrMatrix, f: (handle: number) => R): R => {
		const rows = new Uint32Array(m.targets.length);
		for (let i = 0; i < m.n; i++) rows.fill(i, m.offsets[i]!, m.offsets[i + 1]!);
		const handle = withBuffers([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r!, c!, v!, rows.length));
		if (handle === 0) throw new Error(lastError());
		try {
			return f(handle);
		} finally {
			x.sa_csr_drop(handle);
		}
	};

	const checkInit = (init: Float32Array | undefined, n: number, outDims: number): void => {
		if (init && init.length !== n * outDims) throw new Error(`init: expected ${n * outDims} values, found ${init.length}`);
	};

	const fromGraph = (
		knn: KnnGraph | CsrMatrix,
		outDims: number,
		init: Float32Array | undefined,
		params: number[],
		call: (h: number, p: number, i: number, o: number) => number,
	): Float32Array => {
		const g = directedOf(knn);
		checkInit(init, g.n, outDims);
		return withCsr(g, (h) =>
			withBuffers([Float64Array.from(params), init, g.n * outDims * 4], ([p, i, o]) => {
				check(call(h, p!, i!, o!));
				return readF32(o!, g.n * outDims);
			}),
		);
	};

	return {
		pca(vectors, n, dims, outDims = 2, seed = 0) {
			return withBuffers([vectors, n * outDims * 4], ([v, o]) => {
				check(x.sa_pca(v!, n, dims, outDims, seed >>> 0, o!));
				return readF32(o!, n * outDims);
			});
		},
		tsne(knn, o = {}) {
			const outDims = o.outDims ?? 2;
			const params = [outDims, nan(o.perplexity), nan(o.iterations), nan(o.earlyExaggeration), nan(o.exaggerationIterations), nan(o.learningRate), nan(o.theta), (o.seed ?? 0) >>> 0, flag(o.warmStart), 0];
			return fromGraph(knn, outDims, o.init, params, (h, p, i, out) => x.sa_tsne(h, p, i, out));
		},
		umap(knn, o = {}) {
			const outDims = o.outDims ?? 2;
			const params = [outDims, nan(o.minDist), nan(o.spread), nan(o.epochs), nan(o.negativeSampleRate), nan(o.learningRate), nan(o.repulsion), (o.seed ?? 0) >>> 0, flag(o.warmStart), 0];
			return fromGraph(knn, outDims, o.init, params, (h, p, i, out) => x.sa_umap(h, p, i, out));
		},
		pacmap(vectors, n, dims, o = {}) {
			const outDims = o.outDims ?? 2;
			checkInit(o.init, n, outDims);
			const params = [outDims, nan(o.nNeighbors), nan(o.mnRatio), nan(o.fpRatio), nan(o.iterations), nan(o.learningRate), (o.seed ?? 0) >>> 0, flag(o.warmStart), 0, 0];
			return withBuffers([vectors, Float64Array.from(params), o.init, n * outDims * 4], ([v, p, i, out]) => {
				check(x.sa_pacmap(v!, n, dims, p!, i!, out!));
				return readF32(out!, n * outDims);
			});
		},
		procrustes(reference, moving, n, outDims, weights) {
			return withBuffers([reference, moving, weights, n * outDims * 4], ([a, b, w, out]) => {
				check(x.sa_procrustes(a!, b!, n, outDims, w!, out!));
				return readF32(out!, n * outDims);
			});
		},
		projectionQuality(vectors, n, dims, embedding, outDims, o = {}) {
			return withBuffers([vectors, embedding, 32], ([v, y, out]) => {
				check(x.sa_projection_quality(v!, n, dims, y!, outDims, o.k ?? 10, o.sample ?? 0, (o.seed ?? 0) >>> 0, out!));
				const r = new Float64Array(x.memory.buffer, out!, 4);
				return { trustworthiness: r[0]!, continuity: r[1]!, knnPreservation: r[2]!, evaluated: r[3]! };
			});
		},
		placeAmong(knn, outDims, positions, placed, seed = 0) {
			const g = directedOf(knn);
			return withCsr(g, (h) =>
				withBuffers([positions, placed, g.n * outDims * 4], ([pos, pl, out]) => {
					check(x.sa_place_among(h, outDims, pos!, pl!, seed >>> 0, out!));
					return readF32(out!, g.n * outDims);
				}),
			);
		},
	};
}
