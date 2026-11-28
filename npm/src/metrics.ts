/**
 * Graph and vector measures of the engine: kNN graphs, similarity distribution, near duplicates,
 * hubness and its corrections, centralities, structure, roles, silhouette and isolation.
 * Definitions, complexity and limits: docs/METRICS.md. C ABI: docs/ABI.md.
 */

import type { CsrMatrix } from './index.js';

interface MetricsExports {
	memory: WebAssembly.Memory;
	sa_alloc(bytes: number): number;
	sa_free(ptr: number, bytes: number): void;
	sa_csr_from_triplets(n: number, rows: number, cols: number, vals: number, m: number): number;
	sa_csr_drop(handle: number): void;
	sa_knn_default_k(n: number): number;
	sa_knn_new(vectors: number, n: number, dims: number, k: number, path: number): number;
	sa_knn_n(handle: number): number;
	sa_knn_k(handle: number): number;
	sa_knn_ids(handle: number): number;
	sa_knn_sims(handle: number): number;
	sa_knn_directed(handle: number): number;
	sa_knn_symmetric(handle: number, mode: number): number;
	sa_knn_drop(handle: number): void;
	sa_similarity_sample(vectors: number, n: number, dims: number, pairs: number, seed: number, outSample: number, outCentiles: number): number;
	sa_similarity_centile_of(sample: number, len: number, sims: number, m: number, out: number): number;
	sa_near_duplicates(knn: number, sample: number, len: number, centile: number, floor: number, outThreshold: number): number;
	sa_isolation(knn: number, out: number): number;
	sa_hubness(csr: number, k: number, outCounts: number, outStats: number): number;
	sa_correct_hubs(csr: number, k: number, method: number, symmetric: number): number;
	sa_degrees(csr: number, inDegree: number, outDegree: number, inStrength: number, outStrength: number): number;
	sa_pagerank(csr: number, damping: number, tolerance: number, maxIterations: number, weighted: number, personalization: number, out: number): number;
	sa_betweenness(csr: number, flags: number, sources: number, seed: number, out: number): number;
	sa_core_numbers(csr: number, out: number): number;
	sa_articulation_points(csr: number, out: number): number;
	sa_bridges(csr: number, out: number): number;
	sa_roles(csr: number, labels: number, weighted: number, outP: number, outZ: number, outRoles: number, outSimple: number): number;
	sa_silhouette(
		vectors: number,
		n: number,
		dims: number,
		labels: number,
		sample: number,
		seed: number,
		outNodes: number,
		outValues: number,
		outClusters: number,
		outSizes: number,
		outMean: number,
	): number;
}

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
	similarityCentiles(vectors: Float32Array, n: number, dims: number, options?: { pairs?: number; seed?: number }): SimilarityDistribution;
	/** kNN pairs above max(floor, centile of the distribution); defaults 99.9 and 0.95. */
	nearDuplicates(
		knn: KnnGraph | CsrMatrix,
		distribution: SimilarityDistribution,
		options?: { centile?: number; floor?: number },
	): { threshold: number; pairs: NearDuplicate[] };
	/** k-occurrence of the best k entries of each row (k = 0 or omitted: whole rows). */
	hubness(graph: KnnGraph | CsrMatrix, k?: number): HubnessReport;
	/** Corrects the hubness of a candidate kNN graph (about 3k entries per node), keeping k per node. */
	correctHubs(candidates: KnnGraph | CsrMatrix, k: number, method: HubCorrection): { directed: CsrMatrix; symmetric: CsrMatrix };
	degrees(graph: CsrMatrix): Degrees;
	pagerank(graph: CsrMatrix, options?: PagerankOptions): { scores: Float64Array; iterations: number };
	betweenness(graph: CsrMatrix, options?: BetweennessOptions): Float64Array;
	/** k-core numbers of the undirected pattern. */
	coreNumbers(graph: CsrMatrix): Uint32Array;
	articulationPoints(graph: CsrMatrix): Uint32Array;
	/** Bridges as [a, b] with a < b, sorted. */
	bridges(graph: CsrMatrix): [number, number][];
	/** Participation coefficient, within-module z-score and roles for a partition. */
	roles(graph: CsrMatrix, labels: Uint32Array, options?: { weighted?: boolean }): Roles;
	/** Cosine silhouette; `sample` evaluates that many seeded nodes only. */
	silhouette(vectors: Float32Array, n: number, dims: number, labels: Uint32Array, options?: { sample?: number; seed?: number }): Silhouette;
	/** 1 - similarity to the nearest neighbour. */
	isolation(knn: KnnGraph | CsrMatrix): Float32Array;
}

type View = Uint8Array | Uint32Array | Float32Array | Float64Array;
type ViewCtor = Uint8ArrayConstructor | Uint32ArrayConstructor | Float32ArrayConstructor | Float64ArrayConstructor;

const directedOf = (g: KnnGraph | CsrMatrix): CsrMatrix => ('directed' in g ? g.directed : g);

export function createMetrics(ctx: MetricsContext): Metrics {
	const x = ctx.exports as unknown as MetricsExports;

	const alloc = (bytes: number): number => {
		const ptr = x.sa_alloc(bytes);
		if (ptr === 0) throw new Error('Engine out of memory');
		return ptr;
	};

	/**
	 * Allocates one buffer per entry (a typed array is copied in, a number is a size in bytes),
	 * runs `f` with the pointers, then frees them.
	 */
	const withBuffers = <R>(buffers: (View | number)[], f: (ptrs: number[]) => R): R => {
		const sizes = buffers.map((b) => (typeof b === 'number' ? b : b.byteLength));
		const ptrs: number[] = [];
		try {
			for (const [i, b] of buffers.entries()) {
				const ptr = alloc(sizes[i]!);
				ptrs.push(ptr);
				if (typeof b !== 'number') {
					new Uint8Array(x.memory.buffer, ptr, b.byteLength).set(new Uint8Array(b.buffer, b.byteOffset, b.byteLength));
				}
			}
			return f(ptrs);
		} finally {
			ptrs.forEach((ptr, i) => x.sa_free(ptr, sizes[i]!));
		}
	};

	/** Copy of `len` values at `ptr` (views are made after the call: memory may have grown). */
	const read = <C extends ViewCtor>(ctor: C, ptr: number, len: number): InstanceType<C> =>
		new ctor(x.memory.buffer, ptr, len).slice() as InstanceType<C>;

	const check = (ok: number): void => {
		if (ok === 0) throw new Error(ctx.lastError());
	};
	const checkCount = (count: number): number => {
		if (count < 0) throw new Error(ctx.lastError());
		return count;
	};

	/** Moves a matrix into the engine, runs `f` with its handle, then drops it. */
	const withCsr = <R>(m: CsrMatrix, f: (handle: number) => R): R => {
		const rows = new Uint32Array(m.targets.length);
		for (let i = 0; i < m.n; i++) rows.fill(i, m.offsets[i]!, m.offsets[i + 1]!);
		const handle = withBuffers([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r!, c!, v!, rows.length));
		if (handle === 0) throw new Error(ctx.lastError());
		try {
			return f(handle);
		} finally {
			x.sa_csr_drop(handle);
		}
	};

	const checkVectors = (vectors: Float32Array, n: number, dims: number): void => {
		if (vectors.length !== n * dims) throw new Error(`vectors: expected ${n * dims} values, found ${vectors.length}`);
	};

	const defaultK = (n: number): number => x.sa_knn_default_k(n >>> 0);

	const knnGraph: Metrics['knnGraph'] = (vectors, n, dims, k, options = {}) => {
		checkVectors(vectors, n, dims);
		const kk = k ?? defaultK(n);
		const handle = withBuffers([vectors], ([v]) => x.sa_knn_new(v!, n, dims, kk, options.portable ? 1 : 0));
		if (handle === 0) throw new Error(ctx.lastError());
		try {
			const kEff = x.sa_knn_k(handle);
			return {
				n,
				k: kEff,
				neighbours: read(Uint32Array, x.sa_knn_ids(handle), n * kEff),
				similarities: read(Float32Array, x.sa_knn_sims(handle), n * kEff),
				directed: ctx.take(x.sa_knn_directed(handle)),
				symmetric: ctx.take(x.sa_knn_symmetric(handle, options.symmetrize === 'mutual' ? 1 : 0)),
			};
		} finally {
			x.sa_knn_drop(handle);
		}
	};

	const centilesOf = (sample: Float32Array, sims: Float32Array): Float64Array =>
		withBuffers([sample, sims, sims.length * 8], ([s, q, o]) => {
			check(x.sa_similarity_centile_of(s!, sample.length, q!, sims.length, o!));
			return read(Float64Array, o!, sims.length);
		});

	const similarityCentiles: Metrics['similarityCentiles'] = (vectors, n, dims, options = {}) => {
		checkVectors(vectors, n, dims);
		const pairs = options.pairs ?? 20_000;
		const { sample, centiles } = withBuffers([vectors, pairs * 4, 101 * 8], ([v, s, c]) => {
			const len = checkCount(x.sa_similarity_sample(v!, n, dims, pairs, (options.seed ?? 0) >>> 0, s!, c!));
			return { sample: read(Float32Array, s!, len), centiles: read(Float64Array, c!, 101) };
		});
		return {
			sample,
			exhaustive: (n * (n - 1)) / 2 <= pairs,
			centiles,
			centileOf: (s) => centilesOf(sample, Float32Array.of(s))[0]!,
			centilesOf: (sims) => centilesOf(sample, sims),
		};
	};

	const nearDuplicates: Metrics['nearDuplicates'] = (knn, distribution, options = {}) => {
		const g = directedOf(knn);
		const { threshold, m } = withCsr(g, (h) =>
			withBuffers([distribution.sample, 4], ([s, t]) => {
				const handle = x.sa_near_duplicates(h, s!, distribution.sample.length, options.centile ?? 99.9, options.floor ?? 0.95, t!);
				const threshold = read(Float32Array, t!, 1)[0]!;
				return { threshold, m: ctx.take(handle) };
			}),
		);
		const pairs: NearDuplicate[] = [];
		for (let a = 0; a < m.n; a++) {
			for (let p = m.offsets[a]!; p < m.offsets[a + 1]!; p++) pairs.push({ a, b: m.targets[p]!, similarity: m.weights[p]! });
		}
		pairs.sort((p, q) => q.similarity - p.similarity || p.a - q.a || p.b - q.b);
		return { threshold, pairs };
	};

	const hubness: Metrics['hubness'] = (graph, k = 0) => {
		const g = directedOf(graph);
		return withCsr(g, (h) =>
			withBuffers([g.n * 4, 5 * 8], ([c, s]) => {
				check(x.sa_hubness(h, k, c!, s!));
				const stats = read(Float64Array, s!, 5);
				return { counts: read(Uint32Array, c!, g.n), skewness: stats[0]!, mean: stats[1]!, std: stats[2]!, max: stats[3]!, antihubs: stats[4]! };
			}),
		);
	};

	const correctHubs: Metrics['correctHubs'] = (candidates, k, method) => {
		const code = { mutual: 0, snn: 1, localScaling: 2 }[method];
		if (code === undefined) throw new Error(`unknown hubness correction ${String(method)}`);
		return withCsr(directedOf(candidates), (h) => ({
			directed: ctx.take(x.sa_correct_hubs(h, k, code, 0)),
			symmetric: ctx.take(x.sa_correct_hubs(h, k, code, 1)),
		}));
	};

	const degrees: Metrics['degrees'] = (graph) =>
		withCsr(graph, (h) =>
			withBuffers([graph.n * 4, graph.n * 4, graph.n * 8, graph.n * 8], ([a, b, c, d]) => {
				check(x.sa_degrees(h, a!, b!, c!, d!));
				return {
					inDegree: read(Uint32Array, a!, graph.n),
					outDegree: read(Uint32Array, b!, graph.n),
					inStrength: read(Float64Array, c!, graph.n),
					outStrength: read(Float64Array, d!, graph.n),
				};
			}),
		);

	const pagerank: Metrics['pagerank'] = (graph, options = {}) => {
		const p = options.personalization;
		if (p && p.length !== graph.n) throw new Error(`personalization: expected ${graph.n} values, found ${p.length}`);
		return withCsr(graph, (h) =>
			withBuffers([graph.n * 8, ...(p ? [p] : [])], ([out, pers]) => {
				const iterations = checkCount(
					x.sa_pagerank(h, options.damping ?? 0.85, options.tolerance ?? 1e-6, options.maxIterations ?? 100, options.weighted === false ? 0 : 1, pers ?? 0, out!),
				);
				return { scores: read(Float64Array, out!, graph.n), iterations };
			}),
		);
	};

	const betweenness: Metrics['betweenness'] = (graph, options = {}) => {
		const flags = (options.weighted ? 1 : 0) | (options.normalized === false ? 0 : 2) | (options.directed ? 4 : 0);
		return withCsr(graph, (h) =>
			withBuffers([graph.n * 8], ([out]) => {
				check(x.sa_betweenness(h, flags, options.sources ?? 0, (options.seed ?? 0) >>> 0, out!));
				return read(Float64Array, out!, graph.n);
			}),
		);
	};

	const coreNumbers: Metrics['coreNumbers'] = (graph) =>
		withCsr(graph, (h) =>
			withBuffers([graph.n * 4], ([out]) => {
				check(x.sa_core_numbers(h, out!));
				return read(Uint32Array, out!, graph.n);
			}),
		);

	const articulationPoints: Metrics['articulationPoints'] = (graph) =>
		withCsr(graph, (h) =>
			withBuffers([graph.n * 4], ([out]) => read(Uint32Array, out!, checkCount(x.sa_articulation_points(h, out!)))),
		);

	const bridges: Metrics['bridges'] = (graph) =>
		withCsr(graph, (h) =>
			withBuffers([Math.max(1, graph.n - 1) * 8], ([out]) => {
				const flat = read(Uint32Array, out!, 2 * checkCount(x.sa_bridges(h, out!)));
				const pairs: [number, number][] = [];
				for (let i = 0; i < flat.length; i += 2) pairs.push([flat[i]!, flat[i + 1]!]);
				return pairs;
			}),
		);

	const roles: Metrics['roles'] = (graph, labels, options = {}) => {
		if (labels.length !== graph.n) throw new Error(`labels: expected ${graph.n} values, found ${labels.length}`);
		const n = graph.n;
		return withCsr(graph, (h) =>
			withBuffers([labels, n * 8, n * 8, n, n], ([l, p, z, r, s]) => {
				check(x.sa_roles(h, l!, options.weighted ? 1 : 0, p!, z!, r!, s!));
				return {
					participation: read(Float64Array, p!, n),
					withinModuleZ: read(Float64Array, z!, n),
					roles: read(Uint8Array, r!, n),
					simpleRoles: read(Uint8Array, s!, n),
				};
			}),
		);
	};

	const silhouette: Metrics['silhouette'] = (vectors, n, dims, labels, options = {}) => {
		checkVectors(vectors, n, dims);
		if (labels.length !== n) throw new Error(`labels: expected ${n} values, found ${labels.length}`);
		let c = 0;
		for (const l of labels) c = Math.max(c, l + 1);
		return withBuffers([vectors, labels, n * 4, n * 8, c * 8, c * 4, 8], ([v, l, nodes, values, clusters, sizes, mean]) => {
			const m = checkCount(x.sa_silhouette(v!, n, dims, l!, options.sample ?? 0, (options.seed ?? 0) >>> 0, nodes!, values!, clusters!, sizes!, mean!));
			return {
				nodes: read(Uint32Array, nodes!, m),
				values: read(Float64Array, values!, m),
				clusters: read(Float64Array, clusters!, c),
				clusterSizes: read(Uint32Array, sizes!, c),
				mean: read(Float64Array, mean!, 1)[0]!,
			};
		});
	};

	const isolation: Metrics['isolation'] = (knn) => {
		const g = directedOf(knn);
		return withCsr(g, (h) =>
			withBuffers([g.n * 4], ([out]) => {
				check(x.sa_isolation(h, out!));
				return read(Float32Array, out!, g.n);
			}),
		);
	};

	return {
		defaultK,
		knnGraph,
		similarityCentiles,
		nearDuplicates,
		hubness,
		correctHubs,
		degrees,
		pagerank,
		betweenness,
		coreNumbers,
		articulationPoints,
		bridges,
		roles,
		silhouette,
		isolation,
	};
}
