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
	defaultLeidenOptions(): Required<LeidenOptions> & { runs: number };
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
	connectedComponents(m: CsrMatrix): { count: number; labels: Uint32Array };
	mergeSmallClusters(m: CsrMatrix, membership: ArrayLike<number>, minSize: number): { count: number; labels: Uint32Array };
}

type Typed = Uint32Array | Float32Array | Float64Array | Uint8Array;
const PARAMS = 7;

export function communityApi(x: CommunityExports): CommunityApi {
	const lastError = (): string =>
		new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.sa_last_error_ptr(), x.sa_last_error_len()).slice());

	/** Runs `f` with engine copies of `arrays` (0 for null), then frees them. */
	const withInputs = <R>(arrays: (Typed | null)[], f: (ptrs: number[]) => R): R => {
		const ptrs: number[] = [];
		try {
			for (const a of arrays) {
				if (a === null) {
					ptrs.push(0);
					continue;
				}
				const ptr = x.sa_alloc(a.byteLength);
				if (ptr === 0) throw new Error('Engine out of memory');
				ptrs.push(ptr);
				new Uint8Array(x.memory.buffer, ptr, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
			}
			return f(ptrs);
		} finally {
			ptrs.forEach((ptr, i) => {
				if (ptr !== 0) x.sa_free(ptr, arrays[i]!.byteLength);
			});
		}
	};

	/** Runs `f` with an output buffer of `bytes` bytes, then frees it. */
	const withOutput = <R>(bytes: number, f: (ptr: number) => R): R => {
		const ptr = x.sa_alloc(bytes);
		if (ptr === 0) throw new Error('Engine out of memory');
		try {
			return f(ptr);
		} finally {
			x.sa_free(ptr, bytes);
		}
	};

	/** Runs `f` with a CSR handle holding `m`, then drops it. */
	const withMatrix = <R>(m: CsrMatrix, f: (handle: number) => R): R => {
		const rows = new Uint32Array(m.targets.length);
		for (let i = 0; i < m.n; i++) rows.fill(i, m.offsets[i]!, m.offsets[i + 1]!);
		const handle = withInputs([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r!, c!, v!, rows.length));
		if (handle === 0) throw new Error(lastError());
		try {
			return f(handle);
		} finally {
			x.sa_csr_drop(handle);
		}
	};

	const defaultLeidenOptions = (): Required<LeidenOptions> & { runs: number } =>
		withOutput(PARAMS * 8, (ptr) => {
			x.sa_leiden_default_params(ptr);
			const v = new Float64Array(x.memory.buffer, ptr, PARAMS);
			return {
				objective: v[0] === 1 ? 'cpm' : 'modularity',
				resolution: v[1]!,
				theta: v[2]!,
				maxIterations: v[3]!,
				seed: v[4]!,
				minSize: v[5]!,
				runs: v[6]!,
			};
		});

	const params = (o: ConsensusOptions): Float64Array => {
		const d = defaultLeidenOptions();
		return Float64Array.of(
			(o.objective ?? d.objective) === 'cpm' ? 1 : 0,
			o.resolution ?? d.resolution,
			o.theta ?? d.theta,
			o.maxIterations ?? d.maxIterations,
			(o.seed ?? d.seed) >>> 0,
			o.minSize ?? d.minSize,
			o.runs ?? d.runs,
		);
	};

	const u32 = (ptr: number, len: number): Uint32Array =>
		ptr === 0 || len === 0 ? new Uint32Array(0) : new Uint32Array(x.memory.buffer, ptr, len).slice();
	const f64 = (ptr: number, len: number): Float64Array =>
		ptr === 0 || len === 0 ? new Float64Array(0) : new Float64Array(x.memory.buffer, ptr, len).slice();

	/** Copies every level of a partition handle out of the engine and drops it. */
	const takeLevels = (h: number): HierarchyLevel[] => {
		if (h === 0) throw new Error(lastError());
		try {
			return Array.from({ length: x.sa_parts_levels(h) }, (_, l) => {
				const n = x.sa_parts_n(h, l);
				const k = x.sa_parts_clusters(h, l);
				const it = x.sa_parts_iterations(h, l) >>> 0;
				return {
					membership: u32(x.sa_parts_membership(h, l), n),
					clusterCount: k,
					quality: x.sa_parts_quality(h, l),
					resolution: x.sa_parts_resolution(h, l),
					iterations: it & 0x7fffffff,
					stable: it >= 0x80000000,
					clusterStability: f64(x.sa_parts_cluster_stability(h, l), k),
					nodeStability: f64(x.sa_parts_node_stability(h, l), n),
					parent: u32(x.sa_parts_parent(h, l), k),
					parentOverlap: f64(x.sa_parts_parent_overlap(h, l), k),
				};
			});
		} finally {
			x.sa_parts_drop(h);
		}
	};

	const labels = (m: ArrayLike<number>): Uint32Array => (m instanceof Uint32Array ? m : Uint32Array.from(m));

	const measure = (m: CsrMatrix, membership: ArrayLike<number>, f: (h: number, p: number, n: number) => number): number => {
		const a = labels(membership);
		const q = withMatrix(m, (h) => withInputs([a], ([p]) => f(h, p!, a.length)));
		if (Number.isNaN(q)) throw new Error(lastError());
		return q;
	};

	const sameLength = (a: ArrayLike<number>, b: ArrayLike<number>): void => {
		if (a.length !== b.length) throw new Error('partitions must have the same length');
	};

	return {
		defaultLeidenOptions,
		leiden(m, options = {}) {
			const initial = options.initialMembership === undefined ? null : labels(options.initialMembership);
			const fixed = options.fixed === undefined ? null : Uint8Array.from(options.fixed, (b) => (b ? 1 : 0));
			const { clusterStability: _s, nodeStability: _n, parent: _p, parentOverlap: _o, ...level } = takeLevels(
				withMatrix(m, (h) =>
					withInputs([params(options), initial, fixed], ([p, i, f]) =>
						x.sa_leiden(h, p!, i!, initial?.length ?? 0, f!, fixed?.length ?? 0),
					),
				),
			)[0]!;
			return level;
		},
		consensus(m, options = {}) {
			const { parent: _p, parentOverlap: _o, ...level } = takeLevels(
				withMatrix(m, (h) => withInputs([params(options)], ([p]) => x.sa_consensus(h, p!))),
			)[0]!;
			return level;
		},
		hierarchy(m, resolutions, options = {}) {
			const r = Float64Array.from(resolutions);
			return takeLevels(withMatrix(m, (h) => withInputs([params(options), r], ([p, rs]) => x.sa_hierarchy(h, p!, rs!, r.length))));
		},
		modularity: (m, membership, resolution = 1) => measure(m, membership, (h, p, n) => x.sa_modularity(h, p, n, resolution)),
		cpmQuality: (m, membership, resolution) => measure(m, membership, (h, p, n) => x.sa_cpm_quality(h, p, n, resolution)),
		conductance(m, membership) {
			const a = labels(membership);
			return withMatrix(m, (h) =>
				withInputs([a], ([p]) =>
					withOutput(Math.max(1, a.length) * 8, (out) => {
						const k = x.sa_conductance(h, p!, a.length, out);
						if (k < 0) throw new Error(lastError());
						return f64(out, k);
					}),
				),
			);
		},
		ari(a, b) {
			sameLength(a, b);
			const [la, lb] = [labels(a), labels(b)];
			return withInputs([la, lb], ([pa, pb]) => x.sa_ari(pa!, pb!, la.length));
		},
		ami(a, b, normalization = 'arithmetic') {
			sameLength(a, b);
			const [la, lb] = [labels(a), labels(b)];
			const v = withInputs([la, lb], ([pa, pb]) => x.sa_ami(pa!, pb!, la.length, normalization === 'max' ? 1 : 0));
			if (Number.isNaN(v)) throw new Error(lastError());
			return v;
		},
		connectedComponents(m) {
			return withMatrix(m, (h) =>
				withOutput(Math.max(1, m.n) * 4, (out) => {
					const count = x.sa_connected_components(h, out);
					if (count < 0) throw new Error(lastError());
					return { count, labels: u32(out, m.n) };
				}),
			);
		},
		mergeSmallClusters(m, membership, minSize) {
			const a = labels(membership);
			return withMatrix(m, (h) =>
				withInputs([a], ([p]) =>
					withOutput(Math.max(1, a.length) * 4, (out) => {
						const count = x.sa_merge_small_clusters(h, p!, a.length, minSize >>> 0, out);
						if (count < 0) throw new Error(lastError());
						return { count, labels: u32(out, a.length) };
					}),
				),
			);
		},
	};
}
