/**
 * TypeScript loader of the Semantic Atlas engine (WebAssembly, plain C ABI).
 *
 * The caller provides the module bytes: nothing is fetched, so it works offline, in Web Workers,
 * under a strict CSP (`'wasm-unsafe-eval'`) and in mobile WebViews.
 */

import { createMetrics, type Metrics } from './metrics.js';

export type * from './metrics.js';
import { communityApi, type CommunityApi, type CommunityExports } from './communities.js';

export type * from './communities.js';
import { projectionApi, type ProjectionApi, type ProjectionExports } from './projections.js';

export type * from './projections.js';

const ABI_VERSION = 1;

export interface CsrMatrix {
	/** Number of rows (nodes). */
	n: number;
	/** Row i spans targets[offsets[i] .. offsets[i + 1]). */
	offsets: Uint32Array;
	targets: Uint32Array;
	weights: Float32Array;
}

interface Exports {
	memory: WebAssembly.Memory;
	sa_abi_version(): number;
	sa_alloc(bytes: number): number;
	sa_free(ptr: number, bytes: number): void;
	sa_last_error_ptr(): number;
	sa_last_error_len(): number;
	sa_csr_from_triplets(n: number, rows: number, cols: number, vals: number, m: number): number;
	sa_csr_transpose(handle: number): number;
	sa_csr_symmetrize(handle: number): number;
	sa_csr_n(handle: number): number;
	sa_csr_nnz(handle: number): number;
	sa_csr_offsets(handle: number): number;
	sa_csr_targets(handle: number): number;
	sa_csr_weights(handle: number): number;
	sa_csr_drop(handle: number): void;
	sa_rng_fill(seed: number, out: number, len: number): void;
	sa_sim_default_params(out: number): void;
	sa_sim_new(csr: number, params: number, seed: number): number;
	sa_sim_set_params(handle: number, params: number): number;
	sa_sim_step(handle: number, ticks: number): number;
	sa_sim_alpha(handle: number): number;
	sa_sim_energy(handle: number): number;
	sa_sim_n(handle: number): number;
	sa_sim_x(handle: number): number;
	sa_sim_y(handle: number): number;
	sa_sim_pin(handle: number, i: number, x: number, y: number): number;
	sa_sim_unpin(handle: number, i: number): number;
	sa_sim_reheat(handle: number, alpha: number): void;
	sa_sim_drop(handle: number): void;
	sa_sim_new_weighted(csr: number, params: number, seed: number): number;
	sa_sim_set_positions(handle: number, x: number, y: number, n: number): number;
	sa_sim_set_groups(handle: number, groups: number, n: number): number;
	sa_sim_set_anchors(handle: number, x: number, y: number, n: number): number;
	sa_sim_set_extra(handle: number, cohesion: number, anchor: number, collide: number): number;
	sa_sim_default_params3(out: number): void;
	sa_sim_new3(csr: number, params: number, seed: number): number;
	sa_sim_new3_weighted(csr: number, params: number, seed: number): number;
	sa_sim_dims(handle: number): number;
	sa_sim_z(handle: number): number;
	sa_sim_pin3(handle: number, i: number, x: number, y: number, z: number): number;
	sa_sim_set_positions3(handle: number, x: number, y: number, z: number, n: number): number;
	sa_sim_set_anchors3(handle: number, x: number, y: number, z: number, n: number): number;
}

/** Parameters of the force simulation (see the engine's `physics` module). */
export interface ForceParams {
	/** Rest length of a link. */
	linkDistance: number;
	/** Multiplier of the default link strength 1 / min(degree). */
	linkStrength: number;
	/** Many-body strength: negative repels. */
	charge: number;
	/** Barnes-Hut accuracy; 0 computes every pair exactly. */
	theta: number;
	/** Pull towards the origin. */
	center: number;
	/** Share of the velocity lost at each tick. */
	velocityDecay: number;
	/** Temperature below which the simulation is stable. */
	alphaMin: number;
	/** Ticks to cool from 1 to alphaMin. */
	coolingTicks: number;
	/** Distances below this value are clamped in the many-body force. */
	distanceMin: number;
}

const PARAM_KEYS: readonly (keyof ForceParams)[] = [
	'linkDistance',
	'linkStrength',
	'charge',
	'theta',
	'center',
	'velocityDecay',
	'alphaMin',
	'coolingTicks',
	'distanceMin',
];

/** A running force simulation, owned by the engine until `dispose()`. */
export interface Simulation {
	readonly n: number;
	/** 2 or 3. */
	readonly dims: 2 | 3;
	/** Runs up to `ticks` ticks (fewer once stable); returns the temperature. */
	step(ticks: number): number;
	alpha(): number;
	isStable(): boolean;
	kineticEnergy(): number;
	/** Copy of the positions (`z` in 3D only). */
	positions(): { x: Float32Array; y: Float32Array; z?: Float32Array };
	/** Copies the positions into `x`, `y` and, in 3D, `z` (length n), without allocating. */
	positionsInto(x: Float32Array, y: Float32Array, z?: Float32Array): void;
	/** Fixes node `i`; in 3D, without `z` the node keeps its third coordinate. */
	pin(i: number, x: number, y: number, z?: number): void;
	unpin(i: number): void;
	reheat(alpha: number): void;
	setParams(params: Partial<ForceParams>): void;
	params(): ForceParams;
	/** Moves every node (length n each), for example to a projection; in 3D without `z` the third coordinates are kept. */
	setPositions(x: Float32Array, y: Float32Array, z?: Float32Array): void;
	/** Group of each node, for the cohesion force. */
	setGroups(groups: Uint32Array): void;
	/** Target of each node, for the anchoring force; in 3D without `z` the targets are in the plane z = 0. */
	setAnchors(x: Float32Array, y: Float32Array, z?: Float32Array): void;
	/** Cohesion 0 to 1 (pull to the group's centre), anchoring 0 to 1 (spring to the target, other forces fading), collision radius. */
	setForces(forces: Partial<ExtraForces>): void;
	forces(): ExtraForces;
	dispose(): void;
}

export interface ExtraForces {
	cohesion: number;
	anchor: number;
	collide: number;
}

export interface SimulationOptions {
	/** Multiply each link's stiffness by its weight (for example a similarity). */
	weighted?: boolean;
	/** 2 (default) or 3 dimensions. In 3D the default parameters use `theta = 0.6`. */
	dims?: 2 | 3;
}

export interface Engine extends Metrics, CommunityApi, ProjectionApi {
	readonly abiVersion: number;
	/** Builds a CSR matrix from (row, column, weight) triplets; duplicates are summed. */
	csrFromTriplets(n: number, rows: Uint32Array, cols: Uint32Array, vals: Float32Array): CsrMatrix;
	transpose(m: CsrMatrix): CsrMatrix;
	/** Undirected version: w(i, j) = w_ij + w_ji, self-loops removed. */
	symmetrize(m: CsrMatrix): CsrMatrix;
	/** First `length` outputs of xoshiro128** seeded with `seed` (low 32 bits). */
	rngSequence(seed: number, length: number): Uint32Array;
	/** Current size of the module's linear memory, in bytes. */
	memoryBytes(): number;
	/** Default parameters; in 3D (`dims = 3`), `theta = 0.6`. */
	defaultForceParams(dims?: 2 | 3): ForceParams;
	/** Starts a force simulation on the links of `m` (use a symmetric matrix). */
	createSimulation(m: CsrMatrix, params?: Partial<ForceParams>, seed?: number, options?: SimulationOptions): Simulation;
}

type TypedArray = Uint32Array | Float32Array;

export async function loadEngine(source: BufferSource | WebAssembly.Module): Promise<Engine> {
	const instance =
		source instanceof WebAssembly.Module
			? await WebAssembly.instantiate(source, {})
			: (await WebAssembly.instantiate(source, {})).instance;
	const x = instance.exports as unknown as Exports;
	const version = x.sa_abi_version();
	if (version !== ABI_VERSION) throw new Error(`Engine ABI version ${version}, expected ${ABI_VERSION}`);

	const lastError = (): string => {
		const bytes = new Uint8Array(x.memory.buffer, x.sa_last_error_ptr(), x.sa_last_error_len());
		return new TextDecoder().decode(bytes.slice());
	};

	/** Copies arrays into engine memory, runs `f` with their pointers, then frees them. */
	const withInputs = <R>(arrays: TypedArray[], f: (ptrs: number[]) => R): R => {
		const ptrs: number[] = [];
		try {
			for (const a of arrays) {
				const ptr = x.sa_alloc(a.byteLength);
				if (ptr === 0) throw new Error('Engine out of memory');
				ptrs.push(ptr);
				// The view is created after the allocation, which may have grown the memory.
				new Uint8Array(x.memory.buffer, ptr, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
			}
			return f(ptrs);
		} finally {
			ptrs.forEach((ptr, i) => x.sa_free(ptr, arrays[i]!.byteLength));
		}
	};

	/** Copies a matrix out of the engine and drops its handle. */
	const take = (handle: number): CsrMatrix => {
		if (handle === 0) throw new Error(lastError());
		try {
			const n = x.sa_csr_n(handle);
			const nnz = x.sa_csr_nnz(handle);
			const buf = x.memory.buffer;
			return {
				n,
				offsets: new Uint32Array(buf, x.sa_csr_offsets(handle), n + 1).slice(),
				targets: new Uint32Array(buf, x.sa_csr_targets(handle), nnz).slice(),
				weights: new Float32Array(buf, x.sa_csr_weights(handle), nnz).slice(),
			};
		} finally {
			x.sa_csr_drop(handle);
		}
	};

	const csrFromTriplets = (n: number, rows: Uint32Array, cols: Uint32Array, vals: Float32Array): CsrMatrix => {
		if (rows.length !== cols.length || rows.length !== vals.length) {
			throw new Error('rows, columns and weights must have the same length');
		}
		return take(withInputs([rows, cols, vals], ([r, c, v]) => x.sa_csr_from_triplets(n, r!, c!, v!, rows.length)));
	};

	/** Moves a matrix into the engine, applies `op`, and returns the result. */
	const apply = (m: CsrMatrix, op: (handle: number) => number): CsrMatrix => {
		const rows = new Uint32Array(m.targets.length);
		for (let i = 0; i < m.n; i++) rows.fill(i, m.offsets[i]!, m.offsets[i + 1]!);
		const handle = withInputs([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r!, c!, v!, rows.length));
		if (handle === 0) throw new Error(lastError());
		try {
			return take(op(handle));
		} finally {
			x.sa_csr_drop(handle);
		}
	};

	const withParams = <R>(params: ForceParams, f: (ptr: number) => R): R => {
		const values = Float32Array.from(PARAM_KEYS.map((k) => params[k]));
		return withInputs([values], ([ptr]) => f(ptr!));
	};

	const defaultForceParams = (dims: 2 | 3 = 2): ForceParams => {
		const bytes = PARAM_KEYS.length * 4;
		const ptr = x.sa_alloc(bytes);
		if (ptr === 0) throw new Error('Engine out of memory');
		try {
			if (dims === 3) x.sa_sim_default_params3(ptr);
			else x.sa_sim_default_params(ptr);
			const v = new Float32Array(x.memory.buffer, ptr, PARAM_KEYS.length);
			// f32 values printed back with 7 significant digits (0.9 rather than 0.8999999761581421).
			return Object.fromEntries(PARAM_KEYS.map((k, i) => [k, Number(v[i]!.toPrecision(7))])) as unknown as ForceParams;
		} finally {
			x.sa_free(ptr, bytes);
		}
	};

	const createSimulation = (m: CsrMatrix, overrides: Partial<ForceParams> = {}, seed = 0, options: SimulationOptions = {}): Simulation => {
		const dims: 2 | 3 = options.dims === 3 ? 3 : 2;
		let current: ForceParams = { ...defaultForceParams(dims), ...overrides };
		const rows = new Uint32Array(m.targets.length);
		for (let i = 0; i < m.n; i++) rows.fill(i, m.offsets[i]!, m.offsets[i + 1]!);
		const csr = withInputs([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r!, c!, v!, rows.length));
		if (csr === 0) throw new Error(lastError());
		let handle: number;
		try {
			handle = withParams(current, (p) => {
				const s = seed >>> 0;
				if (dims === 3) return options.weighted ? x.sa_sim_new3_weighted(csr, p, s) : x.sa_sim_new3(csr, p, s);
				return options.weighted ? x.sa_sim_new_weighted(csr, p, s) : x.sa_sim_new(csr, p, s);
			});
		} finally {
			x.sa_csr_drop(csr);
		}
		if (handle === 0) throw new Error(lastError());
		const n = x.sa_sim_n(handle);
		let disposed = false;
		const live = (): number => {
			if (disposed) throw new Error('Simulation disposed');
			return handle;
		};
		const check = (ok: number): void => {
			if (ok === 0) throw new Error(lastError());
		};
		let extra: ExtraForces = { cohesion: 0, anchor: 0, collide: 0 };
		const pair = (px: Float32Array, py: Float32Array, f: (h: number, a: number, b: number) => number): void => {
			if (px.length !== n || py.length !== n) throw new Error('one value per node is expected');
			check(withInputs([px, py], ([a, b]) => f(live(), a!, b!)));
		};
		const triple = (px: Float32Array, py: Float32Array, pz: Float32Array, f: (h: number, a: number, b: number, c: number) => number): void => {
			if (px.length !== n || py.length !== n || pz.length !== n) throw new Error('one value per node is expected');
			check(withInputs([px, py, pz], ([a, b, c]) => f(live(), a!, b!, c!)));
		};
		return {
			n,
			dims,
			step: (ticks) => x.sa_sim_step(live(), Math.max(0, Math.floor(ticks))),
			alpha: () => x.sa_sim_alpha(live()),
			isStable() {
				return x.sa_sim_alpha(live()) < current.alphaMin;
			},
			kineticEnergy: () => x.sa_sim_energy(live()),
			positions() {
				const h = live();
				const out: { x: Float32Array; y: Float32Array; z?: Float32Array } = {
					x: new Float32Array(x.memory.buffer, x.sa_sim_x(h), n).slice(),
					y: new Float32Array(x.memory.buffer, x.sa_sim_y(h), n).slice(),
				};
				if (dims === 3) out.z = new Float32Array(x.memory.buffer, x.sa_sim_z(h), n).slice();
				return out;
			},
			positionsInto(outX, outY, outZ) {
				const h = live();
				outX.set(new Float32Array(x.memory.buffer, x.sa_sim_x(h), n));
				outY.set(new Float32Array(x.memory.buffer, x.sa_sim_y(h), n));
				if (dims === 3 && outZ) outZ.set(new Float32Array(x.memory.buffer, x.sa_sim_z(h), n));
			},
			pin(i, px, py, pz) {
				check(pz === undefined ? x.sa_sim_pin(live(), i, px, py) : x.sa_sim_pin3(live(), i, px, py, pz));
			},
			unpin: (i) => check(x.sa_sim_unpin(live(), i)),
			reheat: (alpha) => x.sa_sim_reheat(live(), alpha),
			setParams(params) {
				const next = { ...current, ...params };
				check(withParams(next, (p) => x.sa_sim_set_params(live(), p)));
				current = next;
			},
			params: () => ({ ...current }),
			setPositions(px, py, pz) {
				if (pz) triple(px, py, pz, (h, a, b, c) => x.sa_sim_set_positions3(h, a, b, c, n));
				else pair(px, py, (h, a, b) => x.sa_sim_set_positions(h, a, b, n));
			},
			setAnchors(px, py, pz) {
				if (pz) triple(px, py, pz, (h, a, b, c) => x.sa_sim_set_anchors3(h, a, b, c, n));
				else pair(px, py, (h, a, b) => x.sa_sim_set_anchors(h, a, b, n));
			},
			setGroups(groups) {
				if (groups.length !== n) throw new Error('one value per node is expected');
				check(withInputs([groups], ([g]) => x.sa_sim_set_groups(live(), g!, n)));
			},
			setForces(forces) {
				const next = { ...extra, ...forces };
				check(x.sa_sim_set_extra(live(), next.cohesion, next.anchor, next.collide));
				extra = next;
			},
			forces: () => ({ ...extra }),
			dispose() {
				if (!disposed) x.sa_sim_drop(handle);
				disposed = true;
			},
		};
	};

	return {
		...createMetrics({ exports: instance.exports, lastError, take }),
		...communityApi(instance.exports as unknown as CommunityExports),
		...projectionApi(instance.exports as unknown as ProjectionExports, lastError),
		abiVersion: version,
		defaultForceParams,
		createSimulation,
		csrFromTriplets,
		transpose: (m) => apply(m, (h) => x.sa_csr_transpose(h)),
		symmetrize: (m) => apply(m, (h) => x.sa_csr_symmetrize(h)),
		rngSequence(seed, length) {
			const bytes = length * 4;
			const ptr = x.sa_alloc(bytes);
			if (ptr === 0) throw new Error('Engine out of memory');
			try {
				x.sa_rng_fill(seed >>> 0, ptr, length);
				return new Uint32Array(x.memory.buffer, ptr, length).slice();
			} finally {
				x.sa_free(ptr, bytes);
			}
		},
		memoryBytes: () => x.memory.buffer.byteLength,
	};
}
