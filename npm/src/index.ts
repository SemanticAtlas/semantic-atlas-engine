/**
 * TypeScript loader of the Semantic Atlas engine (WebAssembly, plain C ABI).
 *
 * The caller provides the module bytes: nothing is fetched, so it works offline, in Web Workers,
 * under a strict CSP (`'wasm-unsafe-eval'`) and in mobile WebViews.
 */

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
}

export interface Engine {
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

	return {
		abiVersion: version,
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
