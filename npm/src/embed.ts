/**
 * TypeScript loader of the embedding modules (plain C ABI): `embed.wasm` (no imports, one
 * thread) and `embed-mt.wasm` (the same with kernel threads on a shared memory, see
 * `loadEmbedder`'s `threads` option and `runEmbedThread`).
 *
 * Meant for a dedicated Web Worker: embedding a long text takes hundreds of milliseconds. The
 * caller provides the module bytes and the model weights; nothing is fetched. Tokenization is the
 * caller's job (for example with `@huggingface/tokenizers`): `embed` takes token ids, special
 * tokens included.
 */

const EMBED_ABI_VERSION = 1;

/** Kernel paths of `q8Matmul` (tests and benchmarks). */
export const KernelPath = { fastest: 0, portable: 1, reference: 2 } as const;
export type KernelPath = (typeof KernelPath)[keyof typeof KernelPath];

export interface EmbedOptions {
	/** Pooling; by default the one recorded in the GGUF file, else mean (BERT) or CLS (ModernBERT). */
	pooling?: 'cls' | 'mean' | 'last';
	/** Linear layers: 'q8' (Q8_0 x int8 kernel, default) or 'f32' (dequantized at load). */
	linear?: 'q8' | 'f32';
	/** Attention products in 8 bits for sequences of 64 tokens or more, without sliding window (default true). */
	q8Attention?: boolean;
	/** safetensors only: quantize the matrices to Q8_0 while loading (default true). */
	quantize?: boolean;
	/** Longest accepted sequence, capped by the model (default 512). */
	maxTokens?: number;
}

/** Description of a loaded model. */
export interface ModelInfo {
	modelType: 'bert' | 'modernbert' | 'qwen3';
	dims: number;
	maxTokens: number;
	layers: number;
	vocabSize: number;
	pooling: 'cls' | 'mean' | 'last';
	linear: 'q8' | 'f32';
	q8Attention: boolean;
	format: 'gguf' | 'safetensors';
	weightBytes: number;
	sourceRepo: string | null;
	sourceRevision: string | null;
	sourceSha256: string | null;
}

export interface TruncatedEmbedding {
	vector: Float32Array;
	/** Number of ids given. */
	inputTokens: number;
	/** Number of ids used: the first maxTokens - 1 and the last one. */
	usedTokens: number;
	truncated: boolean;
}

/** A model living in the module's memory until `dispose()`. */
export interface EmbeddingModel {
	readonly dims: number;
	readonly maxTokens: number;
	readonly info: ModelInfo;
	/** Pooled, L2-normalised vector. Throws if `ids` is empty, longer than maxTokens or out of the vocabulary. */
	embed(ids: Uint32Array): Float32Array;
	/** Same, truncating long inputs, with a report (truncation is never silent). */
	embedTruncating(ids: Uint32Array): TruncatedEmbedding;
	/** Bytes held by the weights and work buffers of this model. */
	modelBytes(): number;
	/** Frees the weights. The model cannot be used afterwards. */
	dispose(): void;
}

/** What a kernel thread of `embed-mt.wasm` needs: post it to a new worker, which calls `runEmbedThread`. */
export interface EmbedThreadStart {
	module: WebAssembly.Module;
	memory: WebAssembly.Memory;
	tid: number;
	arg: number;
}

export interface LoadOptions {
	/**
	 * `embed-mt.wasm` only: kernel threads beside the caller. `spawn` is called synchronously
	 * from inside the module for each thread; it must post its argument to a new worker that
	 * calls `runEmbedThread` (Web Workers, or Node `worker_threads`), and may throw if it cannot.
	 * The threads run once their workers have started; until then the caller does their share.
	 * The embedder must then be used from a worker (the caller waits on the shared memory).
	 */
	threads?: { helpers: number; spawn: (start: EmbedThreadStart) => void };
}

export interface Embedder {
	readonly abiVersion: number;
	/** Kernel threads started beside the caller (always 0 with `embed.wasm`). */
	readonly threads: number;
	/**
	 * Loads a model from GGUF or safetensors bytes (copied into the module, so `weights` can be
	 * dropped right after). `configJson` is the model's config.json; it may be omitted for a GGUF
	 * file that stores it.
	 */
	createModel(weights: Uint8Array, configJson?: string, options?: EmbedOptions): EmbeddingModel;
	/** Size of the module's linear memory, in bytes (it grows and never shrinks). */
	memoryBytes(): number;
	/** Bytes currently allocated on the module's heap. */
	heapBytes(): number;
	/** Q8_0 bytes of a `rows x cols` matrix (`cols` a multiple of 32). */
	q8Quantize(values: Float32Array, rows: number, cols: number): Uint8Array;
	/** `x (m x k) * w^T` with `w` in Q8_0 (`n x k`): the kernel, for tests and benchmarks. */
	q8Matmul(x: Float32Array, m: number, w: Uint8Array, n: number, k: number, path?: KernelPath): Float32Array;
}

interface Exports {
	memory: WebAssembly.Memory;
	sa_embed_abi_version(): number;
	sa_alloc(bytes: number): number;
	sa_free(ptr: number, bytes: number): void;
	sa_heap_bytes(): number;
	sa_last_error_ptr(): number;
	sa_last_error_len(): number;
	sa_text_ptr(): number;
	sa_embed_load(w: number, wLen: number, c: number, cLen: number, o: number, oLen: number): number;
	sa_embed_dims(h: number): number;
	sa_embed_max_tokens(h: number): number;
	sa_embed_model_bytes(h: number): number;
	sa_embed_info(h: number): number;
	sa_embed_run(h: number, ids: number, n: number, out: number, truncate: number): number;
	sa_embed_drop(h: number): void;
	sa_q8_quantize(x: number, rows: number, cols: number, out: number): number;
	sa_q8_matmul(x: number, m: number, w: number, n: number, k: number, out: number, path: number): number;
	sa_threads_start?(helpers: number): number;
}

const bytesOf = (source: BufferSource): Uint8Array<ArrayBuffer> =>
	(source instanceof Uint8Array ? source : ArrayBuffer.isView(source) ? new Uint8Array(source.buffer, source.byteOffset, source.byteLength) : new Uint8Array(source)) as Uint8Array<ArrayBuffer>;

/** True for `embed-mt.wasm` (it imports a shared memory), false for `embed.wasm`. */
export function isThreadedEmbedModule(source: BufferSource | WebAssembly.Module): boolean {
	const module = source instanceof WebAssembly.Module ? source : new WebAssembly.Module(bytesOf(source));
	return WebAssembly.Module.imports(module).some((i) => i.kind === 'memory');
}

/** Limits of the imported memory, in pages, read from the import section. */
function memoryImport(bytes: Uint8Array): { initial: number; maximum: number } {
	let pos = 8;
	const leb = (): number => {
		let result = 0;
		let shift = 0;
		for (;;) {
			const b = bytes[pos++]!;
			result += (b & 0x7f) * 2 ** shift;
			shift += 7;
			if ((b & 0x80) === 0) return result;
		}
	};
	const limits = (): { initial: number; maximum: number } => {
		const flags = bytes[pos++]!;
		const initial = leb();
		return { initial, maximum: flags & 1 ? leb() : initial };
	};
	while (pos < bytes.length) {
		const id = bytes[pos++]!;
		const size = leb();
		const end = pos + size;
		if (id === 2) {
			for (let n = leb(); n > 0; n--) {
				const moduleName = leb();
				pos += moduleName;
				const fieldName = leb();
				pos += fieldName;
				const kind = bytes[pos++]!;
				if (kind === 2) return limits();
				if (kind === 0) leb();
				else if (kind === 1) {
					pos++;
					limits();
				} else if (kind === 3) pos += 2;
				else if (kind === 4) {
					pos++;
					leb();
				}
			}
		}
		pos = end;
	}
	throw new Error('embed-mt.wasm imports no memory');
}

/** Imports of `embed-mt.wasm`: its memory, the few WASI functions its standard library links, and thread-spawn. */
function threadImports(memory: WebAssembly.Memory, module: WebAssembly.Module, spawn?: (start: EmbedThreadStart) => void): WebAssembly.Imports {
	const view = (): DataView => new DataView(memory.buffer);
	let nextTid = 1;
	let stderr = '';
	return {
		env: { memory },
		wasi: {
			'thread-spawn': (arg: number): number => {
				if (!spawn) return -1;
				const tid = nextTid++;
				try {
					spawn({ module, memory, tid, arg });
					return tid;
				} catch {
					return -1;
				}
			},
		},
		wasi_snapshot_preview1: {
			random_get(buf: number, len: number): number {
				const out = new Uint8Array(len);
				for (let i = 0; i < len; i += 65536) crypto.getRandomValues(out.subarray(i, Math.min(len, i + 65536)));
				new Uint8Array(memory.buffer, buf, len).set(out);
				return 0;
			},
			environ_get: (): number => 0,
			environ_sizes_get(count: number, size: number): number {
				view().setUint32(count, 0, true);
				view().setUint32(size, 0, true);
				return 0;
			},
			clock_time_get(_id: number, _precision: bigint, out: number): number {
				view().setBigUint64(out, BigInt(Math.round((performance.timeOrigin + performance.now()) * 1e6)), true);
				return 0;
			},
			fd_write(fd: number, iovs: number, count: number, written: number): number {
				const v = view();
				let total = 0;
				for (let i = 0; i < count; i++) {
					const ptr = v.getUint32(iovs + i * 8, true);
					const len = v.getUint32(iovs + i * 8 + 4, true);
					if (fd === 2) stderr = (stderr + new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len).slice())).slice(-4096);
					total += len;
				}
				v.setUint32(written, total, true);
				return 0;
			},
			proc_exit(code: number): never {
				throw new Error(`embed-mt.wasm stopped (exit ${code})${stderr ? `: ${stderr.trim()}` : ''}`);
			},
			sched_yield: (): number => 0,
		},
	};
}

/**
 * Runs a kernel thread of `embed-mt.wasm`, in the worker that received `start` from `spawn`.
 * Never returns: the thread waits for work until its worker is terminated.
 */
export function runEmbedThread(start: EmbedThreadStart): void {
	const instance = new WebAssembly.Instance(start.module, threadImports(start.memory, start.module));
	(instance.exports.wasi_thread_start as (tid: number, arg: number) => void)(start.tid, start.arg);
}

/** Keeps the first `max - 1` ids and the last one (the final special token), like the engine. */
export function truncateIds(ids: Uint32Array, max: number): Uint32Array {
	if (ids.length <= max) return ids.slice();
	const out = new Uint32Array(max);
	out.set(ids.subarray(0, max - 1));
	out[max - 1] = ids[ids.length - 1]!;
	return out;
}

/**
 * Loads `embed.wasm`, or `embed-mt.wasm` (from its bytes) with the kernel threads of
 * `options.threads`.
 */
export async function loadEmbedder(source: BufferSource | WebAssembly.Module, options: LoadOptions = {}): Promise<Embedder> {
	const module = source instanceof WebAssembly.Module ? source : await WebAssembly.compile(bytesOf(source));
	let imports: WebAssembly.Imports = {};
	if (WebAssembly.Module.imports(module).some((i) => i.kind === 'memory')) {
		if (source instanceof WebAssembly.Module) throw new Error('Give the bytes of embed-mt.wasm, not a compiled module');
		const memory = new WebAssembly.Memory({ ...memoryImport(bytesOf(source)), shared: true });
		imports = threadImports(memory, module, options.threads?.spawn);
	}
	const instance = await WebAssembly.instantiate(module, imports);
	const x = { memory: (imports.env as { memory?: WebAssembly.Memory } | undefined)?.memory, ...instance.exports } as unknown as Exports;
	if (typeof x.sa_embed_abi_version !== 'function') throw new Error('Not an embedding module (embed.wasm)');
	const version = x.sa_embed_abi_version();
	if (version !== EMBED_ABI_VERSION) throw new Error(`Embedding ABI version ${version}, expected ${EMBED_ABI_VERSION}`);
	const helpers = options.threads?.helpers ?? 0;
	const threads = helpers > 0 && imports.env && x.sa_threads_start ? x.sa_threads_start(helpers) : 0;

	const utf8 = (ptr: number, len: number): string => new TextDecoder().decode(new Uint8Array(x.memory.buffer, ptr, len).slice());
	const lastError = (): string => utf8(x.sa_last_error_ptr(), x.sa_last_error_len());
	const alloc = (bytes: number): number => {
		const ptr = x.sa_alloc(bytes);
		if (ptr === 0) throw new Error('Embedding module out of memory');
		return ptr;
	};
	/** Copies bytes into module memory; the caller frees them (or hands them over). */
	const copyIn = (bytes: Uint8Array): number => {
		const ptr = alloc(bytes.byteLength);
		// The view is created after the allocation, which may have grown the memory.
		new Uint8Array(x.memory.buffer, ptr, bytes.byteLength).set(bytes);
		return ptr;
	};
	const asBytes = (a: ArrayBufferView): Uint8Array => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
	const withBuffers = <R>(inputs: ArrayBufferView[], outBytes: number, f: (ptrs: number[], out: number) => R): R => {
		const ptrs: number[] = [];
		let out = 0;
		try {
			for (const a of inputs) ptrs.push(copyIn(asBytes(a)));
			out = alloc(outBytes);
			return f(ptrs, out);
		} finally {
			ptrs.forEach((p, i) => x.sa_free(p, inputs[i]!.byteLength));
			if (out !== 0) x.sa_free(out, outBytes);
		}
	};

	const createModel = (weights: Uint8Array, configJson = '', options: EmbedOptions = {}): EmbeddingModel => {
		const enc = new TextEncoder();
		const config = enc.encode(configJson);
		const opts = enc.encode(JSON.stringify(options));
		// The weights buffer is handed over: the module frees it, even on failure.
		const w = copyIn(weights);
		let c = 0;
		let o = 0;
		let handle: number;
		try {
			c = copyIn(config);
			o = copyIn(opts);
		} catch (e) {
			x.sa_free(w, weights.byteLength);
			if (c !== 0) x.sa_free(c, config.byteLength);
			throw e;
		}
		try {
			handle = x.sa_embed_load(w, weights.byteLength, c, config.byteLength, o, opts.byteLength);
		} finally {
			x.sa_free(c, config.byteLength);
			x.sa_free(o, opts.byteLength);
		}
		if (handle === 0) throw new Error(lastError());
		const infoLen = x.sa_embed_info(handle);
		const info = JSON.parse(utf8(x.sa_text_ptr(), infoLen)) as ModelInfo;
		const dims = x.sa_embed_dims(handle);
		const maxTokens = x.sa_embed_max_tokens(handle);
		let disposed = false;
		const live = (): number => {
			if (disposed) throw new Error('Embedding model disposed');
			return handle;
		};
		const run = (ids: Uint32Array, truncate: boolean): { vector: Float32Array; used: number } => {
			const h = live();
			return withBuffers([ids], dims * 4, ([p], out) => {
				const used = x.sa_embed_run(h, p!, ids.length, out, truncate ? 1 : 0);
				if (used === 0) throw new Error(lastError());
				return { vector: new Float32Array(x.memory.buffer, out, dims).slice(), used };
			});
		};
		return {
			dims,
			maxTokens,
			info,
			embed: (ids) => run(ids, false).vector,
			embedTruncating(ids) {
				const { vector, used } = run(ids, true);
				return { vector, inputTokens: ids.length, usedTokens: used, truncated: used < ids.length };
			},
			modelBytes: () => x.sa_embed_model_bytes(live()),
			dispose() {
				if (!disposed) x.sa_embed_drop(handle);
				disposed = true;
			},
		};
	};

	return {
		abiVersion: version,
		threads,
		createModel,
		memoryBytes: () => x.memory.buffer.byteLength,
		heapBytes: () => x.sa_heap_bytes(),
		q8Quantize(values, rows, cols) {
			const bytes = (rows * cols * 34) / 32;
			if (values.length !== rows * cols) throw new Error('values must hold rows x cols numbers');
			return withBuffers([values], bytes, ([p], out) => {
				if (x.sa_q8_quantize(p!, rows, cols, out) === 0) throw new Error(lastError());
				return new Uint8Array(x.memory.buffer, out, bytes).slice();
			});
		},
		q8Matmul(xs, m, w, n, k, path = KernelPath.fastest) {
			if (xs.length !== m * k) throw new Error('x must hold m x k numbers');
			if (k % 32 !== 0 || w.byteLength !== (n * k * 34) / 32) throw new Error('w must be an n x k Q8_0 matrix (k a multiple of 32)');
			return withBuffers([xs, w], m * n * 4, ([px, pw], out) => {
				if (x.sa_q8_matmul(px!, m, pw!, n, k, out, path) === 0) throw new Error(lastError());
				return new Float32Array(x.memory.buffer, out, m * n).slice();
			});
		},
	};
}
