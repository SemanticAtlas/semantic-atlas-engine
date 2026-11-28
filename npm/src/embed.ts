/**
 * TypeScript loader of the embedding module (`embed.wasm`, plain C ABI, no imports).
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

export interface Embedder {
	readonly abiVersion: number;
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
}

/** Keeps the first `max - 1` ids and the last one (the final special token), like the engine. */
export function truncateIds(ids: Uint32Array, max: number): Uint32Array {
	if (ids.length <= max) return ids.slice();
	const out = new Uint32Array(max);
	out.set(ids.subarray(0, max - 1));
	out[max - 1] = ids[ids.length - 1]!;
	return out;
}

export async function loadEmbedder(source: BufferSource | WebAssembly.Module): Promise<Embedder> {
	const instance =
		source instanceof WebAssembly.Module
			? await WebAssembly.instantiate(source, {})
			: (await WebAssembly.instantiate(source, {})).instance;
	const x = instance.exports as unknown as Exports;
	if (typeof x.sa_embed_abi_version !== 'function') throw new Error('Not an embedding module (embed.wasm)');
	const version = x.sa_embed_abi_version();
	if (version !== EMBED_ABI_VERSION) throw new Error(`Embedding ABI version ${version}, expected ${EMBED_ABI_VERSION}`);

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
