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
/** Kernel paths of `q8Matmul` (tests and benchmarks). */
export declare const KernelPath: {
    readonly fastest: 0;
    readonly portable: 1;
    readonly reference: 2;
};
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
    threads?: {
        helpers: number;
        spawn: (start: EmbedThreadStart) => void;
    };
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
/** True for `embed-mt.wasm` (it imports a shared memory), false for `embed.wasm`. */
export declare function isThreadedEmbedModule(source: BufferSource | WebAssembly.Module): boolean;
/**
 * Runs a kernel thread of `embed-mt.wasm`, in the worker that received `start` from `spawn`.
 * Never returns: the thread waits for work until its worker is terminated.
 */
export declare function runEmbedThread(start: EmbedThreadStart): void;
/** Keeps the first `max - 1` ids and the last one (the final special token), like the engine. */
export declare function truncateIds(ids: Uint32Array, max: number): Uint32Array;
/**
 * Loads `embed.wasm`, or `embed-mt.wasm` (from its bytes) with the kernel threads of
 * `options.threads`.
 */
export declare function loadEmbedder(source: BufferSource | WebAssembly.Module, options?: LoadOptions): Promise<Embedder>;
