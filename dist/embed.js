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
export const KernelPath = { fastest: 0, portable: 1, reference: 2 };
/** Keeps the first `max - 1` ids and the last one (the final special token), like the engine. */
export function truncateIds(ids, max) {
    if (ids.length <= max)
        return ids.slice();
    const out = new Uint32Array(max);
    out.set(ids.subarray(0, max - 1));
    out[max - 1] = ids[ids.length - 1];
    return out;
}
export async function loadEmbedder(source) {
    const instance = source instanceof WebAssembly.Module
        ? await WebAssembly.instantiate(source, {})
        : (await WebAssembly.instantiate(source, {})).instance;
    const x = instance.exports;
    if (typeof x.sa_embed_abi_version !== 'function')
        throw new Error('Not an embedding module (embed.wasm)');
    const version = x.sa_embed_abi_version();
    if (version !== EMBED_ABI_VERSION)
        throw new Error(`Embedding ABI version ${version}, expected ${EMBED_ABI_VERSION}`);
    const utf8 = (ptr, len) => new TextDecoder().decode(new Uint8Array(x.memory.buffer, ptr, len).slice());
    const lastError = () => utf8(x.sa_last_error_ptr(), x.sa_last_error_len());
    const alloc = (bytes) => {
        const ptr = x.sa_alloc(bytes);
        if (ptr === 0)
            throw new Error('Embedding module out of memory');
        return ptr;
    };
    /** Copies bytes into module memory; the caller frees them (or hands them over). */
    const copyIn = (bytes) => {
        const ptr = alloc(bytes.byteLength);
        // The view is created after the allocation, which may have grown the memory.
        new Uint8Array(x.memory.buffer, ptr, bytes.byteLength).set(bytes);
        return ptr;
    };
    const asBytes = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
    const withBuffers = (inputs, outBytes, f) => {
        const ptrs = [];
        let out = 0;
        try {
            for (const a of inputs)
                ptrs.push(copyIn(asBytes(a)));
            out = alloc(outBytes);
            return f(ptrs, out);
        }
        finally {
            ptrs.forEach((p, i) => x.sa_free(p, inputs[i].byteLength));
            if (out !== 0)
                x.sa_free(out, outBytes);
        }
    };
    const createModel = (weights, configJson = '', options = {}) => {
        const enc = new TextEncoder();
        const config = enc.encode(configJson);
        const opts = enc.encode(JSON.stringify(options));
        // The weights buffer is handed over: the module frees it, even on failure.
        const w = copyIn(weights);
        let c = 0;
        let o = 0;
        let handle;
        try {
            c = copyIn(config);
            o = copyIn(opts);
        }
        catch (e) {
            x.sa_free(w, weights.byteLength);
            if (c !== 0)
                x.sa_free(c, config.byteLength);
            throw e;
        }
        try {
            handle = x.sa_embed_load(w, weights.byteLength, c, config.byteLength, o, opts.byteLength);
        }
        finally {
            x.sa_free(c, config.byteLength);
            x.sa_free(o, opts.byteLength);
        }
        if (handle === 0)
            throw new Error(lastError());
        const infoLen = x.sa_embed_info(handle);
        const info = JSON.parse(utf8(x.sa_text_ptr(), infoLen));
        const dims = x.sa_embed_dims(handle);
        const maxTokens = x.sa_embed_max_tokens(handle);
        let disposed = false;
        const live = () => {
            if (disposed)
                throw new Error('Embedding model disposed');
            return handle;
        };
        const run = (ids, truncate) => {
            const h = live();
            return withBuffers([ids], dims * 4, ([p], out) => {
                const used = x.sa_embed_run(h, p, ids.length, out, truncate ? 1 : 0);
                if (used === 0)
                    throw new Error(lastError());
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
                if (!disposed)
                    x.sa_embed_drop(handle);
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
            if (values.length !== rows * cols)
                throw new Error('values must hold rows x cols numbers');
            return withBuffers([values], bytes, ([p], out) => {
                if (x.sa_q8_quantize(p, rows, cols, out) === 0)
                    throw new Error(lastError());
                return new Uint8Array(x.memory.buffer, out, bytes).slice();
            });
        },
        q8Matmul(xs, m, w, n, k, path = KernelPath.fastest) {
            if (xs.length !== m * k)
                throw new Error('x must hold m x k numbers');
            if (k % 32 !== 0 || w.byteLength !== (n * k * 34) / 32)
                throw new Error('w must be an n x k Q8_0 matrix (k a multiple of 32)');
            return withBuffers([xs, w], m * n * 4, ([px, pw], out) => {
                if (x.sa_q8_matmul(px, m, pw, n, k, out, path) === 0)
                    throw new Error(lastError());
                return new Float32Array(x.memory.buffer, out, m * n).slice();
            });
        },
    };
}
