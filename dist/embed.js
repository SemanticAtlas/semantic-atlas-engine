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
export const KernelPath = { fastest: 0, portable: 1, reference: 2 };
const bytesOf = (source) => (source instanceof Uint8Array ? source : ArrayBuffer.isView(source) ? new Uint8Array(source.buffer, source.byteOffset, source.byteLength) : new Uint8Array(source));
/** True for `embed-mt.wasm` (it imports a shared memory), false for `embed.wasm`. */
export function isThreadedEmbedModule(source) {
    const module = source instanceof WebAssembly.Module ? source : new WebAssembly.Module(bytesOf(source));
    return WebAssembly.Module.imports(module).some((i) => i.kind === 'memory');
}
/** Limits of the imported memory, in pages, read from the import section. */
function memoryImport(bytes) {
    let pos = 8;
    const leb = () => {
        let result = 0;
        let shift = 0;
        for (;;) {
            const b = bytes[pos++];
            result += (b & 0x7f) * 2 ** shift;
            shift += 7;
            if ((b & 0x80) === 0)
                return result;
        }
    };
    const limits = () => {
        const flags = bytes[pos++];
        const initial = leb();
        return { initial, maximum: flags & 1 ? leb() : initial };
    };
    while (pos < bytes.length) {
        const id = bytes[pos++];
        const size = leb();
        const end = pos + size;
        if (id === 2) {
            for (let n = leb(); n > 0; n--) {
                const moduleName = leb();
                pos += moduleName;
                const fieldName = leb();
                pos += fieldName;
                const kind = bytes[pos++];
                if (kind === 2)
                    return limits();
                if (kind === 0)
                    leb();
                else if (kind === 1) {
                    pos++;
                    limits();
                }
                else if (kind === 3)
                    pos += 2;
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
function threadImports(memory, module, spawn) {
    const view = () => new DataView(memory.buffer);
    let nextTid = 1;
    let stderr = '';
    return {
        env: { memory },
        wasi: {
            'thread-spawn': (arg) => {
                if (!spawn)
                    return -1;
                const tid = nextTid++;
                try {
                    spawn({ module, memory, tid, arg });
                    return tid;
                }
                catch {
                    return -1;
                }
            },
        },
        wasi_snapshot_preview1: {
            random_get(buf, len) {
                const out = new Uint8Array(len);
                for (let i = 0; i < len; i += 65536)
                    crypto.getRandomValues(out.subarray(i, Math.min(len, i + 65536)));
                new Uint8Array(memory.buffer, buf, len).set(out);
                return 0;
            },
            environ_get: () => 0,
            environ_sizes_get(count, size) {
                view().setUint32(count, 0, true);
                view().setUint32(size, 0, true);
                return 0;
            },
            clock_time_get(_id, _precision, out) {
                view().setBigUint64(out, BigInt(Math.round((performance.timeOrigin + performance.now()) * 1e6)), true);
                return 0;
            },
            fd_write(fd, iovs, count, written) {
                const v = view();
                let total = 0;
                for (let i = 0; i < count; i++) {
                    const ptr = v.getUint32(iovs + i * 8, true);
                    const len = v.getUint32(iovs + i * 8 + 4, true);
                    if (fd === 2)
                        stderr = (stderr + new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len).slice())).slice(-4096);
                    total += len;
                }
                v.setUint32(written, total, true);
                return 0;
            },
            proc_exit(code) {
                throw new Error(`embed-mt.wasm stopped (exit ${code})${stderr ? `: ${stderr.trim()}` : ''}`);
            },
            sched_yield: () => 0,
        },
    };
}
/**
 * Runs a kernel thread of `embed-mt.wasm`, in the worker that received `start` from `spawn`.
 * Never returns: the thread waits for work until its worker is terminated.
 */
export function runEmbedThread(start) {
    const instance = new WebAssembly.Instance(start.module, threadImports(start.memory, start.module));
    instance.exports.wasi_thread_start(start.tid, start.arg);
}
/** Keeps the first `max - 1` ids and the last one (the final special token), like the engine. */
export function truncateIds(ids, max) {
    if (ids.length <= max)
        return ids.slice();
    const out = new Uint32Array(max);
    out.set(ids.subarray(0, max - 1));
    out[max - 1] = ids[ids.length - 1];
    return out;
}
/**
 * Loads `embed.wasm`, or `embed-mt.wasm` (from its bytes) with the kernel threads of
 * `options.threads`.
 */
export async function loadEmbedder(source, options = {}) {
    const module = source instanceof WebAssembly.Module ? source : await WebAssembly.compile(bytesOf(source));
    let imports = {};
    if (WebAssembly.Module.imports(module).some((i) => i.kind === 'memory')) {
        if (source instanceof WebAssembly.Module)
            throw new Error('Give the bytes of embed-mt.wasm, not a compiled module');
        const memory = new WebAssembly.Memory({ ...memoryImport(bytesOf(source)), shared: true });
        imports = threadImports(memory, module, options.threads?.spawn);
    }
    const instance = await WebAssembly.instantiate(module, imports);
    const x = { memory: imports.env?.memory, ...instance.exports };
    if (typeof x.sa_embed_abi_version !== 'function')
        throw new Error('Not an embedding module (embed.wasm)');
    const version = x.sa_embed_abi_version();
    if (version !== EMBED_ABI_VERSION)
        throw new Error(`Embedding ABI version ${version}, expected ${EMBED_ABI_VERSION}`);
    const helpers = options.threads?.helpers ?? 0;
    const threads = helpers > 0 && imports.env && x.sa_threads_start ? x.sa_threads_start(helpers) : 0;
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
        threads,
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
