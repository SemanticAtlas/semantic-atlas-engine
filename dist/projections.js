/**
 * Maps of note vectors: principal components, t-SNE, UMAP and PaCMAP, Procrustes alignment,
 * out-of-sample placement and quality measures. Definitions: docs/PROJECTIONS.md and
 * docs/METRICS.md. C ABI: docs/ABI.md.
 *
 * Embeddings are row-major `Float32Array`s of `n * outDims` values. Every result is the same,
 * bit for bit, for the same input and seed (natively too).
 */
const directedOf = (g) => ('directed' in g ? g.directed : g);
const nan = (v) => (v === undefined ? Number.NaN : v);
const flag = (b) => (b ? 1 : 0);
export function projectionApi(x, lastError) {
    const alloc = (bytes) => {
        const ptr = x.sa_alloc(bytes);
        if (ptr === 0)
            throw new Error('Engine out of memory');
        return ptr;
    };
    /** Buffers in (typed arrays), sizes out (numbers), or absent (null pointer). */
    const withBuffers = (buffers, f) => {
        const sizes = buffers.map((b) => (b === undefined ? 0 : typeof b === 'number' ? b : b.byteLength));
        const ptrs = [];
        try {
            for (const [i, b] of buffers.entries()) {
                if (b === undefined) {
                    ptrs.push(0);
                    continue;
                }
                const ptr = alloc(Math.max(sizes[i], 8));
                ptrs.push(ptr);
                if (typeof b !== 'number')
                    new Uint8Array(x.memory.buffer, ptr, b.byteLength).set(new Uint8Array(b.buffer, b.byteOffset, b.byteLength));
            }
            return f(ptrs);
        }
        finally {
            ptrs.forEach((ptr, i) => {
                if (ptr !== 0)
                    x.sa_free(ptr, Math.max(sizes[i], 8));
            });
        }
    };
    const check = (ok) => {
        if (ok === 0)
            throw new Error(lastError());
    };
    const readF32 = (ptr, len) => new Float32Array(x.memory.buffer, ptr, len).slice();
    const withCsr = (m, f) => {
        const rows = new Uint32Array(m.targets.length);
        for (let i = 0; i < m.n; i++)
            rows.fill(i, m.offsets[i], m.offsets[i + 1]);
        const handle = withBuffers([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r, c, v, rows.length));
        if (handle === 0)
            throw new Error(lastError());
        try {
            return f(handle);
        }
        finally {
            x.sa_csr_drop(handle);
        }
    };
    const checkInit = (init, n, outDims) => {
        if (init && init.length !== n * outDims)
            throw new Error(`init: expected ${n * outDims} values, found ${init.length}`);
    };
    const fromGraph = (knn, outDims, init, params, call) => {
        const g = directedOf(knn);
        checkInit(init, g.n, outDims);
        return withCsr(g, (h) => withBuffers([Float64Array.from(params), init, g.n * outDims * 4], ([p, i, o]) => {
            check(call(h, p, i, o));
            return readF32(o, g.n * outDims);
        }));
    };
    return {
        pca(vectors, n, dims, outDims = 2, seed = 0) {
            return withBuffers([vectors, n * outDims * 4], ([v, o]) => {
                check(x.sa_pca(v, n, dims, outDims, seed >>> 0, o));
                return readF32(o, n * outDims);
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
                check(x.sa_pacmap(v, n, dims, p, i, out));
                return readF32(out, n * outDims);
            });
        },
        procrustes(reference, moving, n, outDims, weights) {
            return withBuffers([reference, moving, weights, n * outDims * 4], ([a, b, w, out]) => {
                check(x.sa_procrustes(a, b, n, outDims, w, out));
                return readF32(out, n * outDims);
            });
        },
        projectionQuality(vectors, n, dims, embedding, outDims, o = {}) {
            return withBuffers([vectors, embedding, 32], ([v, y, out]) => {
                check(x.sa_projection_quality(v, n, dims, y, outDims, o.k ?? 10, o.sample ?? 0, (o.seed ?? 0) >>> 0, out));
                const r = new Float64Array(x.memory.buffer, out, 4);
                return { trustworthiness: r[0], continuity: r[1], knnPreservation: r[2], evaluated: r[3] };
            });
        },
        placeAmong(knn, outDims, positions, placed, seed = 0) {
            const g = directedOf(knn);
            return withCsr(g, (h) => withBuffers([positions, placed, g.n * outDims * 4], ([pos, pl, out]) => {
                check(x.sa_place_among(h, outDims, pos, pl, seed >>> 0, out));
                return readF32(out, g.n * outDims);
            }));
        },
    };
}
