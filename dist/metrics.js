/**
 * Graph and vector measures of the engine: kNN graphs, similarity distribution, near duplicates,
 * hubness and its corrections, centralities, structure, roles, silhouette and isolation.
 * Definitions, complexity and limits: docs/METRICS.md. C ABI: docs/ABI.md.
 */
const directedOf = (g) => ('directed' in g ? g.directed : g);
export function createMetrics(ctx) {
    const x = ctx.exports;
    const alloc = (bytes) => {
        const ptr = x.sa_alloc(bytes);
        if (ptr === 0)
            throw new Error('Engine out of memory');
        return ptr;
    };
    /**
     * Allocates one buffer per entry (a typed array is copied in, a number is a size in bytes),
     * runs `f` with the pointers, then frees them.
     */
    const withBuffers = (buffers, f) => {
        const sizes = buffers.map((b) => (typeof b === 'number' ? b : b.byteLength));
        const ptrs = [];
        try {
            for (const [i, b] of buffers.entries()) {
                const ptr = alloc(sizes[i]);
                ptrs.push(ptr);
                if (typeof b !== 'number') {
                    new Uint8Array(x.memory.buffer, ptr, b.byteLength).set(new Uint8Array(b.buffer, b.byteOffset, b.byteLength));
                }
            }
            return f(ptrs);
        }
        finally {
            ptrs.forEach((ptr, i) => x.sa_free(ptr, sizes[i]));
        }
    };
    /** Copy of `len` values at `ptr` (views are made after the call: memory may have grown). */
    const read = (ctor, ptr, len) => new ctor(x.memory.buffer, ptr, len).slice();
    const check = (ok) => {
        if (ok === 0)
            throw new Error(ctx.lastError());
    };
    const checkCount = (count) => {
        if (count < 0)
            throw new Error(ctx.lastError());
        return count;
    };
    /** Moves a matrix into the engine, runs `f` with its handle, then drops it. */
    const withCsr = (m, f) => {
        const rows = new Uint32Array(m.targets.length);
        for (let i = 0; i < m.n; i++)
            rows.fill(i, m.offsets[i], m.offsets[i + 1]);
        const handle = withBuffers([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r, c, v, rows.length));
        if (handle === 0)
            throw new Error(ctx.lastError());
        try {
            return f(handle);
        }
        finally {
            x.sa_csr_drop(handle);
        }
    };
    const checkVectors = (vectors, n, dims) => {
        if (vectors.length !== n * dims)
            throw new Error(`vectors: expected ${n * dims} values, found ${vectors.length}`);
    };
    const defaultK = (n) => x.sa_knn_default_k(n >>> 0);
    const knnGraph = (vectors, n, dims, k, options = {}) => {
        checkVectors(vectors, n, dims);
        const kk = k ?? defaultK(n);
        const handle = withBuffers([vectors], ([v]) => x.sa_knn_new(v, n, dims, kk, options.portable ? 1 : 0));
        if (handle === 0)
            throw new Error(ctx.lastError());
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
        }
        finally {
            x.sa_knn_drop(handle);
        }
    };
    const centilesOf = (sample, sims) => withBuffers([sample, sims, sims.length * 8], ([s, q, o]) => {
        check(x.sa_similarity_centile_of(s, sample.length, q, sims.length, o));
        return read(Float64Array, o, sims.length);
    });
    const similarityCentiles = (vectors, n, dims, options = {}) => {
        checkVectors(vectors, n, dims);
        const pairs = options.pairs ?? 20_000;
        const { sample, centiles } = withBuffers([vectors, pairs * 4, 101 * 8], ([v, s, c]) => {
            const len = checkCount(x.sa_similarity_sample(v, n, dims, pairs, (options.seed ?? 0) >>> 0, s, c));
            return { sample: read(Float32Array, s, len), centiles: read(Float64Array, c, 101) };
        });
        return {
            sample,
            exhaustive: (n * (n - 1)) / 2 <= pairs,
            centiles,
            centileOf: (s) => centilesOf(sample, Float32Array.of(s))[0],
            centilesOf: (sims) => centilesOf(sample, sims),
        };
    };
    const nearDuplicates = (knn, distribution, options = {}) => {
        const g = directedOf(knn);
        const { threshold, m } = withCsr(g, (h) => withBuffers([distribution.sample, 4], ([s, t]) => {
            const handle = x.sa_near_duplicates(h, s, distribution.sample.length, options.centile ?? 99.9, options.floor ?? 0.95, t);
            const threshold = read(Float32Array, t, 1)[0];
            return { threshold, m: ctx.take(handle) };
        }));
        const pairs = [];
        for (let a = 0; a < m.n; a++) {
            for (let p = m.offsets[a]; p < m.offsets[a + 1]; p++)
                pairs.push({ a, b: m.targets[p], similarity: m.weights[p] });
        }
        pairs.sort((p, q) => q.similarity - p.similarity || p.a - q.a || p.b - q.b);
        return { threshold, pairs };
    };
    const hubness = (graph, k = 0) => {
        const g = directedOf(graph);
        return withCsr(g, (h) => withBuffers([g.n * 4, 5 * 8], ([c, s]) => {
            check(x.sa_hubness(h, k, c, s));
            const stats = read(Float64Array, s, 5);
            return { counts: read(Uint32Array, c, g.n), skewness: stats[0], mean: stats[1], std: stats[2], max: stats[3], antihubs: stats[4] };
        }));
    };
    const correctHubs = (candidates, k, method) => {
        const code = { mutual: 0, snn: 1, localScaling: 2 }[method];
        if (code === undefined)
            throw new Error(`unknown hubness correction ${String(method)}`);
        return withCsr(directedOf(candidates), (h) => ({
            directed: ctx.take(x.sa_correct_hubs(h, k, code, 0)),
            symmetric: ctx.take(x.sa_correct_hubs(h, k, code, 1)),
        }));
    };
    const degrees = (graph) => withCsr(graph, (h) => withBuffers([graph.n * 4, graph.n * 4, graph.n * 8, graph.n * 8], ([a, b, c, d]) => {
        check(x.sa_degrees(h, a, b, c, d));
        return {
            inDegree: read(Uint32Array, a, graph.n),
            outDegree: read(Uint32Array, b, graph.n),
            inStrength: read(Float64Array, c, graph.n),
            outStrength: read(Float64Array, d, graph.n),
        };
    }));
    const pagerank = (graph, options = {}) => {
        const p = options.personalization;
        if (p && p.length !== graph.n)
            throw new Error(`personalization: expected ${graph.n} values, found ${p.length}`);
        return withCsr(graph, (h) => withBuffers([graph.n * 8, ...(p ? [p] : [])], ([out, pers]) => {
            const iterations = checkCount(x.sa_pagerank(h, options.damping ?? 0.85, options.tolerance ?? 1e-6, options.maxIterations ?? 100, options.weighted === false ? 0 : 1, pers ?? 0, out));
            return { scores: read(Float64Array, out, graph.n), iterations };
        }));
    };
    const betweenness = (graph, options = {}) => {
        const flags = (options.weighted ? 1 : 0) | (options.normalized === false ? 0 : 2) | (options.directed ? 4 : 0);
        return withCsr(graph, (h) => withBuffers([graph.n * 8], ([out]) => {
            check(x.sa_betweenness(h, flags, options.sources ?? 0, (options.seed ?? 0) >>> 0, out));
            return read(Float64Array, out, graph.n);
        }));
    };
    const coreNumbers = (graph) => withCsr(graph, (h) => withBuffers([graph.n * 4], ([out]) => {
        check(x.sa_core_numbers(h, out));
        return read(Uint32Array, out, graph.n);
    }));
    const articulationPoints = (graph) => withCsr(graph, (h) => withBuffers([graph.n * 4], ([out]) => read(Uint32Array, out, checkCount(x.sa_articulation_points(h, out)))));
    const bridges = (graph) => withCsr(graph, (h) => withBuffers([Math.max(1, graph.n - 1) * 8], ([out]) => {
        const flat = read(Uint32Array, out, 2 * checkCount(x.sa_bridges(h, out)));
        const pairs = [];
        for (let i = 0; i < flat.length; i += 2)
            pairs.push([flat[i], flat[i + 1]]);
        return pairs;
    }));
    const roles = (graph, labels, options = {}) => {
        if (labels.length !== graph.n)
            throw new Error(`labels: expected ${graph.n} values, found ${labels.length}`);
        const n = graph.n;
        return withCsr(graph, (h) => withBuffers([labels, n * 8, n * 8, n, n], ([l, p, z, r, s]) => {
            check(x.sa_roles(h, l, options.weighted ? 1 : 0, p, z, r, s));
            return {
                participation: read(Float64Array, p, n),
                withinModuleZ: read(Float64Array, z, n),
                roles: read(Uint8Array, r, n),
                simpleRoles: read(Uint8Array, s, n),
            };
        }));
    };
    const silhouette = (vectors, n, dims, labels, options = {}) => {
        checkVectors(vectors, n, dims);
        if (labels.length !== n)
            throw new Error(`labels: expected ${n} values, found ${labels.length}`);
        let c = 0;
        for (const l of labels)
            c = Math.max(c, l + 1);
        return withBuffers([vectors, labels, n * 4, n * 8, c * 8, c * 4, 8], ([v, l, nodes, values, clusters, sizes, mean]) => {
            const m = checkCount(x.sa_silhouette(v, n, dims, l, options.sample ?? 0, (options.seed ?? 0) >>> 0, nodes, values, clusters, sizes, mean));
            return {
                nodes: read(Uint32Array, nodes, m),
                values: read(Float64Array, values, m),
                clusters: read(Float64Array, clusters, c),
                clusterSizes: read(Uint32Array, sizes, c),
                mean: read(Float64Array, mean, 1)[0],
            };
        });
    };
    const isolation = (knn) => {
        const g = directedOf(knn);
        return withCsr(g, (h) => withBuffers([g.n * 4], ([out]) => {
            check(x.sa_isolation(h, out));
            return read(Float32Array, out, g.n);
        }));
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
