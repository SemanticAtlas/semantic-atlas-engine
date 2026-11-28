/**
 * Community detection of the engine: Leiden, consensus of several runs with stability scores,
 * hierarchies over resolutions, quality and agreement measures, connected components.
 *
 * Every call copies the matrix and its inputs into the engine, runs, copies the results out and
 * frees everything: nothing stays allocated between calls. Labels returned by the engine are
 * canonical (0..k-1, by decreasing cluster size, ties by smallest node). See docs/ABI.md.
 */
const PARAMS = 7;
export function communityApi(x) {
    const lastError = () => new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.sa_last_error_ptr(), x.sa_last_error_len()).slice());
    /** Runs `f` with engine copies of `arrays` (0 for null), then frees them. */
    const withInputs = (arrays, f) => {
        const ptrs = [];
        try {
            for (const a of arrays) {
                if (a === null) {
                    ptrs.push(0);
                    continue;
                }
                const ptr = x.sa_alloc(a.byteLength);
                if (ptr === 0)
                    throw new Error('Engine out of memory');
                ptrs.push(ptr);
                new Uint8Array(x.memory.buffer, ptr, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
            }
            return f(ptrs);
        }
        finally {
            ptrs.forEach((ptr, i) => {
                if (ptr !== 0)
                    x.sa_free(ptr, arrays[i].byteLength);
            });
        }
    };
    /** Runs `f` with an output buffer of `bytes` bytes, then frees it. */
    const withOutput = (bytes, f) => {
        const ptr = x.sa_alloc(bytes);
        if (ptr === 0)
            throw new Error('Engine out of memory');
        try {
            return f(ptr);
        }
        finally {
            x.sa_free(ptr, bytes);
        }
    };
    /** Runs `f` with a CSR handle holding `m`, then drops it. */
    const withMatrix = (m, f) => {
        const rows = new Uint32Array(m.targets.length);
        for (let i = 0; i < m.n; i++)
            rows.fill(i, m.offsets[i], m.offsets[i + 1]);
        const handle = withInputs([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r, c, v, rows.length));
        if (handle === 0)
            throw new Error(lastError());
        try {
            return f(handle);
        }
        finally {
            x.sa_csr_drop(handle);
        }
    };
    const defaultLeidenOptions = () => withOutput(PARAMS * 8, (ptr) => {
        x.sa_leiden_default_params(ptr);
        const v = new Float64Array(x.memory.buffer, ptr, PARAMS);
        return {
            objective: v[0] === 1 ? 'cpm' : 'modularity',
            resolution: v[1],
            theta: v[2],
            maxIterations: v[3],
            seed: v[4],
            minSize: v[5],
            runs: v[6],
        };
    });
    const params = (o) => {
        const d = defaultLeidenOptions();
        return Float64Array.of((o.objective ?? d.objective) === 'cpm' ? 1 : 0, o.resolution ?? d.resolution, o.theta ?? d.theta, o.maxIterations ?? d.maxIterations, (o.seed ?? d.seed) >>> 0, o.minSize ?? d.minSize, o.runs ?? d.runs);
    };
    const u32 = (ptr, len) => ptr === 0 || len === 0 ? new Uint32Array(0) : new Uint32Array(x.memory.buffer, ptr, len).slice();
    const f64 = (ptr, len) => ptr === 0 || len === 0 ? new Float64Array(0) : new Float64Array(x.memory.buffer, ptr, len).slice();
    /** Copies every level of a partition handle out of the engine and drops it. */
    const takeLevels = (h) => {
        if (h === 0)
            throw new Error(lastError());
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
        }
        finally {
            x.sa_parts_drop(h);
        }
    };
    const labels = (m) => (m instanceof Uint32Array ? m : Uint32Array.from(m));
    const measure = (m, membership, f) => {
        const a = labels(membership);
        const q = withMatrix(m, (h) => withInputs([a], ([p]) => f(h, p, a.length)));
        if (Number.isNaN(q))
            throw new Error(lastError());
        return q;
    };
    const sameLength = (a, b) => {
        if (a.length !== b.length)
            throw new Error('partitions must have the same length');
    };
    return {
        defaultLeidenOptions,
        leiden(m, options = {}) {
            const initial = options.initialMembership === undefined ? null : labels(options.initialMembership);
            const fixed = options.fixed === undefined ? null : Uint8Array.from(options.fixed, (b) => (b ? 1 : 0));
            const { clusterStability: _s, nodeStability: _n, parent: _p, parentOverlap: _o, ...level } = takeLevels(withMatrix(m, (h) => withInputs([params(options), initial, fixed], ([p, i, f]) => x.sa_leiden(h, p, i, initial?.length ?? 0, f, fixed?.length ?? 0))))[0];
            return level;
        },
        consensus(m, options = {}) {
            const { parent: _p, parentOverlap: _o, ...level } = takeLevels(withMatrix(m, (h) => withInputs([params(options)], ([p]) => x.sa_consensus(h, p))))[0];
            return level;
        },
        hierarchy(m, resolutions, options = {}) {
            const r = Float64Array.from(resolutions);
            return takeLevels(withMatrix(m, (h) => withInputs([params(options), r], ([p, rs]) => x.sa_hierarchy(h, p, rs, r.length))));
        },
        modularity: (m, membership, resolution = 1) => measure(m, membership, (h, p, n) => x.sa_modularity(h, p, n, resolution)),
        cpmQuality: (m, membership, resolution) => measure(m, membership, (h, p, n) => x.sa_cpm_quality(h, p, n, resolution)),
        conductance(m, membership) {
            const a = labels(membership);
            return withMatrix(m, (h) => withInputs([a], ([p]) => withOutput(Math.max(1, a.length) * 8, (out) => {
                const k = x.sa_conductance(h, p, a.length, out);
                if (k < 0)
                    throw new Error(lastError());
                return f64(out, k);
            })));
        },
        ari(a, b) {
            sameLength(a, b);
            const [la, lb] = [labels(a), labels(b)];
            return withInputs([la, lb], ([pa, pb]) => x.sa_ari(pa, pb, la.length));
        },
        ami(a, b, normalization = 'arithmetic') {
            sameLength(a, b);
            const [la, lb] = [labels(a), labels(b)];
            const v = withInputs([la, lb], ([pa, pb]) => x.sa_ami(pa, pb, la.length, normalization === 'max' ? 1 : 0));
            if (Number.isNaN(v))
                throw new Error(lastError());
            return v;
        },
        connectedComponents(m) {
            return withMatrix(m, (h) => withOutput(Math.max(1, m.n) * 4, (out) => {
                const count = x.sa_connected_components(h, out);
                if (count < 0)
                    throw new Error(lastError());
                return { count, labels: u32(out, m.n) };
            }));
        },
        mergeSmallClusters(m, membership, minSize) {
            const a = labels(membership);
            return withMatrix(m, (h) => withInputs([a], ([p]) => withOutput(Math.max(1, a.length) * 4, (out) => {
                const count = x.sa_merge_small_clusters(h, p, a.length, minSize >>> 0, out);
                if (count < 0)
                    throw new Error(lastError());
                return { count, labels: u32(out, a.length) };
            })));
        },
    };
}
