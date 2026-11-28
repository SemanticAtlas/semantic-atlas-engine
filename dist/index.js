/**
 * TypeScript loader of the Semantic Atlas engine (WebAssembly, plain C ABI).
 *
 * The caller provides the module bytes: nothing is fetched, so it works offline, in Web Workers,
 * under a strict CSP (`'wasm-unsafe-eval'`) and in mobile WebViews.
 */
import { createMetrics } from './metrics.js';
import { communityApi } from './communities.js';
import { projectionApi } from './projections.js';
const ABI_VERSION = 1;
const PARAM_KEYS = [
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
export async function loadEngine(source) {
    const instance = source instanceof WebAssembly.Module
        ? await WebAssembly.instantiate(source, {})
        : (await WebAssembly.instantiate(source, {})).instance;
    const x = instance.exports;
    const version = x.sa_abi_version();
    if (version !== ABI_VERSION)
        throw new Error(`Engine ABI version ${version}, expected ${ABI_VERSION}`);
    const lastError = () => {
        const bytes = new Uint8Array(x.memory.buffer, x.sa_last_error_ptr(), x.sa_last_error_len());
        return new TextDecoder().decode(bytes.slice());
    };
    /** Copies arrays into engine memory, runs `f` with their pointers, then frees them. */
    const withInputs = (arrays, f) => {
        const ptrs = [];
        try {
            for (const a of arrays) {
                const ptr = x.sa_alloc(a.byteLength);
                if (ptr === 0)
                    throw new Error('Engine out of memory');
                ptrs.push(ptr);
                // The view is created after the allocation, which may have grown the memory.
                new Uint8Array(x.memory.buffer, ptr, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
            }
            return f(ptrs);
        }
        finally {
            ptrs.forEach((ptr, i) => x.sa_free(ptr, arrays[i].byteLength));
        }
    };
    /** Copies a matrix out of the engine and drops its handle. */
    const take = (handle) => {
        if (handle === 0)
            throw new Error(lastError());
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
        }
        finally {
            x.sa_csr_drop(handle);
        }
    };
    const csrFromTriplets = (n, rows, cols, vals) => {
        if (rows.length !== cols.length || rows.length !== vals.length) {
            throw new Error('rows, columns and weights must have the same length');
        }
        return take(withInputs([rows, cols, vals], ([r, c, v]) => x.sa_csr_from_triplets(n, r, c, v, rows.length)));
    };
    /** Moves a matrix into the engine, applies `op`, and returns the result. */
    const apply = (m, op) => {
        const rows = new Uint32Array(m.targets.length);
        for (let i = 0; i < m.n; i++)
            rows.fill(i, m.offsets[i], m.offsets[i + 1]);
        const handle = withInputs([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r, c, v, rows.length));
        if (handle === 0)
            throw new Error(lastError());
        try {
            return take(op(handle));
        }
        finally {
            x.sa_csr_drop(handle);
        }
    };
    const withParams = (params, f) => {
        const values = Float32Array.from(PARAM_KEYS.map((k) => params[k]));
        return withInputs([values], ([ptr]) => f(ptr));
    };
    const defaultForceParams = (dims = 2) => {
        const bytes = PARAM_KEYS.length * 4;
        const ptr = x.sa_alloc(bytes);
        if (ptr === 0)
            throw new Error('Engine out of memory');
        try {
            if (dims === 3)
                x.sa_sim_default_params3(ptr);
            else
                x.sa_sim_default_params(ptr);
            const v = new Float32Array(x.memory.buffer, ptr, PARAM_KEYS.length);
            // f32 values printed back with 7 significant digits (0.9 rather than 0.8999999761581421).
            return Object.fromEntries(PARAM_KEYS.map((k, i) => [k, Number(v[i].toPrecision(7))]));
        }
        finally {
            x.sa_free(ptr, bytes);
        }
    };
    const createSimulation = (m, overrides = {}, seed = 0, options = {}) => {
        const dims = options.dims === 3 ? 3 : 2;
        let current = { ...defaultForceParams(dims), ...overrides };
        const rows = new Uint32Array(m.targets.length);
        for (let i = 0; i < m.n; i++)
            rows.fill(i, m.offsets[i], m.offsets[i + 1]);
        const csr = withInputs([rows, m.targets, m.weights], ([r, c, v]) => x.sa_csr_from_triplets(m.n, r, c, v, rows.length));
        if (csr === 0)
            throw new Error(lastError());
        let handle;
        try {
            handle = withParams(current, (p) => {
                const s = seed >>> 0;
                if (dims === 3)
                    return options.weighted ? x.sa_sim_new3_weighted(csr, p, s) : x.sa_sim_new3(csr, p, s);
                return options.weighted ? x.sa_sim_new_weighted(csr, p, s) : x.sa_sim_new(csr, p, s);
            });
        }
        finally {
            x.sa_csr_drop(csr);
        }
        if (handle === 0)
            throw new Error(lastError());
        const n = x.sa_sim_n(handle);
        let disposed = false;
        const live = () => {
            if (disposed)
                throw new Error('Simulation disposed');
            return handle;
        };
        const check = (ok) => {
            if (ok === 0)
                throw new Error(lastError());
        };
        let extra = { cohesion: 0, anchor: 0, collide: 0 };
        const pair = (px, py, f) => {
            if (px.length !== n || py.length !== n)
                throw new Error('one value per node is expected');
            check(withInputs([px, py], ([a, b]) => f(live(), a, b)));
        };
        const triple = (px, py, pz, f) => {
            if (px.length !== n || py.length !== n || pz.length !== n)
                throw new Error('one value per node is expected');
            check(withInputs([px, py, pz], ([a, b, c]) => f(live(), a, b, c)));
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
                const out = {
                    x: new Float32Array(x.memory.buffer, x.sa_sim_x(h), n).slice(),
                    y: new Float32Array(x.memory.buffer, x.sa_sim_y(h), n).slice(),
                };
                if (dims === 3)
                    out.z = new Float32Array(x.memory.buffer, x.sa_sim_z(h), n).slice();
                return out;
            },
            positionsInto(outX, outY, outZ) {
                const h = live();
                outX.set(new Float32Array(x.memory.buffer, x.sa_sim_x(h), n));
                outY.set(new Float32Array(x.memory.buffer, x.sa_sim_y(h), n));
                if (dims === 3 && outZ)
                    outZ.set(new Float32Array(x.memory.buffer, x.sa_sim_z(h), n));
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
                if (pz)
                    triple(px, py, pz, (h, a, b, c) => x.sa_sim_set_positions3(h, a, b, c, n));
                else
                    pair(px, py, (h, a, b) => x.sa_sim_set_positions(h, a, b, n));
            },
            setAnchors(px, py, pz) {
                if (pz)
                    triple(px, py, pz, (h, a, b, c) => x.sa_sim_set_anchors3(h, a, b, c, n));
                else
                    pair(px, py, (h, a, b) => x.sa_sim_set_anchors(h, a, b, n));
            },
            setGroups(groups) {
                if (groups.length !== n)
                    throw new Error('one value per node is expected');
                check(withInputs([groups], ([g]) => x.sa_sim_set_groups(live(), g, n)));
            },
            setForces(forces) {
                const next = { ...extra, ...forces };
                check(x.sa_sim_set_extra(live(), next.cohesion, next.anchor, next.collide));
                extra = next;
            },
            forces: () => ({ ...extra }),
            dispose() {
                if (!disposed)
                    x.sa_sim_drop(handle);
                disposed = true;
            },
        };
    };
    return {
        ...createMetrics({ exports: instance.exports, lastError, take }),
        ...communityApi(instance.exports),
        ...projectionApi(instance.exports, lastError),
        abiVersion: version,
        defaultForceParams,
        createSimulation,
        csrFromTriplets,
        transpose: (m) => apply(m, (h) => x.sa_csr_transpose(h)),
        symmetrize: (m) => apply(m, (h) => x.sa_csr_symmetrize(h)),
        rngSequence(seed, length) {
            const bytes = length * 4;
            const ptr = x.sa_alloc(bytes);
            if (ptr === 0)
                throw new Error('Engine out of memory');
            try {
                x.sa_rng_fill(seed >>> 0, ptr, length);
                return new Uint32Array(x.memory.buffer, ptr, length).slice();
            }
            finally {
                x.sa_free(ptr, bytes);
            }
        },
        memoryBytes: () => x.memory.buffer.byteLength,
    };
}
