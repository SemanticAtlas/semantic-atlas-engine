import { beforeAll, describe, expect, it } from 'vitest';
import fc from 'fast-check';
import { readFileSync } from 'node:fs';
import { loadEngine, type CsrMatrix, type Engine } from '../src/index';

let engine: Engine;

const fixture = (name: string): any =>
	JSON.parse(readFileSync(new URL(`../../crates/engine/tests/fixtures/${name}`, import.meta.url), 'utf8'));

beforeAll(async () => {
	engine = await loadEngine(readFileSync(new URL('../engine.wasm', import.meta.url)));
});

const plain = (m: CsrMatrix) => ({ n: m.n, offsets: Array.from(m.offsets), targets: Array.from(m.targets), weights: Array.from(m.weights) });
const csr = (m: { n: number; offsets: number[]; targets: number[]; weights: number[] }): CsrMatrix => ({
	n: m.n,
	offsets: Uint32Array.from(m.offsets),
	targets: Uint32Array.from(m.targets),
	weights: Float32Array.from(m.weights),
});

describe('native and WebAssembly results are identical', () => {
	const ref = fixture('metrics-native.json');
	const inp = ref.inputs;
	const vectors = Float32Array.from(inp.vectors as number[]);
	const labels = Uint32Array.from(inp.labels as number[]);

	it('kNN lists and graphs, with both kernels', () => {
		for (const portable of [false, true]) {
			const g = engine.knnGraph(vectors, inp.n, inp.dims, inp.k, { portable });
			expect(g.k).toBe(ref.knn.k);
			expect(Array.from(g.neighbours)).toEqual(ref.knn.ids);
			expect(Array.from(g.similarities)).toEqual(ref.knn.sims);
			expect(plain(g.directed)).toEqual(ref.knn.directed);
			expect(plain(g.symmetric)).toEqual(ref.knn.union);
		}
		const m = engine.knnGraph(vectors, inp.n, inp.dims, inp.k, { symmetrize: 'mutual' });
		expect(plain(m.symmetric)).toEqual(ref.knn.mutual);
	});

	it('similarity distribution, near duplicates, isolation, hubness and corrections', () => {
		const dist = engine.similarityCentiles(vectors, inp.n, inp.dims, { pairs: inp.pairs, seed: inp.pairsSeed });
		expect(dist.exhaustive).toBe(false);
		expect(Array.from(dist.sample)).toEqual(ref.distribution.sample);
		expect(Array.from(dist.centiles)).toEqual(ref.distribution.centiles);
		expect(Array.from(dist.centilesOf(Float32Array.from(inp.probes as number[])))).toEqual(ref.distribution.probes);
		expect(dist.centileOf(inp.probes[2])).toBe(ref.distribution.probes[2]);

		const knn = engine.knnGraph(vectors, inp.n, inp.dims, inp.k);
		const dups = engine.nearDuplicates(knn, dist, { centile: inp.nearCentile, floor: inp.nearFloor });
		expect(dups.threshold).toBe(ref.nearDuplicates.threshold);
		expect(dups.pairs.map((p) => [p.a, p.b, p.similarity])).toEqual(ref.nearDuplicates.pairs);
		expect(Array.from(engine.isolation(knn))).toEqual(ref.isolation);

		const h = engine.hubness(knn);
		expect(Array.from(h.counts)).toEqual(ref.hubness.counts);
		expect([h.skewness, h.mean, h.std, h.max, h.antihubs]).toEqual([ref.hubness.skewness, ref.hubness.mean, ref.hubness.std, ref.hubness.max, ref.hubness.antihubs]);

		const candidates = engine.knnGraph(vectors, inp.n, inp.dims, inp.candidates);
		for (const c of ref.corrections) {
			const got = engine.correctHubs(candidates, inp.k, c.method);
			expect(plain(got.directed)).toEqual(c.directed);
			expect(plain(got.symmetric)).toEqual(c.symmetric);
		}
	});

	it('centralities, structure, roles and silhouette', () => {
		const union = csr(ref.knn.union);
		const mutual = csr(ref.knn.mutual);
		const d = engine.degrees(union);
		expect([Array.from(d.inDegree), Array.from(d.outDegree), Array.from(d.inStrength), Array.from(d.outStrength)]).toEqual([
			ref.degrees.in,
			ref.degrees.out,
			ref.degrees.inStrength,
			ref.degrees.outStrength,
		]);
		const pr = engine.pagerank(union);
		expect(Array.from(pr.scores)).toEqual(ref.pagerank.scores);
		expect(pr.iterations).toBe(ref.pagerank.iterations);
		const pp = engine.pagerank(csr(ref.knn.directed), { personalization: Float64Array.from(inp.personalization as number[]) });
		expect(Array.from(pp.scores)).toEqual(ref.pagerankPersonalized.scores);
		expect(Array.from(engine.betweenness(union))).toEqual(ref.betweenness);
		expect(Array.from(engine.betweenness(csr(inp.distance), { weighted: true }))).toEqual(ref.betweennessWeighted);
		expect(Array.from(engine.betweenness(union, { sources: inp.sources, seed: inp.sourcesSeed }))).toEqual(ref.betweennessSampled);
		expect(Array.from(engine.coreNumbers(union))).toEqual(ref.coreNumbers);
		expect(Array.from(engine.articulationPoints(mutual))).toEqual(ref.articulationPoints);
		expect(engine.bridges(mutual)).toEqual(ref.bridges);
		const r = engine.roles(union, labels, { weighted: true });
		expect(Array.from(r.participation)).toEqual(ref.roles.participation);
		expect(Array.from(r.withinModuleZ)).toEqual(ref.roles.withinModuleZ);
		expect(Array.from(r.roles)).toEqual(ref.roles.roles);
		expect(Array.from(r.simpleRoles)).toEqual(ref.roles.simpleRoles);
		const s = engine.silhouette(vectors, inp.n, inp.dims, labels);
		expect([Array.from(s.values), Array.from(s.clusters), s.mean]).toEqual([ref.silhouette.values, ref.silhouette.clusters, ref.silhouette.mean]);
		const ss = engine.silhouette(vectors, inp.n, inp.dims, labels, { sample: inp.silhouetteSample, seed: inp.silhouetteSeed });
		expect(Array.from(ss.nodes)).toEqual(ref.silhouetteSampled.nodes);
		expect(Array.from(ss.values)).toEqual(ref.silhouetteSampled.values);
		expect(Array.from(ss.clusterSizes)).toEqual(ref.silhouetteSampled.clusterSizes);
		expect(ss.mean).toBe(ref.silhouetteSampled.mean);
	});
});

describe('networkx 2.8.8 references', () => {
	const refs = fixture('graph-references.json');

	const build = (c: any, weighted: boolean): CsrMatrix => {
		const r: number[] = [];
		const t: number[] = [];
		const w: number[] = [];
		for (const [a, b, x] of c.edges as [number, number, number][]) {
			const v = weighted ? x : 1;
			r.push(a);
			t.push(b);
			w.push(v);
			if (!c.directed && a !== b) {
				r.push(b);
				t.push(a);
				w.push(v);
			}
		}
		return engine.csrFromTriplets(c.n, Uint32Array.from(r), Uint32Array.from(t), Float32Array.from(w));
	};
	const maxDiff = (a: Float64Array, b: number[]) => Math.max(0, ...Array.from(a, (x, i) => Math.abs(x - b[i]!)));

	it('PageRank within 1e-6 and betweenness within 1e-9', () => {
		for (const c of refs.cases) {
			const g = build(c, false);
			expect(maxDiff(engine.pagerank(g, { weighted: false, tolerance: 1e-13, maxIterations: 100000 }).scores, c.pagerank)).toBeLessThan(1e-6);
			expect(maxDiff(engine.betweenness(g, { directed: c.directed }), c.betweenness)).toBeLessThan(1e-9);
			expect(maxDiff(engine.betweenness(g, { directed: c.directed, normalized: false }), c.betweenness_raw)).toBeLessThan(1e-9);
			if (c.weighted) {
				const gw = build(c, true);
				expect(maxDiff(engine.pagerank(gw, { tolerance: 1e-13, maxIterations: 100000 }).scores, c.pagerank_weighted)).toBeLessThan(1e-6);
				expect(maxDiff(engine.betweenness(gw, { directed: c.directed, weighted: true }), c.betweenness_weighted)).toBeLessThan(1e-9);
			}
			if (c.personalization) {
				const pr = engine.pagerank(g, { weighted: false, tolerance: 1e-13, maxIterations: 100000, personalization: Float64Array.from(c.personalization) });
				expect(maxDiff(pr.scores, c.pagerank_personalized)).toBeLessThan(1e-6);
			}
		}
	});

	it('core numbers, articulation points, bridges and roles', () => {
		for (const c of refs.cases.filter((c: any) => !c.directed)) {
			const g = build(c, false);
			expect(Array.from(engine.coreNumbers(g))).toEqual(c.core_numbers);
			expect(Array.from(engine.articulationPoints(g))).toEqual(c.articulation_points);
			expect(engine.bridges(g)).toEqual(c.bridges);
			if (c.labels) {
				const r = engine.roles(g, Uint32Array.from(c.labels));
				expect(maxDiff(r.participation, c.participation)).toBeLessThan(1e-12);
				expect(maxDiff(r.withinModuleZ, c.within_module_z)).toBeLessThan(1e-12);
				expect(Array.from(r.roles)).toEqual(c.roles);
			}
		}
	});
});

/** Dot product in the engine's canonical order, in single precision. */
const dot = (v: Float32Array, i: number, j: number, dims: number): number => {
	const f = Math.fround;
	const lanes = [0, 0, 0, 0];
	const chunks = Math.floor(dims / 4);
	for (let c = 0; c < chunks; c++) {
		for (let l = 0; l < 4; l++) lanes[l] = f(lanes[l]! + f(v[i * dims + 4 * c + l]! * v[j * dims + 4 * c + l]!));
	}
	let s = f(f(lanes[0]! + lanes[1]!) + f(lanes[2]! + lanes[3]!));
	for (let t = 4 * chunks; t < dims; t++) s = f(s + f(v[i * dims + t]! * v[j * dims + t]!));
	return s;
};

describe('kNN graph', () => {
	it('equals a naive JavaScript search, ties included', () => {
		fc.assert(
			fc.property(
				fc.integer({ min: 1, max: 30 }),
				fc.integer({ min: 1, max: 13 }),
				fc.integer({ min: 1, max: 8 }),
				fc.infiniteStream(fc.integer({ min: -2, max: 2 })),
				(n, dims, k, values) => {
					const it = values[Symbol.iterator]();
					const v = Float32Array.from({ length: n * dims }, () => it.next().value as number);
					const g = engine.knnGraph(v, n, dims, k);
					const kk = Math.min(k, n - 1);
					expect(g.k).toBe(kk);
					for (let i = 0; i < n; i++) {
						const row = [...Array(n).keys()]
							.filter((j) => j !== i)
							.map((j) => [dot(v, i, j, dims), j] as const)
							.sort((a, b) => b[0] - a[0] || a[1] - b[1])
							.slice(0, kk);
						expect(Array.from(g.neighbours.subarray(i * kk, (i + 1) * kk))).toEqual(row.map((e) => e[1]));
						expect(Array.from(g.similarities.subarray(i * kk, (i + 1) * kk))).toEqual(row.map((e) => e[0]));
					}
				},
			),
			{ numRuns: 60 },
		);
	});

	it('uses the default k and reports invalid input', () => {
		expect([engine.defaultK(10), engine.defaultK(100), engine.defaultK(10000)]).toEqual([5, 10, 15]);
		const v = new Float32Array(400).map((_, i) => Math.sin(i));
		expect(engine.knnGraph(v, 100, 4).k).toBe(10);
		expect(() => engine.knnGraph(v, 100, 3)).toThrow(/expected 300/);
		expect(() => engine.knnGraph(Float32Array.of(1, Number.NaN), 1, 2)).toThrow(/finite/);
		expect(() => engine.knnGraph(v, 100, 4, 0)).toThrow(/positive/);
	});
});

describe('errors and memory', () => {
	it('report invalid input with the engine message', () => {
		const asym = engine.csrFromTriplets(3, Uint32Array.of(0, 1), Uint32Array.of(1, 2), Float32Array.of(1, 1));
		expect(() => engine.betweenness(asym)).toThrow(/symmetric/);
		expect(() => engine.pagerank(asym, { damping: 2 })).toThrow(/damping/);
		expect(() => engine.roles(asym, Uint32Array.of(0, 1))).toThrow(/labels/);
		expect(() => engine.roles(asym, Uint32Array.of(0, 1, 9))).toThrow(/below n/);
		const v = Float32Array.of(1, 0, 0, 1);
		expect(() => engine.silhouette(v, 2, 2, Uint32Array.of(0, 0))).toThrow(/two non-empty clusters/);
		expect(() => engine.similarityCentiles(v.subarray(0, 2), 1, 2)).toThrow(/two vectors/);
		expect(() => engine.correctHubs(asym, 1, 'other' as never)).toThrow(/unknown/);
	});

	it('do not leak memory across many calls', () => {
		const v = new Float32Array(200 * 16).map((_, i) => Math.cos(i * 0.37));
		const labels = Uint32Array.from({ length: 200 }, (_, i) => i % 5);
		const run = () => {
			const g = engine.knnGraph(v, 200, 16, 8);
			engine.pagerank(g.symmetric);
			engine.betweenness(g.symmetric, { sources: 10 });
			engine.hubness(g);
			engine.correctHubs(g, 4, 'localScaling');
			engine.silhouette(v, 200, 16, labels);
			engine.similarityCentiles(v, 200, 16, { pairs: 1000 }).centileOf(0.5);
		};
		run();
		const before = engine.memoryBytes();
		for (let i = 0; i < 200; i++) run();
		expect(engine.memoryBytes()).toBeLessThanOrEqual(before + 1024 * 1024);
	});
});
