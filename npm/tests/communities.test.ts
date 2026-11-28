import { beforeAll, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { loadEngine, type CsrMatrix, type Engine } from '../src/index';

const fixtures = new URL('../../crates/engine/tests/fixtures/', import.meta.url);
const json = (name: string) => JSON.parse(readFileSync(new URL(name, fixtures), 'utf8'));
const reference = json('communities-reference.json');
const native = json('native-results.json');

let engine: Engine;
beforeAll(async () => {
	engine = await loadEngine(readFileSync(new URL('../engine.wasm', import.meta.url)));
});

const graph = (n: number, edges: [number, number][], weights?: number[]): CsrMatrix =>
	engine.symmetrize(
		engine.csrFromTriplets(
			n,
			Uint32Array.from(edges, (e) => e[0]),
			Uint32Array.from(edges, (e) => e[1]),
			weights ? Float32Array.from(weights) : new Float32Array(edges.length).fill(1),
		),
	);

const karate = (weighted = false): CsrMatrix => graph(34, reference.karate.edges, weighted ? reference.karate.weights : undefined);

const lfr = (file: string): { g: CsrMatrix; truth: number[] } => {
	const lines = gunzipSync(readFileSync(new URL(file, fixtures)))
		.toString('utf8')
		.split('\n')
		.filter((l) => l && !l.startsWith('#'));
	const n = Number(lines[0]!.slice(2));
	const truth = lines[2]!.split(' ').map(Number);
	const edges = lines.slice(4).map((l) => l.split(' ').map(Number) as [number, number]);
	return { g: graph(n, edges), truth };
};

describe('Leiden in WebAssembly', () => {
	it('reaches the known optimum of the karate club', () => {
		const g = karate();
		for (let seed = 0; seed < 5; seed++) {
			const p = engine.leiden(g, { seed });
			expect(p.quality).toBeGreaterThanOrEqual(0.415);
			expect(p.stable).toBe(true);
			expect(engine.modularity(g, p.membership)).toBe(p.quality);
		}
	});

	it('finds the two factions at resolution 0.5', () => {
		const p = engine.leiden(karate(), { resolution: 0.5 });
		expect(p.clusterCount).toBe(2);
		expect(engine.ari(p.membership, reference.karate.factions)).toBeGreaterThanOrEqual(0.77);
	});

	it('exposes its defaults', () => {
		expect(engine.defaultLeidenOptions()).toEqual({
			objective: 'modularity',
			resolution: 1,
			theta: 0.01,
			maxIterations: 0,
			seed: 0,
			minSize: 0,
			runs: 10,
		});
	});

	it('warm-starts, keeps fixed nodes and merges small clusters', () => {
		const g = karate();
		const optimum: number[] = reference.karate.partitions.optimum4;
		const warm = engine.leiden(g, { initialMembership: optimum, seed: 3 });
		expect(engine.ari(warm.membership, optimum)).toBe(1);
		expect(warm.iterations).toBe(1);
		const fixed = new Array(34).fill(false);
		fixed[0] = fixed[33] = true;
		const together = optimum.map(() => 0);
		const p = engine.leiden(g, { initialMembership: together, fixed });
		expect(p.membership[0]).toBe(p.membership[33]);
		const big = engine.leiden(g, { minSize: 12 });
		expect(Math.min(...Array.from({ length: big.clusterCount }, (_, k) => big.membership.filter((c) => c === k).length))).toBeGreaterThanOrEqual(12);
		const merged = engine.mergeSmallClusters(g, optimum, 12);
		expect(merged.count).toBeLessThan(4);
	});

	it('reports invalid input', () => {
		const directed = engine.csrFromTriplets(2, Uint32Array.of(0), Uint32Array.of(1), Float32Array.of(1));
		expect(() => engine.leiden(directed)).toThrow(/symmetric/);
		expect(() => engine.leiden(karate(), { resolution: -1 })).toThrow(/resolution/);
		expect(() => engine.leiden(karate(), { maxIterations: 1.5 })).toThrow(/maxIterations/);
		expect(() => engine.leiden(karate(), { fixed: [true] })).toThrow(/fixed/);
		expect(() => engine.hierarchy(karate(), [2, 1])).toThrow(/increase/);
		expect(() => engine.modularity(karate(), [0, 1])).toThrow(/membership/);
		expect(() => engine.ari([0], [0, 1])).toThrow(/same length/);
	});

	it('does not leak memory', () => {
		const g = karate();
		engine.consensus(g, { runs: 3 });
		const before = engine.memoryBytes();
		for (let i = 0; i < 300; i++) {
			engine.leiden(g, { seed: i });
			engine.consensus(g, { runs: 3, seed: i });
			engine.conductance(g, reference.karate.factions);
		}
		expect(engine.memoryBytes()).toBeLessThanOrEqual(before + 1024 * 1024);
	});
});

describe('quality and agreement in WebAssembly', () => {
	it('match networkx and scikit-learn', () => {
		for (const c of reference.karate.quality) {
			const g = karate(c.weighted);
			const p = reference.karate.partitions[c.partition];
			expect(engine.modularity(g, p, c.resolution)).toBeCloseTo(c.modularity, 13);
			expect(engine.cpmQuality(g, p, c.cpm_resolution)).toBeCloseTo(c.cpm, 10);
		}
		for (const c of reference.partition_agreement) {
			expect(engine.ari(c.a, c.b)).toBeCloseTo(c.ari, 14);
			expect(engine.ami(c.a, c.b)).toBeCloseTo(c.ami_arithmetic, 11);
			expect(engine.ami(c.a, c.b, 'max')).toBeCloseTo(c.ami_max, 11);
		}
		const phi = engine.conductance(karate(), reference.karate.factions);
		expect(Array.from(phi)).toEqual(reference.karate.conductance.factions.unweighted.map((x: number) => expect.closeTo(x, 13)));
	});

	it('label connected components by smallest node', () => {
		const g = graph(6, [
			[4, 5],
			[0, 3],
			[3, 1],
		]);
		const c = engine.connectedComponents(g);
		expect(c.count).toBe(3);
		expect(Array.from(c.labels)).toEqual([0, 0, 1, 0, 2, 2]);
	});
});

describe('native and WebAssembly results are identical', () => {
	const options = [
		['karate seed 0', () => karate(), {}],
		['karate seed 5 gamma 0.5', () => karate(), { seed: 5, resolution: 0.5 }],
		['weighted karate cpm', () => karate(true), { objective: 'cpm' as const, resolution: 0.8, seed: 3 }],
		['lfr 0.5 seed 7', () => lfr('lfr-mu0.50.txt.gz').g, { seed: 7 }],
		['hard lfr seed 2 theta 0.5', () => lfr('lfr-nominal-mu0.5.txt.gz').g, { seed: 2, theta: 0.5 }],
		['hard lfr min size 40', () => lfr('lfr-nominal-mu0.5.txt.gz').g, { seed: 4, minSize: 40 }],
	] as const;

	it.each(options)('Leiden: %s', (name, g, o) => {
		const expected = native.leiden.find((c: { name: string }) => c.name === name);
		const p = engine.leiden(g(), o);
		expect(Array.from(p.membership)).toEqual(expected.membership);
		expect(p.quality).toBe(expected.quality);
		expect(p.iterations).toBe(expected.iterations);
	});

	it('warm start', () => {
		const p = engine.leiden(karate(), { seed: 1, initialMembership: reference.karate.partitions.optimum4.slice(0, 30) });
		expect(Array.from(p.membership)).toEqual(native.warm.membership);
		expect(p.quality).toBe(native.warm.quality);
	});

	it('consensus with stabilities', () => {
		const c = engine.consensus(lfr('lfr-nominal-mu0.5.txt.gz').g, { seed: 9, runs: 10 });
		expect(Array.from(c.membership)).toEqual(native.consensus.membership);
		expect(c.quality).toBe(native.consensus.quality);
		expect(Array.from(c.clusterStability)).toEqual(native.consensus.clusterStability);
		expect(Array.from(c.nodeStability)).toEqual(native.consensus.nodeStability);
	});

	it('hierarchy', () => {
		const h = engine.hierarchy(karate(), [0.5, 1, 2], { runs: 5 });
		expect(h).toHaveLength(3);
		h.forEach((level, l) => {
			const e = native.hierarchy[l];
			expect(Array.from(level.membership)).toEqual(e.membership);
			expect(level.quality).toBe(e.quality);
			expect(Array.from(level.clusterStability)).toEqual(e.clusterStability);
			expect(Array.from(level.parent)).toEqual(e.parent);
			expect(Array.from(level.parentOverlap)).toEqual(e.parentOverlap);
		});
		expect(h[0]!.parent).toHaveLength(0);
	});

	it('agreement measures', () => {
		const { g, truth } = lfr('lfr-mu0.50.txt.gz');
		const p = engine.leiden(g);
		const { factions, partitions } = reference.karate;
		expect(engine.ari(factions, partitions.optimum4)).toBe(native.agreement.ariKarate);
		expect(engine.ami(factions, partitions.optimum4)).toBe(native.agreement.amiKarate);
		expect(engine.ari(p.membership, truth)).toBe(native.agreement.ariLfr);
		expect(engine.ami(p.membership, truth, 'max')).toBe(native.agreement.amiLfrMax);
	});
});
