import { beforeAll, describe, expect, it } from 'vitest';
import fc from 'fast-check';
import { readFileSync } from 'node:fs';
import { loadEngine, type Engine } from '../src/index';

let engine: Engine;

beforeAll(async () => {
	engine = await loadEngine(readFileSync(new URL('../engine.wasm', import.meta.url)));
});

describe('loadEngine', () => {
	it('checks the ABI version', () => {
		expect(engine.abiVersion).toBe(1);
	});

	it('refuses bytes that are not WebAssembly', async () => {
		await expect(loadEngine(new Uint8Array([1, 2, 3]))).rejects.toThrow();
	});
});

describe('random numbers', () => {
	it('match the reference xoshiro128** sequence of the TypeScript core', () => {
		expect(Array.from(engine.rngSequence(42, 4))).toEqual([660444221, 3652823732, 77672526, 910233633]);
		expect(Array.from(engine.rngSequence(-1, 2))).toEqual([4104197751, 1825856343]);
	});
});

describe('CSR matrices', () => {
	it('merge duplicates and sort rows', () => {
		const m = engine.csrFromTriplets(3, Uint32Array.of(0, 0, 0, 2), Uint32Array.of(1, 1, 2, 0), Float32Array.of(2, 1, 1, 1));
		expect(m.n).toBe(3);
		expect(Array.from(m.offsets)).toEqual([0, 2, 2, 3]);
		expect(Array.from(m.targets)).toEqual([1, 2, 0]);
		expect(Array.from(m.weights)).toEqual([3, 1, 1]);
	});

	it('report invalid input as an error with its message', () => {
		expect(() => engine.csrFromTriplets(2, Uint32Array.of(0), Uint32Array.of(5), Float32Array.of(1))).toThrow(/out of range/);
		expect(() => engine.csrFromTriplets(2, Uint32Array.of(0), Uint32Array.of(1), Float32Array.of(Number.NaN))).toThrow(/finite/);
		expect(() => engine.csrFromTriplets(2, Uint32Array.of(0, 1), Uint32Array.of(1), Float32Array.of(1))).toThrow(/same length/);
	});

	it('symmetrize and transpose', () => {
		const m = engine.csrFromTriplets(2, Uint32Array.of(0, 1, 1), Uint32Array.of(1, 1, 0), Float32Array.of(2, 5, 3));
		const s = engine.symmetrize(m);
		expect(Array.from(s.offsets)).toEqual([0, 1, 2]);
		expect(Array.from(s.weights)).toEqual([5, 5]);
		const t = engine.transpose(m);
		expect(Array.from(t.targets)).toEqual([1, 0, 1]);
	});

	it('do not leak memory across many calls', () => {
		const before = engine.memoryBytes();
		for (let i = 0; i < 2000; i++) {
			engine.symmetrize(engine.csrFromTriplets(50, new Uint32Array(200).fill(1), new Uint32Array(200).fill(2), new Float32Array(200).fill(1)));
		}
		expect(engine.memoryBytes()).toBeLessThanOrEqual(before + 1024 * 1024);
	});

	it('agree with a plain JavaScript reference on random graphs', () => {
		fc.assert(
			fc.property(
				fc.integer({ min: 1, max: 40 }).chain((n) =>
					fc.tuple(fc.constant(n), fc.array(fc.tuple(fc.nat(n - 1), fc.nat(n - 1), fc.integer({ min: 1, max: 9 })), { maxLength: 150 })),
				),
				([n, edges]) => {
					const m = engine.csrFromTriplets(
						n,
						Uint32Array.from(edges.map((e) => e[0])),
						Uint32Array.from(edges.map((e) => e[1])),
						Float32Array.from(edges.map((e) => e[2])),
					);
					const expected = new Map<string, number>();
					for (const [a, b, w] of edges) expected.set(`${a},${b}`, (expected.get(`${a},${b}`) ?? 0) + w);
					const got = new Map<string, number>();
					for (let i = 0; i < n; i++) {
						for (let k = m.offsets[i]!; k < m.offsets[i + 1]!; k++) got.set(`${i},${m.targets[k]}`, m.weights[k]!);
					}
					expect(got).toEqual(expected);
				},
			),
		);
	});
});
