import { beforeAll, describe, expect, it } from 'vitest';
import fc from 'fast-check';
import { readFileSync } from 'node:fs';
import { KernelPath, loadEmbedder, truncateIds, type Embedder } from '../src/embed';

const fixtures = new URL('../../crates/embed/tests/fixtures/', import.meta.url);

interface Reference {
	models: Record<string, { dir: string; config: string; pooling: 'cls' | 'mean'; maxTokens: number; cases: { ids: number[]; embedding: number[] }[] }>;
}
const reference = JSON.parse(readFileSync(new URL('reference.json', fixtures), 'utf8')) as Reference;
const model = (key: string) => {
	const m = reference.models[key]!;
	return {
		...m,
		weights: new Uint8Array(readFileSync(new URL(`${m.dir}/model.safetensors`, fixtures))),
		configJson: readFileSync(new URL(`${m.dir}/${m.config}`, fixtures), 'utf8'),
	};
};

const cosine = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		dot += a[i]! * b[i]!;
		na += a[i]! ** 2;
		nb += b[i]! ** 2;
	}
	return dot / Math.sqrt(na * nb);
};

let embedder: Embedder;

beforeAll(async () => {
	embedder = await loadEmbedder(readFileSync(new URL('../embed.wasm', import.meta.url)));
});

describe('loadEmbedder', () => {
	it('checks the ABI version', () => {
		expect(embedder.abiVersion).toBe(1);
	});

	it('refuses the engine module and bytes that are not WebAssembly', async () => {
		await expect(loadEmbedder(readFileSync(new URL('../engine.wasm', import.meta.url)))).rejects.toThrow(/embedding module/);
		await expect(loadEmbedder(new Uint8Array([1, 2, 3]))).rejects.toThrow();
	});

	it('needs no imports', () => {
		const module = new WebAssembly.Module(readFileSync(new URL('../embed.wasm', import.meta.url)));
		expect(WebAssembly.Module.imports(module)).toEqual([]);
	});
});

describe('Q8_0 x Q8 kernel in WebAssembly', () => {
	it('gives exactly the naive reference on every path, ragged shapes included', () => {
		fc.assert(
			fc.property(
				fc.integer({ min: 1, max: 70 }),
				fc.integer({ min: 1, max: 21 }),
				fc.integer({ min: 1, max: 6 }),
				fc.integer({ min: 0, max: 2 ** 31 - 1 }),
				(m, n, kb, seed) => {
					const k = 32 * kb;
					let s = seed;
					const rnd = (): number => {
						s = (Math.imul(s, 1103515245) + 12345) >>> 0;
						return (s / 2 ** 32) * 2 - 1;
					};
					const xs = Float32Array.from({ length: m * k }, () => rnd() * 3);
					const w = embedder.q8Quantize(Float32Array.from({ length: n * k }, () => rnd()), n, k);
					const ref = embedder.q8Matmul(xs, m, w, n, k, KernelPath.reference);
					expect(embedder.q8Matmul(xs, m, w, n, k, KernelPath.fastest)).toEqual(ref);
					expect(embedder.q8Matmul(xs, m, w, n, k, KernelPath.portable)).toEqual(ref);
				},
			),
			{ numRuns: 60 },
		);
	});

	it('rejects matrices that are not Q8_0', () => {
		expect(() => embedder.q8Quantize(new Float32Array(40), 1, 40)).toThrow(/multiple of 32/);
		expect(() => embedder.q8Matmul(new Float32Array(32), 1, new Uint8Array(10), 1, 32)).toThrow(/Q8_0/);
	});
});

describe('tiny encoders against the float64 reference', () => {
	for (const key of Object.keys(reference.models)) {
		it(`${key}: f32 weights match`, () => {
			const f = model(key);
			const m = embedder.createModel(f.weights, f.configJson, { linear: 'f32', q8Attention: false, quantize: false });
			try {
				expect(m.dims).toBe(32);
				expect(m.info.pooling).toBe(f.pooling);
				for (const c of f.cases) {
					const v = m.embed(Uint32Array.from(c.ids));
					const err = Math.max(...Array.from(v, (x, i) => Math.abs(x - c.embedding[i]!)));
					expect(err).toBeLessThan(2e-5);
				}
			} finally {
				m.dispose();
			}
		});

		it(`${key}: Q8 products stay close`, () => {
			const f = model(key);
			const m = embedder.createModel(f.weights, f.configJson);
			try {
				expect(m.info.linear).toBe('q8');
				for (const c of f.cases) expect(cosine(m.embed(Uint32Array.from(c.ids)), c.embedding)).toBeGreaterThan(0.999);
			} finally {
				m.dispose();
			}
		});
	}
});

describe('embedding models', () => {
	it('refuse or truncate long inputs, with a report', () => {
		const f = model('tiny-bert');
		const m = embedder.createModel(f.weights, f.configJson);
		try {
			const long = Uint32Array.from({ length: m.maxTokens + 4 }, (_, i) => i % 50);
			expect(() => m.embed(long)).toThrow(new RegExp(`${m.maxTokens}`));
			const r = m.embedTruncating(long);
			expect(r).toMatchObject({ truncated: true, inputTokens: m.maxTokens + 4, usedTokens: m.maxTokens });
			expect(r.vector).toEqual(m.embed(truncateIds(long, m.maxTokens)));
			expect(m.embedTruncating(long.subarray(0, 3))).toMatchObject({ truncated: false, usedTokens: 3 });
		} finally {
			m.dispose();
		}
	});

	it('report bad inputs as errors', () => {
		const f = model('tiny-modernbert');
		expect(() => embedder.createModel(new Uint8Array([1, 2, 3]), f.configJson)).toThrow(/GGUF or safetensors/);
		expect(() => embedder.createModel(f.weights, f.configJson, { maxTokens: 'x' } as never)).toThrow(/options/);
		const m = embedder.createModel(f.weights, f.configJson);
		expect(() => m.embed(new Uint32Array(0))).toThrow(/no token ids/);
		expect(() => m.embed(Uint32Array.of(1, 99))).toThrow(/vocabulary/);
		m.dispose();
		expect(() => m.embed(Uint32Array.of(1))).toThrow(/disposed/);
		m.dispose(); // twice is harmless
	});

	it('free their memory on dispose', () => {
		const f = model('tiny-modernbert');
		const before = embedder.heapBytes();
		const m = embedder.createModel(f.weights, f.configJson);
		m.embed(Uint32Array.of(1, 2, 3, 4, 5, 6, 7, 8));
		expect(m.modelBytes()).toBeGreaterThan(0);
		expect(embedder.heapBytes()).toBeGreaterThan(before);
		m.dispose();
		expect(embedder.heapBytes()).toBe(before);
		// Repeated loads reuse the freed memory instead of growing it.
		const size = embedder.memoryBytes();
		for (let i = 0; i < 20; i++) embedder.createModel(f.weights, f.configJson).dispose();
		expect(embedder.memoryBytes()).toBe(size);
		expect(embedder.heapBytes()).toBe(before);
	});

	it('free the weights when loading fails', () => {
		const f = model('tiny-bert');
		const before = embedder.heapBytes();
		expect(() => embedder.createModel(f.weights, '{"model_type": "gpt2"}')).toThrow(/unsupported/);
		// Only the error message (a few bytes) stays allocated, not the 43 KB of weights.
		expect(Math.abs(embedder.heapBytes() - before)).toBeLessThan(256);
	});
});

describe('truncateIds', () => {
	it('keeps the first max - 1 ids and the last one', () => {
		expect(Array.from(truncateIds(Uint32Array.of(0, 1, 2, 3, 4, 9), 4))).toEqual([0, 1, 2, 9]);
		expect(Array.from(truncateIds(Uint32Array.of(0, 1), 4))).toEqual([0, 1]);
	});
});
