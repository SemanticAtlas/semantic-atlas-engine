import { beforeAll, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { loadEngine, type Engine } from '../src/index';

let engine: Engine;

const ref = JSON.parse(readFileSync(new URL('../../crates/engine/tests/fixtures/projections-native.json', import.meta.url), 'utf8'));
const { n, dims, k } = ref.inputs as { n: number; dims: number; k: number };
const vectors = Float32Array.from(ref.inputs.vectors as number[]);
const same = (a: Float32Array, b: number[]): void => {
	expect(Array.from(a)).toEqual(Array.from(Float32Array.from(b)));
};

beforeAll(async () => {
	engine = await loadEngine(readFileSync(new URL('../engine.wasm', import.meta.url)));
});

describe('native and WebAssembly projections are identical', () => {
	it('pca, t-SNE (2D and 3D), UMAP, PaCMAP, Procrustes, quality and placement', () => {
		const knn = engine.knnGraph(vectors, n, dims, k);
		const init = engine.pca(vectors, n, dims, 2, 3);
		same(init, ref.pca);
		const t = engine.tsne(knn, { init, iterations: 300, seed: 5 });
		same(t, ref.tsne);
		same(engine.tsne(knn, { outDims: 3, iterations: 100, seed: 5 }), ref.tsne3);
		same(engine.umap(knn, { init, epochs: 100, seed: 5 }), ref.umap);
		same(engine.pacmap(vectors, n, dims, { iterations: 200, seed: 5 }), ref.pacmap);
		same(engine.procrustes(init, t, n, 2), ref.procrustes);
		const q = engine.projectionQuality(vectors, n, dims, t, 2, { k: 10, sample: 30, seed: 7 });
		expect([q.trustworthiness, q.continuity, q.knnPreservation, q.evaluated]).toEqual(ref.quality);
		const placed = Uint8Array.from({ length: n }, (_, i) => (i % 4 !== 0 ? 1 : 0));
		same(engine.placeAmong(knn, 2, t, placed, 9), ref.placed);
	});
});

describe('projection API', () => {
	it('maps are deterministic and keep neighbourhoods', () => {
		const knn = engine.knnGraph(vectors, n, dims, k);
		const init = engine.pca(vectors, n, dims);
		const a = engine.umap(knn.directed, { init, seed: 1 });
		expect(engine.umap(knn, { init, seed: 1 })).toEqual(a);
		expect(engine.projectionQuality(vectors, n, dims, a, 2).trustworthiness).toBeGreaterThan(0.85);
	});

	it('a warm start starts from the previous map as it is (no rescaling)', () => {
		const knn = engine.knnGraph(vectors, n, dims, k);
		const first = engine.tsne(knn, { init: engine.pca(vectors, n, dims), seed: 1 });
		expect(engine.tsne(knn, { init: first, warmStart: true, iterations: 0 })).toEqual(first);
		expect(engine.umap(knn, { init: first, warmStart: true, epochs: 0 }).length).toBe(2 * n);
		const warm = engine.tsne(knn, { init: first, warmStart: true, seed: 1 });
		expect(engine.projectionQuality(vectors, n, dims, warm, 2).trustworthiness).toBeGreaterThan(0.85);
	});

	it('reports invalid input', () => {
		const knn = engine.knnGraph(vectors, n, dims, k);
		expect(() => engine.tsne(knn, { init: new Float32Array(3) })).toThrow(/init/);
		expect(() => engine.umap(knn, { warmStart: true })).toThrow(/warm start needs init/);
		expect(() => engine.pca(vectors, n, dims, 4)).toThrow(/out_dims/);
		expect(() => engine.projectionQuality(vectors, n, dims, new Float32Array(2 * n), 2, { k: 50 })).toThrow(/k must be/);
		expect(() => engine.procrustes(new Float32Array(2), new Float32Array(2), 1, 2, new Float32Array([0]))).toThrow(/weight/);
	});
});
