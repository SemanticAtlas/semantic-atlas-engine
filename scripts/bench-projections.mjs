// Quality and speed of the projections of engine.wasm in Node (one thread), through the
// TypeScript loader, on a file of L2-normalised f32 vectors: by default the 480 x 384 vectors of
// spike S3 of semantic-atlas-core (not versioned; the script says so and stops when absent).
// Also measures how far the old points move when 5 % of points are added and the map is
// recomputed from the previous one (warm start, new points placed among their neighbours,
// Procrustes alignment).
//
//   node scripts/bench-projections.mjs [--vectors path] [--dims 384] [--cpu 0]
//
// Needs npm/engine.wasm (scripts/build-wasm.sh) and npm/dist (cd npm && npm run build).
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const ROOT = new URL('..', import.meta.url).pathname;
const arg = (name, def) => {
	const i = process.argv.indexOf(name);
	return i < 0 ? def : process.argv[i + 1];
};
const cpu = arg('--cpu', null);
if (cpu !== null && !process.env.SA_BENCH_PINNED) {
	const args = process.argv.slice(1).filter((a, i, all) => a !== '--cpu' && all[i - 1] !== '--cpu');
	const r = spawnSync('taskset', ['-c', cpu, process.execPath, ...args], { stdio: 'inherit', env: { ...process.env, SA_BENCH_PINNED: '1' } });
	process.exit(r.status ?? 1);
}
const path = arg('--vectors', join(ROOT, '../semantic-atlas-core/spikes/s3-clusters/vectors.bin'));
const dims = Number(arg('--dims', 384));
if (!existsSync(path)) {
	console.log(`${path} not found: skipped`);
	process.exit(0);
}
const bytes = readFileSync(path);
const vectors = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
const n = vectors.length / dims;
const { loadEngine } = await import(join(ROOT, 'npm/dist/index.js'));
const engine = await loadEngine(readFileSync(join(ROOT, 'npm/engine.wasm')));
const k = engine.defaultK(n);
const time = (f) => {
	const t = performance.now();
	const value = f();
	return { value, s: (performance.now() - t) / 1000 };
};

console.log(`${n} vectors of ${dims} dimensions, defaultK = ${k}\n`);
console.log('| Method | kNN k | Time (s) | Trustworthiness@10 | Continuity@10 | 10-NN kept |');
console.log('|---|---|---|---|---|---|');
const pca = time(() => engine.pca(vectors, n, dims, 2, 1));
const run = (name, kk, f) => {
	const knn = kk ? engine.knnGraph(vectors, n, dims, kk) : null;
	const { value, s } = time(() => f(knn));
	const q = engine.projectionQuality(vectors, n, dims, value, 2);
	console.log(`| ${name} | ${kk || '-'} | ${s.toFixed(3)} | ${q.trustworthiness.toFixed(3)} | ${q.continuity.toFixed(3)} | ${q.knnPreservation.toFixed(3)} |`);
};
console.log(`| PCA | - | ${pca.s.toFixed(3)} | - | - | - |`);
run('t-SNE', k, (g) => engine.tsne(g, { init: pca.value, seed: 1 }));
run('t-SNE', 90, (g) => engine.tsne(g, { init: pca.value, seed: 1 }));
run('UMAP', k, (g) => engine.umap(g, { init: pca.value, seed: 1 }));
run('PaCMAP', 0, () => engine.pacmap(vectors, n, dims, { seed: 1 }));
run('t-SNE 3D', k, (g) => {
	const y = engine.tsne(g, { outDims: 3, init: engine.pca(vectors, n, dims, 3, 1), seed: 1 });
	// Quality of the 3D map is measured on its first two axes only in this table.
	return Float32Array.from({ length: 2 * n }, (_, i) => y[3 * Math.floor(i / 2) + (i % 2)]);
});

console.log('\n| Method | Old points moved after +5 % (share of the diameter) |');
console.log('|---|---|');
const old = Math.floor((n * 95) / 100);
const vOld = vectors.subarray(0, old * dims);
for (const name of ['t-SNE', 'UMAP', 'PaCMAP']) {
	const kOld = engine.knnGraph(vOld, old, dims, k);
	const kAll = engine.knnGraph(vectors, n, dims, k);
	const method = (v, nn, g, init, warmStart) =>
		name === 't-SNE'
			? engine.tsne(g, { init, warmStart, seed: 2 })
			: name === 'UMAP'
				? engine.umap(g, { init, warmStart, seed: 2 })
				: engine.pacmap(v, nn, dims, { init, warmStart, seed: 2 });
	const first = method(vOld, old, kOld, engine.pca(vOld, old, dims, 2, 1), false);
	const start = new Float32Array(2 * n);
	start.set(first);
	const placed = Uint8Array.from({ length: n }, (_, i) => (i < old ? 1 : 0));
	const second = method(vectors, n, kAll, engine.placeAmong(kAll, 2, start, placed, 3), true);
	const aligned = engine.procrustes(first, second.subarray(0, 2 * old), old, 2);
	let moved = 0;
	const xs = [], ys = [];
	for (let i = 0; i < old; i++) {
		moved += Math.hypot(aligned[2 * i] - first[2 * i], aligned[2 * i + 1] - first[2 * i + 1]);
		xs.push(first[2 * i]);
		ys.push(first[2 * i + 1]);
	}
	const diameter = Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
	console.log(`| ${name} | ${((100 * moved) / old / diameter).toFixed(2)} % |`);
}
