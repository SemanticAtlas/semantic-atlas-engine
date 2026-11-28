// Benchmark of the graph and vector measures of engine.wasm in Node (one thread), through the
// TypeScript loader: the same steps as crates/engine/examples/bench_metrics.rs.
//
//   node scripts/bench-metrics.mjs [--max 20000] [--cpu 0]
//
// Needs npm/engine.wasm (scripts/build-wasm.sh) and npm/dist (cd npm && npm run build). With
// --cpu the script re-runs itself pinned with taskset. Vectors: n x 384 Gaussian values around a
// common direction, L2-normalised. Times include the copies in and out of the module. Prints a
// markdown table with /proc/loadavg before and after.
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { loadavg } from 'node:os';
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
const max = Number(arg('--max', 20000));
const DIMS = 384;

const { loadEngine } = await import(join(ROOT, 'npm/dist/index.js'));
const engine = await loadEngine(readFileSync(join(ROOT, 'npm/engine.wasm')));

/** Seeded Gaussian vectors around a common direction (xoshiro from the engine, Box-Muller). */
function vectors(n, seed) {
	const raw = engine.rngSequence(seed, n * DIMS);
	const out = new Float32Array(n * DIMS);
	for (let p = 0; p + 1 < raw.length; p += 2) {
		const u = 1 - raw[p] / 2 ** 32;
		const v = raw[p + 1] / 2 ** 32;
		const r = Math.sqrt(-2 * Math.log(u));
		out[p] = 0.3 + r * Math.cos(2 * Math.PI * v);
		out[p + 1] = 0.3 + r * Math.sin(2 * Math.PI * v);
	}
	for (let i = 0; i < n; i++) {
		const row = out.subarray(i * DIMS, (i + 1) * DIMS);
		const norm = Math.hypot(...row);
		for (let d = 0; d < DIMS; d++) row[d] /= norm;
	}
	return out;
}

const time = (runs, f) => {
	const times = [];
	let last;
	for (let r = 0; r < runs; r++) {
		const t = performance.now();
		last = f();
		times.push(performance.now() - t);
	}
	times.sort((a, b) => a - b);
	return [times[Math.floor(times.length / 2)], last];
};

const load = () => loadavg().map((x) => x.toFixed(2)).join(' ');
const before = load();
const rows = [];
let graph;
for (const n of [1000, 5000, 20000].filter((n) => n <= max)) {
	const v = vectors(n, 1);
	const k = engine.defaultK(n);
	const [ms, g] = time(n <= 5000 ? 3 : 1, () => engine.knnGraph(v, n, DIMS, k));
	rows.push([`kNN exact, n = ${n}, d = ${DIMS}, k = ${k} (simd128)`, ms]);
	if (n <= 5000) {
		const [msp] = time(1, () => engine.knnGraph(v, n, DIMS, k, { portable: true }));
		rows.push([`kNN exact, n = ${n}, portable kernel`, msp]);
	}
	if (n === 5000 || n === max) {
		const [msc] = time(3, () => engine.similarityCentiles(v, n, DIMS, { pairs: 20000, seed: 1 }));
		rows.push([`similarity centiles, 20,000 pairs, n = ${n}`, msc]);
	}
	if (n === 5000) {
		const candidates = engine.knnGraph(v, n, DIMS, 3 * k);
		const base = engine.hubness(g, k).skewness;
		for (const method of ['mutual', 'snn', 'localScaling']) {
			const [msh, c] = time(3, () => engine.correctHubs(candidates, k, method));
			const s = engine.hubness(c.directed, k).skewness;
			rows.push([`hubness correction ${method}, n = ${n} (skewness ${base.toFixed(2)} -> ${s.toFixed(2)})`, msh]);
		}
	}
	if (n === max) graph = { v, g, n };
}
const { v, g, n } = graph;
const u = g.symmetric;
rows.push([`union graph: n = ${n}, ${u.targets.length} links stored (built with the kNN)`, null]);
const dist = { ...u, weights: u.weights.map((s) => 1.0001 - s) };
const [mspr, pr] = time(5, () => engine.pagerank(u));
rows.push([`PageRank (${pr.iterations} iterations)`, mspr]);
const [mspt, pt] = time(5, () => engine.pagerank(u, { tolerance: 1e-10, maxIterations: 1000 }));
rows.push([`PageRank, tolerance 1e-10 (${pt.iterations} iterations)`, mspt]);
rows.push(['betweenness, 512 sources, unweighted', time(3, () => engine.betweenness(u, { sources: 512, seed: 1 }))[0]]);
rows.push(['betweenness, 512 sources, weighted', time(3, () => engine.betweenness(dist, { sources: 512, seed: 1, weighted: true }))[0]]);
rows.push(['k-core', time(5, () => engine.coreNumbers(u))[0]]);
rows.push(['articulation points', time(5, () => engine.articulationPoints(u))[0]]);
rows.push(['bridges', time(5, () => engine.bridges(u))[0]]);
rows.push(['hubness (k-occurrence, skewness)', time(5, () => engine.hubness(g))[0]]);
const labels = Uint32Array.from({ length: n }, (_, i) => i % 50);
rows.push(['roles (participation, z), 50 modules', time(5, () => engine.roles(u, labels, { weighted: true }))[0]]);
rows.push(['silhouette, exact, 50 clusters', time(3, () => engine.silhouette(v, n, DIMS, labels))[0]]);
rows.push(['silhouette, 2,000 sampled nodes, 50 clusters', time(5, () => engine.silhouette(v, n, DIMS, labels, { sample: 2000, seed: 1 }))[0]]);
const after = load();
console.log(`| Step (engine.wasm, Node ${process.versions.node}, one thread) | ms |\n|---|---:|`);
for (const [name, ms] of rows) console.log(`| ${name} | ${ms === null ? '' : ms.toFixed(1)} |`);
console.log(`\nLoad average before: ${before}; after: ${after}.`);
