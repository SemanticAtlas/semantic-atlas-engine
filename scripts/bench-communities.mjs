// Benchmark of the community detection of engine.wasm in Node, on the kNN-like graph written by
// the native benchmark (`cargo run --release -p semantic-atlas-engine --example bench_communities`,
// which also prints the native timings of the same calls):
//
//   node scripts/bench-communities.mjs [--graph target/bench/knn-20000.bin] [--cpu 5]
//
// Needs npm/engine.wasm (scripts/build-wasm.sh) and npm/dist (cd npm && npm run build). With
// --cpu the measurement re-runs itself pinned to that CPU with taskset. Prints the time of five
// Leiden runs (seeds 0 to 4), of a consensus of 10 runs and of a hierarchy of 3 levels
// (resolutions 0.25, 1 and 4, 10 runs each), the qualities (to compare with the native ones, bit
// for bit) and /proc/loadavg before and after; writes target/bench/communities.json.
import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { loadavg } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const ROOT = new URL('..', import.meta.url).pathname;
const arg = (name, def) => {
	const i = process.argv.indexOf(name);
	return i < 0 ? def : process.argv[i + 1];
};
const cpu = arg('--cpu', null);
if (cpu !== null && !process.env.SA_PINNED) {
	const args = process.argv.slice(1).filter((a, i, all) => a !== '--cpu' && all[i - 1] !== '--cpu');
	const r = spawnSync('taskset', ['-c', cpu, process.execPath, ...args], { stdio: 'inherit', env: { ...process.env, SA_PINNED: cpu } });
	process.exit(r.status ?? 1);
}

const { loadEngine } = await import(join(ROOT, 'npm/dist/index.js'));
const engine = await loadEngine(readFileSync(join(ROOT, 'npm/engine.wasm')));
const bytes = readFileSync(join(ROOT, arg('--graph', 'target/bench/knn-20000.bin')));
const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
const n = view.getUint32(0, true);
const m = view.getUint32(4, true);
const words = (offset) => new Uint32Array(bytes.buffer.slice(bytes.byteOffset + offset, bytes.byteOffset + offset + 4 * m));
const rows = words(8);
const cols = words(8 + 4 * m);
const vals = new Float32Array(bytes.buffer.slice(bytes.byteOffset + 8 + 8 * m, bytes.byteOffset + 8 + 12 * m));
const g = engine.symmetrize(engine.csrFromTriplets(n, rows, cols, vals));
const before = loadavg();
const time = (f) => {
	const t = performance.now();
	const r = f();
	return [(performance.now() - t) / 1000, r];
};
const out = { nodes: n, entries: g.targets.length, cpu, loadBefore: before, leiden: [] };
console.log(`graph: ${n} nodes, ${g.targets.length} entries, mean degree ${(g.targets.length / n).toFixed(1)}`);
for (let seed = 0; seed < 5; seed++) {
	const [s, p] = time(() => engine.leiden(g, { seed }));
	out.leiden.push({ seed, seconds: s, clusters: p.clusterCount, quality: p.quality, iterations: p.iterations });
	console.log(`leiden seed ${seed}: ${s.toFixed(3)} s, ${p.clusterCount} clusters, Q ${p.quality}, ${p.iterations} iterations`);
}
const [cs, c] = time(() => engine.consensus(g));
out.consensus = { seconds: cs, clusters: c.clusterCount, quality: c.quality };
console.log(`consensus (10 runs): ${cs.toFixed(3)} s, ${c.clusterCount} clusters, Q ${c.quality}`);
const [hs, h] = time(() => engine.hierarchy(g, [0.25, 1, 4]));
out.hierarchy = { seconds: hs, clusters: h.map((l) => l.clusterCount), quality: h.map((l) => l.quality) };
console.log(`hierarchy (3 levels x 10 runs): ${hs.toFixed(3)} s, clusters ${JSON.stringify(out.hierarchy.clusters)}`);
out.loadAfter = loadavg();
out.memoryBytes = engine.memoryBytes();
console.log(`load average before ${before.map((x) => x.toFixed(2)).join(' ')}, after ${out.loadAfter.map((x) => x.toFixed(2)).join(' ')}; wasm memory ${(out.memoryBytes / 2 ** 20).toFixed(0)} MiB`);
mkdirSync(join(ROOT, 'target/bench'), { recursive: true });
writeFileSync(join(ROOT, 'target/bench/communities.json'), JSON.stringify(out, null, 2));
