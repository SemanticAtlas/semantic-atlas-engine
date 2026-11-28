// Speed of the force simulation of engine.wasm in Node (one thread), through the TypeScript
// loader: milliseconds per tick for 2,000 and 5,000 nodes, in 2D and 3D, plain (links and
// repulsion) and with every force of the free physics view (weighted links, cohesion,
// anchoring, collision). The graph is random with about 10 links per node in 20 groups.
//
//   node scripts/bench-physics.mjs [--cpu 0] [--ticks 100]
//
// Needs npm/engine.wasm (scripts/build-wasm.sh) and npm/dist (cd npm && npm run build).
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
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
const ticks = Number(arg('--ticks', 100));
const { loadEngine } = await import(join(ROOT, 'npm/dist/index.js'));
const engine = await loadEngine(readFileSync(join(ROOT, 'npm/engine.wasm')));

/** xorshift32, so that the graph is the same at every run. */
function rand(seed) {
	let s = seed >>> 0 || 1;
	return () => {
		s ^= s << 13;
		s ^= s >>> 17;
		s ^= s << 5;
		return (s >>> 0) / 4294967296;
	};
}

function graph(n) {
	const r = rand(n);
	const rows = [];
	const cols = [];
	for (let i = 0; i < n; i++) {
		for (let e = 0; e < 5; e++) {
			// Mostly inside the group (i % 20), sometimes anywhere.
			const j = r() < 0.8 ? (Math.floor(r() * (n / 20)) * 20 + (i % 20)) % n : Math.floor(r() * n);
			if (j !== i) {
				rows.push(i);
				cols.push(j);
			}
		}
	}
	return engine.symmetrize(engine.csrFromTriplets(n, Uint32Array.from(rows), Uint32Array.from(cols), new Float32Array(rows.length).fill(1)));
}

const rows = [];
for (const n of [2000, 5000]) {
	const m = graph(n);
	for (const dims of [2, 3]) {
		for (const forces of [false, true]) {
			const sim = engine.createSimulation(m, { coolingTicks: 100000 }, 1, { weighted: true, dims });
			if (forces) {
				sim.setGroups(Uint32Array.from({ length: n }, (_, i) => i % 20));
				const r = rand(7);
				const a = () => Float32Array.from({ length: n }, () => (r() - 0.5) * 1500);
				if (dims === 3) sim.setAnchors(a(), a(), a());
				else sim.setAnchors(a(), a());
				sim.setForces({ cohesion: 0.3, anchor: 0.2, collide: 3 });
			}
			sim.step(20);
			const t0 = performance.now();
			sim.step(ticks);
			const ms = (performance.now() - t0) / ticks;
			sim.dispose();
			rows.push({ n, dims, forces: forces ? 'all' : 'plain', 'ms/tick': Number(ms.toFixed(2)) });
		}
	}
}
console.table(rows);
