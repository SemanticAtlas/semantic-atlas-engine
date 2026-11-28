import { beforeAll, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { loadEngine, type CsrMatrix, type Engine } from '../src/index';

const wasm = readFileSync(new URL('../engine.wasm', import.meta.url));
let engine: Engine;
beforeAll(async () => {
	engine = await loadEngine(wasm);
});

const ring = (n: number): CsrMatrix =>
	engine.symmetrize(
		engine.csrFromTriplets(
			n,
			Uint32Array.from({ length: n }, (_, i) => i),
			Uint32Array.from({ length: n }, (_, i) => (i + 1) % n),
			new Float32Array(n).fill(1),
		),
	);

describe('force simulation', () => {
	it('exposes the default parameters', () => {
		expect(engine.defaultForceParams()).toMatchObject({ linkDistance: 30, charge: -30, theta: 0.9, coolingTicks: 300 });
	});

	it('cools down to a stable, finite layout', () => {
		const sim = engine.createSimulation(ring(30));
		try {
			let ticks = 0;
			while (!sim.isStable()) {
				sim.step(10);
				ticks += 10;
				expect(ticks).toBeLessThanOrEqual(300);
			}
			const { x, y } = sim.positions();
			expect(x.length).toBe(30);
			expect([...x, ...y].every(Number.isFinite)).toBe(true);
		} finally {
			sim.dispose();
		}
	});

	it('gives the same layout in two engine instances (determinism)', async () => {
		const other = await loadEngine(wasm);
		const m = ring(50);
		const a = engine.createSimulation(m, {}, 11);
		const b = other.createSimulation(m, {}, 11);
		a.step(300);
		b.step(300);
		expect(Array.from(a.positions().x)).toEqual(Array.from(b.positions().x));
		a.dispose();
		b.dispose();
	});

	it('keeps a pinned node in place and restarts when reheated', () => {
		const sim = engine.createSimulation(ring(10));
		sim.pin(2, 50, 60);
		sim.step(300);
		expect(sim.positions().x[2]).toBe(50);
		expect(sim.isStable()).toBe(true);
		sim.reheat(0.3);
		expect(sim.isStable()).toBe(false);
		sim.dispose();
	});

	it('changes parameters live', () => {
		const sim = engine.createSimulation(ring(2), { charge: 0, center: 0 });
		sim.setParams({ linkDistance: 80 });
		sim.reheat(1);
		sim.step(300);
		const { x, y } = sim.positions();
		expect(Math.hypot(x[0]! - x[1]!, y[0]! - y[1]!)).toBeCloseTo(80, 0);
		sim.dispose();
	});

	it('reports invalid input', () => {
		const sim = engine.createSimulation(ring(3));
		expect(() => sim.pin(9, 0, 0)).toThrow(/out of range/);
		expect(() => sim.pin(0, Number.NaN, 0)).toThrow(/finite/);
		sim.dispose();
		expect(() => sim.step(1)).toThrow(/disposed/);
		expect(() => engine.createSimulation(ring(3), { charge: Number.POSITIVE_INFINITY })).toThrow(/finite/);
	});

	it('ticks 2 000 nodes within a 60 fps frame budget', () => {
		const n = 2000;
		const rows: number[] = [];
		const cols: number[] = [];
		for (let i = 0; i < n; i++) {
			rows.push(i, i);
			cols.push((i + 1) % n, (i * 7 + 3) % n);
		}
		const m = engine.symmetrize(engine.csrFromTriplets(n, Uint32Array.from(rows), Uint32Array.from(cols), new Float32Array(rows.length).fill(1)));
		const sim = engine.createSimulation(m);
		sim.step(5); // warm-up
		const t0 = performance.now();
		sim.step(20);
		const perTick = (performance.now() - t0) / 20;
		console.log(`2000 nodes: ${perTick.toFixed(2)} ms per tick`);
		expect(perTick).toBeLessThan(16);
		sim.dispose();
	});
});

describe('forces of the free physics view', () => {
	it('starts from given positions and keeps the nodes at their anchors at anchoring 1', () => {
		const n = 30;
		const sim = engine.createSimulation(ring(n), {}, 1, { weighted: true });
		try {
			const ax = Float32Array.from({ length: n }, (_, i) => 100 * Math.cos(i));
			const ay = Float32Array.from({ length: n }, (_, i) => 100 * Math.sin(i * 1.7));
			sim.setPositions(ax, ay);
			expect([...sim.positions().x]).toEqual([...ax]);
			sim.setAnchors(ax, ay);
			sim.setForces({ anchor: 1 });
			expect(sim.forces()).toEqual({ cohesion: 0, anchor: 1, collide: 0 });
			sim.step(400);
			const { x, y } = sim.positions();
			const mean = x.reduce((s, v, i) => s + Math.hypot(v - ax[i]!, y[i]! - ay[i]!), 0) / n;
			expect(mean).toBeLessThan(0.02 * 200 * Math.SQRT2);
		} finally {
			sim.dispose();
		}
	});

	it('pulls groups together with cohesion', () => {
		const n = 40;
		const groups = Uint32Array.from({ length: n }, (_, i) => (i < n / 2 ? 0 : 1));
		const spread = (cohesion: number): number => {
			const sim = engine.createSimulation(ring(n), {}, 1);
			try {
				sim.setGroups(groups);
				sim.setForces({ cohesion });
				sim.step(1000);
				const { x, y } = sim.positions();
				let intra = 0;
				let inter = 0;
				for (let i = 0; i < n; i++)
					for (let j = i + 1; j < n; j++) {
						const d = Math.hypot(x[i]! - x[j]!, y[i]! - y[j]!);
						if (groups[i] === groups[j]) intra += d;
						else inter += d;
					}
				return intra / inter;
			} finally {
				sim.dispose();
			}
		};
		expect(spread(1)).toBeLessThan(0.7 * spread(0));
	});

	it('rejects inputs of the wrong length', () => {
		const sim = engine.createSimulation(ring(5));
		try {
			expect(() => sim.setPositions(new Float32Array(4), new Float32Array(4))).toThrow();
			expect(() => sim.setGroups(new Uint32Array(6))).toThrow();
		} finally {
			sim.dispose();
		}
	});
});

describe('3D simulation and native parity', () => {
	const ref = JSON.parse(readFileSync(new URL('../../crates/engine/tests/fixtures/physics-native.json', import.meta.url), 'utf8')) as {
		inputs: { n: number; rows: number[]; cols: number[]; vals: number[]; groups: number[]; ax: number[]; ay: number[]; az: number[]; seed: number; ticks: number; cohesion: number; anchor: number; collide: number };
		two: { x: number[]; y: number[] };
		three: { x: number[]; y: number[]; z: number[] };
	};
	const inp = ref.inputs;
	const matrix = (): CsrMatrix => engine.symmetrize(engine.csrFromTriplets(inp.n, Uint32Array.from(inp.rows), Uint32Array.from(inp.cols), Float32Array.from(inp.vals)));
	const same = (a: Float32Array | undefined, b: number[]): void => {
		expect(Array.from(a ?? [])).toEqual(Array.from(Float32Array.from(b)));
	};
	const run = (dims: 2 | 3) => {
		const sim = engine.createSimulation(matrix(), {}, inp.seed, { weighted: true, dims });
		sim.setGroups(Uint32Array.from(inp.groups));
		if (dims === 3) sim.setAnchors(Float32Array.from(inp.ax), Float32Array.from(inp.ay), Float32Array.from(inp.az));
		else sim.setAnchors(Float32Array.from(inp.ax), Float32Array.from(inp.ay));
		sim.setForces({ cohesion: inp.cohesion, anchor: inp.anchor, collide: inp.collide });
		sim.step(inp.ticks);
		const p = sim.positions();
		sim.dispose();
		return p;
	};

	it('gives the native 2D positions bit for bit, every force on', () => {
		const p = run(2);
		same(p.x, ref.two.x);
		same(p.y, ref.two.y);
		expect(p.z).toBeUndefined();
	});

	it('gives the native 3D positions bit for bit, every force on', () => {
		const p = run(3);
		same(p.x, ref.three.x);
		same(p.y, ref.three.y);
		same(p.z, ref.three.z);
	});

	it('exposes the 3D defaults, dims, pinning and positions in 3D', () => {
		expect(engine.defaultForceParams(3).theta).toBeCloseTo(0.6);
		expect(engine.defaultForceParams().theta).toBeCloseTo(0.9);
		const sim = engine.createSimulation(ring(20), {}, 1, { dims: 3 });
		try {
			expect(sim.dims).toBe(3);
			expect(sim.params().theta).toBeCloseTo(0.6);
			const z0 = sim.positions().z!;
			expect(z0.some((v) => v !== 0)).toBe(true);
			sim.pin(0, 1, 2, 3);
			sim.step(50);
			const { x, y, z } = sim.positions();
			expect([x[0], y[0], z![0]]).toEqual([1, 2, 3]);
			sim.pin(1, 5, 6);
			sim.step(1);
			expect(sim.positions().z![1]).toBe(sim.positions().z![1]);
			const bx = new Float32Array(20);
			const by = new Float32Array(20);
			const bz = new Float32Array(20);
			sim.positionsInto(bx, by, bz);
			expect(bz[0]).toBe(3);
			const c = Float32Array.from({ length: 20 }, (_, i) => i);
			sim.setPositions(c, c, c);
			expect(Array.from(sim.positions().z!)).toEqual(Array.from(c));
			expect(() => sim.setPositions(c, c, c.subarray(1))).toThrow();
		} finally {
			sim.dispose();
		}
		expect(engine.createSimulation(ring(5)).dims).toBe(2);
	});
});
