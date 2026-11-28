// embed-mt.wasm: kernel threads on a shared memory, started through the host's `spawn`; the
// results must be the bits of the single-threaded embed.wasm.
import { afterAll, describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { Worker } from 'node:worker_threads';
import { KernelPath, isThreadedEmbedModule, loadEmbedder, type EmbedThreadStart } from '../src/embed';

const single = readFileSync(new URL('../embed.wasm', import.meta.url));
const threaded = readFileSync(new URL('../embed-mt.wasm', import.meta.url));
const fixtures = new URL('../../crates/embed/tests/fixtures/', import.meta.url);
const threadScript = new URL('./fixtures/embed-thread.mjs', import.meta.url);

const workers: Worker[] = [];
/** Starts each kernel thread in a Node worker; resolves `started` once `count` threads run. */
function nodeThreads(count: number): { spawn: (m: EmbedThreadStart) => void; started: Promise<void> } {
	let resolve = (): void => {};
	const started = new Promise<void>((r) => (resolve = r));
	let running = 0;
	return {
		spawn(message) {
			const w = new Worker(threadScript);
			workers.push(w);
			w.on('message', () => {
				running += 1;
				if (running === count) resolve();
			});
			w.postMessage(message);
		},
		started,
	};
}

afterAll(async () => {
	await Promise.all(workers.map((w) => w.terminate()));
});

function lcg(seed: number, len: number, scale: number): Float32Array {
	let s = seed >>> 0;
	return Float32Array.from({ length: len }, () => {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		return ((s / 2 ** 32) * 2 - 1) * scale;
	});
}

describe('embed-mt.wasm', () => {
	it('is recognised as the threaded module', () => {
		expect(isThreadedEmbedModule(threaded)).toBe(true);
		expect(isThreadedEmbedModule(single)).toBe(false);
	});

	it('works without threads, like embed.wasm', async () => {
		const e = await loadEmbedder(threaded);
		expect(e.threads).toBe(0);
		const x = lcg(1, 3 * 64, 1);
		const w = e.q8Quantize(lcg(2, 5 * 64, 0.5), 5, 64);
		expect(e.q8Matmul(x, 3, w, 5, 64)).toEqual(e.q8Matmul(x, 3, w, 5, 64, KernelPath.reference));
	});

	it('shares products among its threads and gives the same bits as embed.wasm', async () => {
		const t = nodeThreads(3);
		const e = await loadEmbedder(threaded, { threads: { helpers: 3, spawn: t.spawn } });
		expect(e.threads).toBe(3);
		await t.started;
		const one = await loadEmbedder(single);
		expect(one.threads).toBe(0);
		for (const [m, n, k] of [
			[64, 1024, 1024],
			[200, 3072, 1024],
			[7, 260, 128],
		] as const) {
			const x = lcg(m, m * k, 2);
			const w = one.q8Quantize(lcg(n, n * k, 0.5), n, k);
			expect(e.q8Matmul(x, m, w, n, k)).toEqual(one.q8Matmul(x, m, w, n, k));
		}
		// Models give the same vectors too.
		const ref = JSON.parse(readFileSync(new URL('reference.json', fixtures), 'utf8')) as {
			models: Record<string, { dir: string; config: string; cases: { ids: number[] }[] }>;
		};
		const m = ref.models['tiny-bert']!;
		const weights = new Uint8Array(readFileSync(new URL(`${m.dir}/model.safetensors`, fixtures)));
		const config = readFileSync(new URL(`${m.dir}/${m.config}`, fixtures), 'utf8');
		const a = e.createModel(weights, config);
		const b = one.createModel(weights, config);
		for (const c of m.cases) expect(a.embed(Uint32Array.from(c.ids))).toEqual(b.embed(Uint32Array.from(c.ids)));
		a.dispose();
		b.dispose();
	}, 60_000);

	it('says when the host gives no way to start threads', async () => {
		await expect(loadEmbedder(threaded, { threads: { helpers: 2, spawn: () => { throw new Error('no workers here'); } } })).resolves.toMatchObject({ threads: 0 });
	});
});

const qwenDir = process.env.SEMANTIC_ATLAS_QWEN3_DIR ?? join(homedir(), '.cache/semantic-atlas-spikes/hf/qwen3-embedding-0.6b');
const gguf = join(qwenDir, 'Qwen3-Embedding-0.6B-Q8_0.gguf');

describe.skipIf(!existsSync(gguf))('Qwen3-Embedding-0.6B in embed-mt.wasm', () => {
	it('gives the bits of embed.wasm, faster', async () => {
		const helpers = Number(process.env.SEMANTIC_ATLAS_THREADS ?? 3);
		const t = nodeThreads(helpers);
		const e = await loadEmbedder(threaded, { threads: { helpers, spawn: t.spawn } });
		await t.started;
		const one = await loadEmbedder(single);
		const bytes = new Uint8Array(readFileSync(gguf));
		const a = e.createModel(bytes, '', { maxTokens: 1024 });
		const b = one.createModel(bytes, '', { maxTokens: 1024 });
		const ids = Uint32Array.from({ length: 256 }, (_, i) => 1000 + ((i * 7919) % 50000));
		ids[ids.length - 1] = 151643; // <|endoftext|>
		const time = (f: () => Float32Array): [Float32Array, number] => {
			const t0 = performance.now();
			const v = f();
			return [v, performance.now() - t0];
		};
		const [va, ta] = time(() => a.embed(ids));
		const [vb, tb] = time(() => b.embed(ids));
		expect(va).toEqual(vb);
		console.log(`Qwen3, 256 tokens: ${tb.toFixed(0)} ms with 1 thread, ${ta.toFixed(0)} ms with ${helpers + 1} (x${(tb / ta).toFixed(2)})`);
		expect(ta).toBeLessThan(tb);
		a.dispose();
		b.dispose();
	}, 600_000);
});
