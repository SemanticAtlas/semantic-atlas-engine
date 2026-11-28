// Benchmark of embed.wasm in Node: tokens per second, latency of a 512-token input, memory and
// parity with the fp32 reference, for each model and configuration.
//
//   node scripts/bench-embed.mjs [--runs 3] [--cpu 0] [--only <regexp>] [--out target/bench]
//
// Needs npm/embed.wasm (scripts/build-wasm.sh), npm/dist (cd npm && npm run build) and the models
// of scripts/prepare-models.mjs. Each configuration runs in its own Node process (pinned with
// taskset when --cpu is given). Tokenization uses @huggingface/tokenizers and is checked
// against the Python ids. "tok/s" is the number of tokens of the 30 inputs divided by the median
// time of one pass over them (like spike S1); /proc/loadavg is recorded before and after.
// Writes <out>/embed.json and <out>/embed.md, and prints the markdown table.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, loadavg } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const ROOT = new URL('..', import.meta.url).pathname;
const FIX = join(ROOT, 'crates/embed/tests/fixtures/real');
const MODELS = process.env.SEMANTIC_ATLAS_MODELS ?? join(ROOT, 'target/models');
const arg = (name, def) => {
	const i = process.argv.indexOf(name);
	return i < 0 ? def : process.argv[i + 1];
};

const CONFIGS = [
	{ name: 'e5-small q8 kernel', model: 'e5-small', file: 'model-q8_0.gguf', options: { linear: 'q8' } },
	{ name: 'e5-small q8 kernel, f32 attention', model: 'e5-small', file: 'model-q8_0.gguf', options: { linear: 'q8', q8Attention: false } },
	{ name: 'e5-small q8 emb + f32 linear', model: 'e5-small', file: 'model-q8_0.gguf', options: { linear: 'f32', q8Attention: false } },
	{ name: 'granite-r2 q8 kernel', model: 'granite-r2', file: 'model-q8_0.gguf', options: { linear: 'q8' } },
	{ name: 'granite-r2 q8 kernel, f32 attention', model: 'granite-r2', file: 'model-q8_0.gguf', options: { linear: 'q8', q8Attention: false } },
	{ name: 'granite-r2 q8 emb + f32 linear', model: 'granite-r2', file: 'model-q8_0.gguf', options: { linear: 'f32', q8Attention: false } },
];

function texts() {
	const data = JSON.parse(readFileSync(join(FIX, 'sentences.json'), 'utf8'));
	const items = data.texts.map((t) => ({ ...t }));
	const base = items.filter((t) => t.lang === 'fr' && t.id !== 'long').map((t) => t.text).join(' ');
	for (const t of items) if (t.text === 'REPEAT') t.text = Array(8).fill(base).join(' ');
	return [...items, ...data.queries.map((q) => ({ ...q, kind: 'query' }))];
}

const quantile = (xs, q) => {
	const s = [...xs].sort((a, b) => a - b);
	const pos = (s.length - 1) * q;
	const lo = Math.floor(pos);
	const hi = Math.ceil(pos);
	return s[lo] + (s[hi] - s[lo]) * (pos - lo);
};

async function runOne(cfg, runs) {
	const { Tokenizer } = await import(join(ROOT, 'npm/node_modules/@huggingface/tokenizers/dist/tokenizers.mjs'));
	const { loadEmbedder, truncateIds } = await import(join(ROOT, 'npm/dist/embed.js'));
	const models = JSON.parse(readFileSync(join(FIX, 'models.json'), 'utf8'));
	const dir = join(MODELS, cfg.model);
	const tok = new Tokenizer(JSON.parse(readFileSync(join(dir, 'tokenizer.json'), 'utf8')), {});
	const prefix = models[cfg.model].prefix;
	const py = new Map(JSON.parse(readFileSync(join(FIX, `ids-${cfg.model}.json`), 'utf8')).items.map((p) => [p.id, p]));
	const items = texts().map((it) => {
		const ids = Uint32Array.from(tok.encode(prefix[it.kind === 'query' ? 'query' : 'passage'] + it.text).ids);
		return { id: it.id, tokens: ids.length, ids };
	});
	const tokenizerMismatches = items.filter((it) => {
		const p = py.get(it.id);
		const kept = truncateIds(it.ids, 512);
		return !p || p.tokens !== it.tokens || p.ids.length !== kept.length || p.ids.some((v, i) => v !== kept[i]);
	}).map((it) => it.id);

	const embedder = await loadEmbedder(readFileSync(process.env.SA_EMBED_WASM ?? join(ROOT, 'npm/embed.wasm')));
	let weights = new Uint8Array(readFileSync(join(dir, cfg.file)));
	const weightsBytes = weights.byteLength;
	const config = cfg.file.endsWith('.gguf') ? '' : readFileSync(join(dir, 'config.json'), 'utf8');
	let t = performance.now();
	const model = embedder.createModel(weights, config, cfg.options);
	const loadMs = performance.now() - t;
	weights = null;
	const memAfterLoad = embedder.memoryBytes();

	model.embedTruncating(items[0].ids); // warm-up
	const times = new Map(items.map((it) => [it.id, []]));
	const passMs = [];
	const passCpuMs = [];
	const vectors = new Map();
	let truncated = [];
	const load0 = readFileSync('/proc/loadavg', 'utf8').trim();
	for (let r = 0; r < runs; r++) {
		const p0 = performance.now();
		const c0 = process.cpuUsage();
		for (const it of items) {
			const s = performance.now();
			const e = model.embedTruncating(it.ids);
			times.get(it.id).push(performance.now() - s);
			if (r === 0) {
				vectors.set(it.id, e.vector);
				if (e.truncated) truncated.push(`${it.id} (${e.inputTokens} -> ${e.usedTokens})`);
			}
		}
		passMs.push(performance.now() - p0);
		const cu = process.cpuUsage(c0);
		passCpuMs.push((cu.user + cu.system) / 1000);
	}
	const load1 = readFileSync('/proc/loadavg', 'utf8').trim();
	const used = items.reduce((a, it) => a + Math.min(it.ids.length, model.maxTokens), 0);
	const ref = JSON.parse(readFileSync(join(FIX, `${cfg.model}-fp32.json`), 'utf8')).results;
	let min = Infinity;
	let sum = 0;
	let worst = '';
	for (const r of ref) {
		const v = vectors.get(r.id);
		let dot = 0;
		let na = 0;
		let nb = 0;
		for (let i = 0; i < v.length; i++) {
			dot += v[i] * r.embedding[i];
			na += v[i] ** 2;
			nb += r.embedding[i] ** 2;
		}
		const c = dot / Math.sqrt(na * nb);
		sum += c;
		if (c < min) [min, worst] = [c, r.id];
	}
	const med = (xs) => quantile(xs, 0.5);
	const short = items.filter((it) => it.id !== 'long').map((it) => med(times.get(it.id)));
	const result = {
		name: cfg.name,
		model: cfg.model,
		file: cfg.file,
		options: cfg.options,
		node: process.version,
		weightsBytes,
		tokenizerMismatches,
		truncated,
		cosine: { min, mean: sum / ref.length, worst },
		tokens: used,
		runs,
		passMs: passMs.map((x) => Math.round(x)),
		passCpuMs: passCpuMs.map((x) => Math.round(x)),
		tokPerCpuSec: used / (med(passCpuMs) / 1000),
		tokPerSec: used / (med(passMs) / 1000),
		bestTokPerSec: used / (Math.min(...passMs) / 1000),
		medianMs: med(short),
		p95Ms: quantile(short, 0.95),
		longMs: med(times.get('long')),
		loadMs,
		wasmMemoryMiB: embedder.memoryBytes() / 2 ** 20,
		wasmMemoryAfterLoadMiB: memAfterLoad / 2 ** 20,
		heapMiB: embedder.heapBytes() / 2 ** 20,
		modelMiB: model.modelBytes() / 2 ** 20,
		rssMiB: process.memoryUsage().rss / 2 ** 20,
		loadavg: { before: load0, after: load1 },
	};
	model.dispose();
	return result;
}

if (process.argv[2] === '--one') {
	const out = await runOne(JSON.parse(process.argv[3]), Number(process.argv[4]));
	process.stdout.write(JSON.stringify(out));
} else {
	const runs = Number(arg('--runs', '3'));
	const cpu = arg('--cpu', null);
	const only = new RegExp(arg('--only', '.'));
	const outDir = arg('--out', join(ROOT, 'target/bench'));
	for (const f of ['npm/embed.wasm', 'npm/dist/embed.js']) {
		if (!existsSync(join(ROOT, f))) throw new Error(`${f} is missing (scripts/build-wasm.sh, cd npm && npm run build)`);
	}
	const results = [];
	for (const cfg of CONFIGS.filter((c) => only.test(c.name))) {
		if (!existsSync(join(MODELS, cfg.model, cfg.file))) {
			console.error(`skipping ${cfg.name}: ${join(MODELS, cfg.model, cfg.file)} is absent (node scripts/prepare-models.mjs)`);
			continue;
		}
		const cmd = [process.execPath, '--expose-gc', new URL(import.meta.url).pathname, '--one', JSON.stringify(cfg), String(runs)];
		const full = cpu === null ? cmd : ['taskset', '-c', cpu, ...cmd];
		const r = spawnSync(full[0], full.slice(1), { encoding: 'utf8', maxBuffer: 1 << 26 });
		if (r.status !== 0) throw new Error(`${cfg.name}: ${r.stderr}`);
		const res = JSON.parse(r.stdout);
		res.cpu = cpu;
		results.push(res);
		console.error(`${cfg.name}: ${res.tokPerSec.toFixed(0)} tok/s, cos min ${res.cosine.min.toFixed(6)} (load ${res.loadavg.before})`);
	}
	const f = (x, d = 0) => x.toFixed(d);
	const table = [
		`Node ${process.version}, ${cpus()[0]?.model ?? 'unknown CPU'}${cpu === null ? '' : `, pinned to CPU ${cpu}`}, ${runs} passes, load average at start ${loadavg().map((x) => x.toFixed(2)).join(' ')}`,
		'',
		'| configuration | cos fp32 min / mean | tok/s (median pass) | best pass tok/s | tok/s per CPU second | median ms | p95 ms | 512 tokens ms | load ms | wasm MiB | heap MiB | loadavg before -> after |',
		'|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|',
		...results.map(
			(r) =>
				`| ${r.name} | ${f(r.cosine.min, 6)} / ${f(r.cosine.mean, 6)} | ${f(r.tokPerSec)} | ${f(r.bestTokPerSec)} | ${f(r.tokPerCpuSec)} | ${f(r.medianMs, 1)} | ${f(r.p95Ms, 1)} | ${f(r.longMs)} | ${f(r.loadMs)} | ${f(r.wasmMemoryMiB)} | ${f(r.heapMiB)} | ${r.loadavg.before.split(' ').slice(0, 3).join(' ')} -> ${r.loadavg.after.split(' ').slice(0, 3).join(' ')} |`,
		),
		'',
	].join('\n');
	mkdirSync(outDir, { recursive: true });
	writeFileSync(join(outDir, 'embed.json'), JSON.stringify(results, null, 1) + '\n');
	writeFileSync(join(outDir, 'embed.md'), table);
	console.log(table);
}
