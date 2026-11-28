// Prepares the real models used by the parity tests and the benchmark (nothing is committed):
//
//   target/models/<key>/{model-q8_0.gguf, config.json, tokenizer.json, model.safetensors}
//
// for each model of crates/embed/tests/fixtures/real/models.json (pinned revisions, SHA-256).
// Source files are taken from SEMANTIC_ATLAS_HF_CACHE (layout <org>__<name>/<revision>/<file>,
// default ~/.cache/semantic-atlas/hf) and downloaded from huggingface.co when missing. The GGUF
// files are made with `semantic-atlas-convert` (deterministic) and their SHA-256 printed.
//
// Usage: node scripts/prepare-models.mjs [--no-download]   (SEMANTIC_ATLAS_MODELS sets the output)
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

const models = JSON.parse(readFileSync('crates/embed/tests/fixtures/real/models.json', 'utf8'));
const cache = process.env.SEMANTIC_ATLAS_HF_CACHE ?? join(homedir(), '.cache/semantic-atlas/hf');
const out = process.env.SEMANTIC_ATLAS_MODELS ?? 'target/models';
const download = !process.argv.includes('--no-download');

const sha256 = (path) => createHash('sha256').update(readFileSync(path)).digest('hex');

async function source(repo, revision, file, expected) {
	const path = join(cache, repo.replaceAll('/', '__'), revision, file);
	if (!existsSync(path)) {
		if (!download) throw new Error(`${path} is missing`);
		const url = `https://huggingface.co/${repo}/resolve/${revision}/${file}`;
		console.log(`downloading ${url}`);
		const res = await fetch(url);
		if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
		mkdirSync(join(path, '..'), { recursive: true });
		writeFileSync(`${path}.part`, Buffer.from(await res.arrayBuffer()));
		renameSync(`${path}.part`, path);
	}
	if (expected && sha256(path) !== expected) throw new Error(`${path}: SHA-256 mismatch`);
	return path;
}

execFileSync('cargo', ['build', '--locked', '--release', '-p', 'semantic-atlas-convert'], { stdio: 'inherit' });
for (const [key, model] of Object.entries(models)) {
	const o = model.sources.origin;
	const dir = join(out, key);
	mkdirSync(dir, { recursive: true });
	const st = await source(o.repo, o.revision, 'model.safetensors', o.files['model.safetensors'].sha256);
	const config = await source(o.repo, o.revision, 'config.json', null);
	const tokenizer = await source(o.repo, o.revision, 'tokenizer.json', o.files['tokenizer.json'].sha256);
	copyFileSync(config, join(dir, 'config.json'));
	copyFileSync(tokenizer, join(dir, 'tokenizer.json'));
	copyFileSync(st, join(dir, 'model.safetensors'));
	const gguf = join(dir, 'model-q8_0.gguf');
	execFileSync(
		'target/release/semantic-atlas-convert',
		[st, config, gguf, '--repo', o.repo, '--revision', o.revision, '--pooling', model.pooling,
			'--expect-sha256', o.files['model.safetensors'].sha256],
		{ stdio: 'inherit' },
	);
}
