// Parity of the real models with the fp32 ONNX Runtime reference of spike S1, tokenized here with
// @huggingface/tokenizers. Needs `node scripts/prepare-models.mjs` (files in target/models, or in
// SEMANTIC_ATLAS_MODELS); skipped with a message when they are absent, as in CI.
import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Tokenizer } from '@huggingface/tokenizers';
import { loadEmbedder, truncateIds } from '../src/embed';

const root = fileURLToPath(new URL('../..', import.meta.url));
const fixtures = join(root, 'crates/embed/tests/fixtures/real');
const modelsDir = process.env.SEMANTIC_ATLAS_MODELS ?? join(root, 'target/models');
const json = (path: string): any => JSON.parse(readFileSync(path, 'utf8'));

function texts(): { id: string; text: string; kind?: string }[] {
	const data = json(join(fixtures, 'sentences.json'));
	const items = data.texts.map((t: any) => ({ ...t }));
	const base = items.filter((t: any) => t.lang === 'fr' && t.id !== 'long').map((t: any) => t.text).join(' ');
	for (const t of items) if (t.text === 'REPEAT') t.text = Array(8).fill(base).join(' ');
	return [...items, ...data.queries.map((q: any) => ({ ...q, kind: 'query' }))];
}

for (const key of ['e5-small', 'granite-r2']) {
	const dir = join(modelsDir, key);
	const present = existsSync(join(dir, 'model-q8_0.gguf')) && existsSync(join(dir, 'tokenizer.json'));
	if (!present) console.warn(`skipping ${key}: no model files in ${dir} (run \`node scripts/prepare-models.mjs\`)`);

	describe.skipIf(!present)(`${key} against the fp32 reference`, () => {
		it('tokenizes like Python and embeds with cosine >= 0.9995', async () => {
			const models = json(join(fixtures, 'models.json'));
			const prefix = models[key].prefix;
			const tok = new Tokenizer(json(join(dir, 'tokenizer.json')), {});
			const python = new Map(json(join(fixtures, `ids-${key}.json`)).items.map((p: any) => [p.id, p]));
			const reference = new Map(json(join(fixtures, `${key}-fp32.json`)).results.map((r: any) => [r.id, r]));
			const embedder = await loadEmbedder(readFileSync(join(root, 'npm/embed.wasm')));
			const model = embedder.createModel(new Uint8Array(readFileSync(join(dir, 'model-q8_0.gguf'))));
			try {
				expect(model.info.sourceRevision).toBe(models[key].sources.origin.revision);
				let min = 1;
				for (const it of texts()) {
					const ids = Uint32Array.from(tok.encode(prefix[it.kind === 'query' ? 'query' : 'passage'] + it.text).ids);
					const py = python.get(it.id) as { tokens: number; ids: number[]; truncated: boolean };
					expect(ids.length).toBe(py.tokens);
					expect(Array.from(truncateIds(ids, 512))).toEqual(py.ids);
					const e = model.embedTruncating(ids);
					expect(e.truncated).toBe(py.truncated);
					const ref = (reference.get(it.id) as { embedding: number[] }).embedding;
					let dot = 0;
					let na = 0;
					let nb = 0;
					for (let i = 0; i < ref.length; i++) {
						dot += e.vector[i]! * ref[i]!;
						na += e.vector[i]! ** 2;
						nb += ref[i]! ** 2;
					}
					min = Math.min(min, dot / Math.sqrt(na * nb));
				}
				expect(min).toBeGreaterThanOrEqual(0.9995);
			} finally {
				model.dispose();
			}
		}, 120_000);
	});
}
