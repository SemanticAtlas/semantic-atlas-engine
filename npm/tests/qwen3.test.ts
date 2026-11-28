// Spike S5: Qwen3-Embedding-0.6B read from Qwen's official GGUF in embed.wasm, against the
// transformers float32 reference (crates/embed/tests/fixtures/qwen3), tokenized here with
// @huggingface/tokenizers. Needs the GGUF and tokenizer.json (SEMANTIC_ATLAS_QWEN3_DIR, or
// ~/.cache/semantic-atlas-spikes/hf/qwen3-embedding-0.6b); skipped when absent, as in CI.
import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Tokenizer } from '@huggingface/tokenizers';
import { loadEmbedder } from '../src/embed';

const root = fileURLToPath(new URL('../..', import.meta.url));
const dir = process.env.SEMANTIC_ATLAS_QWEN3_DIR ?? join(homedir(), '.cache/semantic-atlas-spikes/hf/qwen3-embedding-0.6b');
const gguf = join(dir, 'Qwen3-Embedding-0.6B-Q8_0.gguf');
const present = existsSync(gguf) && existsSync(join(dir, 'tokenizer.json'));
if (!present) console.warn(`skipping Qwen3: ${gguf} is absent`);

describe.skipIf(!present)('Qwen3-Embedding-0.6B (official GGUF) in embed.wasm', () => {
	it('tokenizes like Python and matches the transformers reference', async () => {
		const reference = JSON.parse(readFileSync(join(root, 'crates/embed/tests/fixtures/qwen3/reference.json'), 'utf8')) as {
			items: { id: string; text: string; ids: number[]; embedding: number[] }[];
		};
		const tok = new Tokenizer(JSON.parse(readFileSync(join(dir, 'tokenizer.json'), 'utf8')), {});
		const embedder = await loadEmbedder(readFileSync(join(root, 'npm/embed.wasm')));
		const model = embedder.createModel(new Uint8Array(readFileSync(gguf)));
		expect(model.info.modelType).toBe('qwen3');
		expect(model.info.pooling).toBe('last');
		expect(model.dims).toBe(1024);
		for (const item of reference.items.filter((i) => i.id !== 'long')) {
			expect(tok.encode(item.text).ids).toEqual(item.ids);
			const v = model.embed(Uint32Array.from(item.ids));
			let dot = 0;
			for (let i = 0; i < v.length; i++) dot += v[i]! * item.embedding[i]!;
			expect(dot, item.id).toBeGreaterThan(0.99);
		}
		model.dispose();
	}, 120_000);
});
