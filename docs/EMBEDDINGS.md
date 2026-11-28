# Embedding inference

Local sentence embeddings for two multilingual encoders, compiled to a separate WebAssembly module (`embed.wasm`) that only an embedding worker loads. `engine.wasm` does not contain any of it and keeps its size.

| Model | Architecture | Pooling | Prefixes (added by the caller) | Dims | Max tokens |
|---|---|---|---|--:|--:|
| `intfloat/multilingual-e5-small` | BERT | mean | `query: ` / `passage: ` | 384 | 512 |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | ModernBERT | CLS | none | 384 | 512 (capped by `maxTokens`) |

The pinned revisions and SHA-256 of the source files are in [`crates/embed/tests/fixtures/real/models.json`](../crates/embed/tests/fixtures/real/models.json).

## Architecture

| Crate or folder | Role |
|---|---|
| `crates/embed` | Encoders (BERT, ModernBERT), weight loading (GGUF, safetensors), the Q8_0 x Q8 kernel, attention and elementwise functions |
| `crates/embed-wasm` | `embed.wasm`: plain C ABI ([ABI.md](ABI.md#embedding-module-embedwasm-abi-version-1)), no imports |
| `crates/convert` | `semantic-atlas-convert`: safetensors to GGUF Q8_0, deterministic |
| `npm/src/embed.ts` | `loadEmbedder` (entry point `@semanticatlas/engine/embed`) |

Tokenization stays in JavaScript (`@huggingface/tokenizers`): the module takes token ids, special tokens included. The JS tokenizer gives the same ids as Python `tokenizers` 0.23.3 on the 30 test inputs of both models (checked by `npm/tests/real-models.test.ts`).

```ts
import { loadEmbedder } from '@semanticatlas/engine/embed';

const embedder = await loadEmbedder(embedWasmBytes);       // in a Worker
const model = embedder.createModel(ggufBytes);              // config.json and pooling are stored in our GGUF
const v = model.embed(ids);                                 // Float32Array(384), L2-normalised
const r = model.embedTruncating(longIds);                   // { vector, inputTokens, usedTokens, truncated }
model.dispose();
```

### Encoders

Written for this crate (candle-transformers' ModernBERT ignores `hidden_activation`, see spike S1), following the Hugging Face `transformers` equations, for one sequence without padding:

- **BERT**: word + absolute position + token type 0 embeddings, post-layer normalisation, exact GELU (`erf`), `gelu_new` / `gelu_pytorch_tanh` and `silu` also accepted.
- **ModernBERT**: no bias, pre-layer normalisation (none before the first attention), rotary positions (`rotate_half`) with a global and a local base, global attention every `global_attn_every_n_layers` layers and a sliding window of `local_attention / 2` on each side elsewhere (only the window is computed), gated MLP with the configured `hidden_activation` (SiLU for granite).
- **Qwen3** (embedding models such as Qwen3-Embedding-0.6B; spike S5, not released): a decoder read from the **official llama.cpp GGUF** as it is (tensor names `token_embd`, `blk.N.attn_q`, …; configuration from the `qwen3.*` metadata, no `config.json`): causal attention with grouped key and value heads (16 query, 8 key heads of 128), rotary positions (`rotate_half`, base 10⁶), RMS normalisation of the queries and keys per head, SwiGLU MLP, final RMS normalisation, and the **last token's** state as the vector (the tokenizer appends `<|endoftext|>`). Queries take the instruction prefix of the model card; documents none. Against `transformers` float32 on the official safetensors, 12 FR/EN inputs up to 457 tokens: cosine ≥ 0.9989 (Q8 products, native and wasm) and ≥ 0.9994 (`linear: 'f32'`).
- Pooling (CLS, mean or last token) and L2 normalisation in the module.
- **Truncation is never silent**: `embed` refuses more than `maxTokens` ids; `embedTruncating` keeps the first `maxTokens - 1` ids and the last one (the final special token, as the reference does) and reports it.

candle-core is used to read GGUF files and for the `f32` matrix products of the `linear: 'f32'` path. The hot loops are ours, on `f32` slices: the Q8 kernel, attention, layer normalisation, rotary positions, GELU and SiLU with a polynomial `exp` (relative error below 3e-7) and `erf` (absolute error below 4e-7). Every sum runs in a fixed order without fused multiply-add, so a given input gives the same bits on every run.

### Weight formats

- **Our GGUF (recommended)**: `semantic-atlas-convert` stores in Q8_0 every 2-D `.weight` whose rows are a multiple of 32 values (linear layers and the token-embedding table), except the position and token-type embeddings, and everything else in F32. Tensors keep their Hugging Face names, in name order. The metadata records the model's `config.json`, the pooling, and the source repository, revision, file name, size and SHA-256. The same input gives the same bytes, on any machine (checked by tests, and by the release build of semantic-atlas-models on GitHub Actions). The file also records the converter's name and version (`semantic_atlas.converter`), so the SHA-256 changes with the converter version even when the weights do not. With engine v0.2.0, granite-r2 is 103,565,952 B (SHA-256 `719ab1b3…af29`), as published in [semantic-atlas-models](https://github.com/SemanticAtlas/semantic-atlas-models) release `granite-r2-q8_0-v1`.
- **GGUF loading is in place**: the Q8_0 tensors are read from the file's bytes, which the model keeps, so no copy of the weights is made.
- **safetensors** (F32, F16, BF16) are accepted too, quantized to Q8_0 while loading by default (`quantize: true`, identical to the converter, checked by tests), or kept in `f32` (`quantize: false, linear: 'f32'`), which needs about 4 bytes per parameter.

```sh
semantic-atlas-convert model.safetensors config.json model-q8_0.gguf \
    --repo intfloat/multilingual-e5-small --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 \
    --pooling mean --expect-sha256 1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477
node scripts/prepare-models.mjs   # both models into target/models (used by the tests and the benchmark)
```

### The Q8_0 x Q8 kernel

`out = x w^T` with Q8_0 weights (blocks of 32 `i8` and an `f16` scale) and activations quantized on the fly per block of 32 (scale `max|x| / 127` kept in `f32`, values rounded to nearest even). A block product is an exact integer sum; it is scaled by `d_w * d_x` and the blocks are accumulated in `f32` in order. The definition is `kernel::matmul_reference`.

- **WebAssembly `simd128`**: the weights of 4 output columns are unpacked to `i16` once per chunk of 64 tokens and stay in L1; a tile of 2 tokens x 4 columns runs `i32x4.dot_i16x8_s` (8 multiply-adds per instruction); the 4 integer block sums of a token are reduced with one transpose, so a single `f32x4` accumulator holds 4 outputs and one multiply applies the 4 scales.
- **`x86_64` SSE2** (`pmaddwd`, the same code through a small trait) and a **portable** path emulating the lanes, for other targets.
- All three give exactly the bits of the reference: property tests on random ragged shapes natively (`crates/embed/tests/kernel.rs`) and inside `embed.wasm` through `sa_q8_matmul` (`npm/tests/embed.test.ts`).
- **8-bit attention** (`q8Attention`, default on): for sequences of 64 tokens or more, in layers without sliding window, `QK^T` and `PV` also go through the kernel (keys and transposed values quantized to Q8_0); the softmax stays in `f32`. Shorter sequences and sliding-window layers use the `f32` attention.

Kernel speed on one P-core of this machine (Node 24, the same code in a standalone module, best of 25 calls, model shapes m x n x k from 24 x 1152 x 384 to 512 x 384 x 1536): 22 to 25 GMAC/s; the portable path is not used in WebAssembly. Per tile and block the kernel issues 32 `dot` instructions, 24 integer additions, 12 shuffles and the scaling, and V8 spills some registers; taking 2 or 3 tokens per tile, or 1, changed the speed by less than 5 %. Our reading is that it is bound by vector ALU throughput: WebAssembly has no 8-bit dot product without relaxed SIMD.

### Threads (`embed-mt.wasm`)

`embed-mt.wasm` is the same crate built for `wasm32-wasip1-threads` (its standard library has atomics on the stable toolchain): it imports a shared memory (up to 4 GiB), seven WASI functions its standard library links (`random_get`, `environ_get`, `environ_sizes_get`, `clock_time_get`, `fd_write`, `proc_exit`, `sched_yield`, provided by the loader; none touches files or the network) and `wasi.thread-spawn`.

- **Pool** (`par`): `sa_threads_start(n)` spawns `n` helper threads once, which wait for work on a mutex and condition variable (futexes on the shared memory). A matrix product of at least 2²⁰ multiply-adds is split into about 4 parts per thread, each a range of whole groups of 4 output columns; the causal attention of Qwen3 (16 tokens or more) is split by query head. Each part runs exactly the loop of the single-threaded code on its own columns or heads, so **the results are the bits of `embed.wasm`** (tested natively with real threads and in Node workers). The caller does tasks too and only waits for tasks already claimed, so a helper that has not started yet never delays it. One job runs at a time; a call made meanwhile (or from inside a task) runs its tasks in order.
- **Host**: `loadEmbedder(bytes, { threads: { helpers, spawn } })`. `spawn` is called synchronously from inside the module for each thread and posts its argument (module, memory, thread id, start argument) to a new worker, which calls `runEmbedThread`. The main WebAssembly thread record of the C library is set up by `sa_threads_start` (`__wasi_init_tp`; a WASI program's `_start` does it, a library has none). The embedder must be used from a worker, since the caller waits on the shared memory.
- **Measured** (Node 24, this machine, Qwen3-Embedding-0.6B, 256 tokens, one call): 7.8 to 9.2 s with one thread; ×1.88 with 2 threads, ×3.32 with 4, ×3.18 with 6 (the 4 E-cores and the P-core's two threads share less well). About 53 minutes for 500 notes become about 16.


Machine: Intel Pentium Gold 8505 (1 P-core with 2 threads at up to 4.4 GHz, 4 E-cores), Linux, Node v24.7.0, shared with other workloads. Each configuration runs in its own Node process pinned to CPU 0 (the P-core), with 7 passes over the 30 inputs of spike S1 (1,204 tokens for e5, 1,065 for granite, the "long" input truncated to 512). Reproduce with `just models` then `just bench-embed` (results in `target/bench/embed.{json,md}`).

- **tok/s**: tokens of one pass divided by the median pass time; "per CPU second" uses the process CPU time instead (equal here, so the process was not descheduled).
- **cosine**: against the fp32 ONNX Runtime reference of spike S1 (`crates/embed/tests/fixtures/real/*-fp32.json`), minimum and mean over the 30 inputs.
- **Load average** (`/proc/loadavg`, 1 / 5 / 15 min) is recorded before and after each configuration.

| configuration | cos fp32 min / mean | tok/s | best pass tok/s | median ms | p95 ms | 512 tokens ms | load ms | wasm MiB | loadavg before -> after |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| e5-small, Q8 kernel | 0.999821 / 0.999869 | **708** | 723 | 29.7 | 41.0 | 875 | 203 | 135 | 6.03 5.92 5.66 -> 6.78 6.11 5.73 |
| e5-small, Q8 kernel, f32 attention | 0.999821 / 0.999870 | 634 | 670 | 29.6 | 40.5 | 1011 | 248 | 132 | 6.78 6.11 5.73 -> 6.17 6.01 5.70 |
| e5-small, Q8 embeddings + f32 linear (previous fastest exact path) | 0.999930 / 0.999950 | 407 | 412 | 60.5 | 73.7 | 1329 | 800 | 226 | 6.17 6.01 5.70 -> 5.09 5.77 5.62 |
| granite-r2, Q8 kernel | 0.999579 / 0.999805 | **640** | 657 | 27.9 | 39.1 | 851 | 156 | 120 | 5.09 5.77 5.62 -> 4.77 5.68 5.60 |
| granite-r2, Q8 kernel, f32 attention | 0.999579 / 0.999806 | 627 | 635 | 28.7 | 39.3 | 894 | 164 | 117 | 4.62 5.63 5.58 -> 4.53 5.58 5.56 |
| granite-r2, Q8 embeddings + f32 linear | 0.999870 / 0.999934 | 313 | 321 | 70.2 | 97.8 | 1313 | 1017 | 245 | 4.57 5.57 5.56 -> 4.28 5.43 5.52 |

Earlier runs of the same build at load averages between 3 and 6 gave 637 to 716 tok/s for e5 and 567 to 641 for granite: the noise is about ±7 %. On an E-core shared with another busy process (CPU 3), the Q8 kernel gave 373 (e5) and 338 (granite) tok/s.

Native (`cargo test --release --test real`, same inputs, Python token ids): Q8 kernel 0.9998212 (e5) and 0.9995793 (granite); Q8 embeddings + f32 linear 0.9999301 and 0.9998705; f32 safetensors 1.000000000 for both (the encoders are exact).

**Targets**: cosine >= 0.9995 is met for both models, with a small margin for granite-r2 (worst input `fr-short`; the 8-bit activations of the attention input projection `Wqkv` cost the most: in an experiment, keeping only that layer in `f32` gave 0.99978). 700 tok/s per core is met for e5-small (708) and **missed for granite-r2 (640)**. Granite has 28.3 M multiply-adds per token in its linear layers (e5: 21.2 M), and V8 profiles put 68 to 81 % of its time in the kernel (55 % for e5, plus 22 % in attention before the 8-bit attention): at 22 to 25 GMAC/s, the linear layers alone cap it near 800 tok/s. For reference, spike S1 measured ONNX Runtime int8 at 700 to 840 tok/s with weights of much lower fidelity (cosine 0.93 for granite, 0.99 for e5).

### Memory

WebAssembly memory after the 30 inputs (it never shrinks): 135 MiB for e5-small and 120 MiB for granite-r2 with the Q8 kernel (heap in use 125 and 103 MiB, of which the GGUF file is 120 and 99 MiB), against 316 and 270 MiB in spike S1. The `f32` linear path needs 226 and 245 MiB. `sa_heap_bytes` returns to its previous value after `dispose()` (tested), and repeated loads reuse the freed memory.

### Sizes and reproducibility

- `embed.wasm`: 783,193 B raw, 269,692 B gzip -9, 359,592 B as base64 of the gzip, 199,325 B brotli 11; SHA-256 `8200957ff9c61e90baa110f7688bbc0104c3b42c5a6bc7c5eea462502121f3b9`.
- `engine.wasm` is unchanged: 74,966 B, SHA-256 `6f7ec3cca93ada0a60070341a06fbe735603eaacd52d679b28ecbe58c81b630e` (as in 0.1.0).
- `scripts/check-reproducible.sh` builds both modules twice from clean and compares the bytes; paths are remapped (`--remap-path-prefix`) and checked absent.

### Build

candle's dependencies (`rand`, `zip`) need `getrandom` on `wasm32-unknown-unknown`, whose only working backend there is `wasm_js`, which links `wasm-bindgen`. Inference never asks for random numbers, but `wasm-bindgen` exports functions that import JavaScript glue. `scripts/build-wasm.sh` therefore:

1. builds `semantic-atlas-embed-wasm` with the `release-embed` profile (opt-level 3, LTO);
2. runs binaryen `wasm-metadce` (version_133, SHA-256 pinned, fetched once into `target/tools` by `scripts/fetch-binaryen.sh`) with only `memory` and the `sa_*` exports as roots, which removes the `wasm-bindgen` exports and all imports, then `wasm-opt -O3`;
3. removes the custom sections and checks that the module has no imports and only the `sa_*` exports.

## Limits and what is not tested

- **iOS and WebKit**: not tested. `simd128` needs Safari / iOS 16.4 or later. Peak memory is about the GGUF size plus 20 MiB, which is the candidate for phones; the `f32` paths are not.
- **Blob workers, CSP**: not tested. The module needs no fetch and no imports, so instantiating the bytes in a worker needs only `'wasm-unsafe-eval'`. Embedding is synchronous (about 0.9 s for 512 tokens on this machine), so it must run in a worker.
- **Other machines**: speed was measured on this machine only, under shared load; reproducibility was checked on this machine only. binaryen is pinned for Linux x86_64 (`BINARYEN_DIR` can point to another version_133 install).
- **Not supported**: batches, padding, XLM-RoBERTa position offsets, other quantizations (Q4, K-quants).
- **Threads**: `embed-mt.wasm` needs `SharedArrayBuffer` and shared WebAssembly memory in workers (cross-origin isolated pages; Electron apps allow them without). A trap in a helper thread leaves the caller waiting: terminate the workers. The attention of BERT and ModernBERT models, the normalisations and the activations stay on one thread.
- **Parity margin**: granite-r2 is at 0.99958 against 0.9995 on 30 inputs; other texts may fall below.
- A trap (out of memory) leaves the instance unusable: restart the worker.

## Tests

- `crates/embed/tests/kernel.rs`: Q8_0 bytes equal candle's, exact half conversion, every kernel path equal to the reference (proptest, ragged shapes).
- `crates/embed/tests/ops.rs`: `exp`, `erf`, GELU, SiLU, softmax, layer normalisation, rotary positions and attention (with and without window, `f32` and 8-bit) against float64.
- `crates/embed/tests/tiny.rs` and `npm/tests/embed.test.ts`: tiny random BERT (2 layers, F16) and ModernBERT (3 layers, BF16, SiLU and GELU) generated by `scripts/make-tiny-models.py` with a float64 NumPy reference (committed in `crates/embed/tests/fixtures`), so CI checks the encoders' maths without large files. The NumPy equations give cosine 1.000000000 against ONNX Runtime on the real models (`--check`).
- `crates/convert/tests/convert.rs`: deterministic GGUF, recorded source, same model as quantizing at load.
- `crates/embed/tests/real.rs` and `npm/tests/real-models.test.ts`: real models against the fp32 reference; skipped with a message when `target/models` is absent (CI).
