# Semantic Atlas engine

The Rust compute engine of [Semantic Atlas](https://github.com/SemanticAtlas). It is compiled:

- to **WebAssembly**, for the Obsidian plugin (desktop and mobile) and progressive-web-office, through the npm package `@semanticatlas/engine` (folder [`npm/`](npm));
- to **native code**, for future command-line tools, from the same sources.

It holds everything numerically heavy: note graphs, nearest neighbours, clustering, centralities, projections, force physics, and the inference of embedding models. The application side (input contract, adapters, rendering, workers, interface) lives in TypeScript in [semantic-atlas-core](https://github.com/SemanticAtlas/semantic-atlas-core).

> **Status: early development (0.4.0).** Distributed as a git tag, with no npm package yet: `"@semanticatlas/engine": "github:SemanticAtlas/semantic-atlas-engine#engine-dist-v0.4.0"` (built `dist/`, `engine.wasm` and `embed.wasm` included, so no Rust toolchain is needed). Available today: CSR sparse graphs (build from triplets, transpose, symmetrize), the seeded random generator, the 2D force simulation (Barnes-Hut) in `engine.wasm` (75 KB, 29 KB gzipped), and local sentence embeddings (multilingual-e5-small, granite-embedding-97m-multilingual-r2) in the separate `embed.wasm` (783 KB, 270 KB gzipped), see [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md).
>
> **0.4.0**: projections in `engine.wasm` (343 KB, 112 KB gzipped): principal components, t-SNE (Barnes-Hut, 2D and 3D), UMAP and PaCMAP from the kNN graph, warm start from a previous map, Procrustes alignment, out-of-sample placement, and the quality measures trustworthiness, continuity and k-NN preservation. On 480 multilingual notes: trustworthiness 0.92 to 0.93 in 0.3 to 1.2 s. See [docs/PROJECTIONS.md](docs/PROJECTIONS.md).
> **0.3.0**: graph and vector measures in `engine.wasm` (64 KB gzipped): exact kNN graphs (5,000 x 384 vectors in about 1 s), similarity centiles and near duplicates, hubness and its corrections, PageRank, betweenness, k-core, articulation points, bridges, roles and silhouette. See [docs/METRICS.md](docs/METRICS.md).
> **0.3.0**: community detection in `engine.wasm` (146 KB, 54 KB gzipped): Leiden (modularity with resolution, CPM, warm start, fixed nodes, small-cluster merging), consensus of several runs with stability scores, hierarchies over resolutions, and the measures modularity, CPM, conductance, ARI, AMI and connected components. Deterministic natively and in WebAssembly, bit for bit. See [docs/METRICS.md](docs/METRICS.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#community-detection).

## Principles

- **The same results everywhere.** Every random step takes a seed, and the generator gives exactly the same sequence as the TypeScript one. Floating-point sums follow a fixed order.
- **No network, no imports.** The WebAssembly modules import nothing. The host passes its bytes in, so it works offline and under a strict CSP (`'wasm-unsafe-eval'`).
- **Plain C ABI**, no generated glue: see [docs/ABI.md](docs/ABI.md).
- **Reproducible build**: two clean builds give the same `engine.wasm` and `embed.wasm` (checked in CI).

## Usage (TypeScript)

```ts
import { loadEngine } from '@semanticatlas/engine';

const engine = await loadEngine(wasmBytes); // ArrayBuffer or WebAssembly.Module
const m = engine.csrFromTriplets(3, Uint32Array.of(0, 0, 2), Uint32Array.of(1, 1, 0), Float32Array.of(2, 1, 1));
engine.symmetrize(m);
```

Communities (on a symmetric matrix):

```ts
const g = engine.symmetrize(engine.csrFromTriplets(n, rows, cols, weights));
const p = engine.leiden(g, { resolution: 1, seed: 7 }); // canonical membership, quality, iterations
const c = engine.consensus(g, { runs: 10, minSize: 5 }); // + clusterStability, nodeStability
const levels = engine.hierarchy(g, [0.25, 1, 4]); // coarse to fine, with parent links
engine.ami(p.membership, c.membership);
```

Embeddings, in a worker (tokenize first, for example with `@huggingface/tokenizers`):

```ts
import { loadEmbedder } from '@semanticatlas/engine/embed';

const embedder = await loadEmbedder(embedWasmBytes);
const model = embedder.createModel(ggufBytes); // made by semantic-atlas-convert
const vector = model.embed(tokenIds); // Float32Array, L2-normalised; throws beyond model.maxTokens
model.dispose();
```

## Development

Requires Rust (the toolchain is pinned in `rust-toolchain.toml`, with the `wasm32-unknown-unknown` target), Node.js 22.12 or later, and [just](https://github.com/casey/just). The build of `embed.wasm` fetches the pinned binaryen release once (Linux x86_64). The tiny test models are regenerated with Python and NumPy (`just fixtures`).

```sh
just install
just check   # fmt, clippy (native and wasm), Rust tests, wasm build, loader tests, reproducibility, llms.txt
just models  # convert the real embedding models into target/models (parity tests, benchmark)
just bench-embed
just dist    # distribution commit on the dist branch + tag engine-dist-v<version> (pushes nothing)
```

## License

[MIT](LICENSE) © Sébastien Celles.
