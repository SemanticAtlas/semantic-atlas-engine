# Semantic Atlas engine

The Rust compute engine of [Semantic Atlas](https://github.com/SemanticAtlas). It is compiled:

- to **WebAssembly**, for the Obsidian plugin (desktop and mobile) and progressive-web-office, through the npm package `@semanticatlas/engine` (folder [`npm/`](npm));
- to **native code**, for future command-line tools, from the same sources.

It holds everything numerically heavy: note graphs, nearest neighbours, clustering, centralities, projections, force physics, and the inference of embedding models. The application side (input contract, adapters, rendering, workers, interface) lives in TypeScript in [semantic-atlas-core](https://github.com/SemanticAtlas/semantic-atlas-core).

> **Status: early development (0.1.0).** Distributed as a git tag, with no npm package yet: `"@semanticatlas/engine": "github:SemanticAtlas/semantic-atlas-engine#engine-dist-v0.1.0"` (built `dist/` and `engine.wasm` included, so no Rust toolchain is needed). Available today: CSR sparse graphs (build from triplets, transpose, symmetrize), the seeded random generator, and the 2D force simulation (Barnes-Hut). The WebAssembly module is about 75 KB (29 KB gzipped).

## Principles

- **The same results everywhere.** Every random step takes a seed, and the generator gives exactly the same sequence as the TypeScript one. Floating-point sums follow a fixed order.
- **No network, no imports.** The WebAssembly module imports nothing. The host passes its bytes in, so it works offline and under a strict CSP (`'wasm-unsafe-eval'`).
- **Plain C ABI**, no generated glue: see [docs/ABI.md](docs/ABI.md).
- **Reproducible build**: two clean builds give the same `engine.wasm` (checked in CI).

## Usage (TypeScript)

```ts
import { loadEngine } from '@semanticatlas/engine';

const engine = await loadEngine(wasmBytes); // ArrayBuffer or WebAssembly.Module
const m = engine.csrFromTriplets(3, Uint32Array.of(0, 0, 2), Uint32Array.of(1, 1, 0), Float32Array.of(2, 1, 1));
engine.symmetrize(m);
```

## Development

Requires Rust (the toolchain is pinned in `rust-toolchain.toml`, with the `wasm32-unknown-unknown` target), Node.js 22.12 or later, and [just](https://github.com/casey/just).

```sh
just install
just check   # fmt, clippy (native and wasm), Rust tests, wasm build, loader tests, reproducibility, llms.txt
just dist    # distribution commit on the dist branch + tag engine-dist-v<version> (pushes nothing)
```

## License

[MIT](LICENSE) © Sébastien Celles.
