# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-11-28

### Added

- `graph::Csr`: weighted sparse matrices in CSR form, built from triplets (duplicates summed in a fixed order, inputs validated), `transpose`, `symmetrize` (self-loops removed), `total_weight`.
- `rng::Rng`: xoshiro128** seeded with splitmix32, giving the same sequence as the TypeScript generator of `@semanticatlas/core`; unbiased bounded integers, floats, shuffle, saved state.
- `physics::Simulation`: 2D force simulation modelled on d3-force (link springs, Barnes-Hut many-body repulsion, centre force, alpha cooling, pinning, reheating, live parameters), deterministic bit for bit; 2.7 ms per tick for 2,000 nodes in WebAssembly.
- WebAssembly module with a plain C ABI (version 1), with no imports, SIMD enabled, reproducible build, about 75 KB (29 KB gzipped).
- npm package `@semanticatlas/engine`: TypeScript loader taking the module bytes (`csrFromTriplets`, `transpose`, `symmetrize`, `rngSequence`, `createSimulation`), with cross-language tests.

[Unreleased]: https://github.com/SemanticAtlas/semantic-atlas-engine/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/SemanticAtlas/semantic-atlas-engine/releases/tag/v0.1.0
