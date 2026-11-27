# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `graph::Csr`: weighted sparse matrices in CSR form, built from triplets (duplicates summed in a fixed order, inputs validated), `transpose`, `symmetrize` (self-loops removed), `total_weight`.
- `rng::Rng`: xoshiro128** seeded with splitmix32, giving the same sequence as the TypeScript generator of `@semanticatlas/core`; unbiased bounded integers, floats, shuffle, saved state.
- WebAssembly module with a plain C ABI (version 1), with no imports, SIMD enabled, reproducible build, about 42 KB.
- npm package `@semanticatlas/engine`: TypeScript loader taking the module bytes, with cross-language tests.
