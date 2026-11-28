# Semantic Atlas engine: main entry points. Run `just` to list them.

export PATH := env_var('HOME') + "/.cargo/bin:" + env_var('PATH')

default:
    @just --list

# Install the npm tooling of the loader
install:
    cd npm && npm ci

# Format check
fmt:
    cargo fmt --all --check

# Clippy, native and WebAssembly, warnings as errors
clippy:
    cargo clippy --locked --all-targets -- -D warnings
    cargo clippy --locked --target wasm32-unknown-unknown -p semantic-atlas-engine-wasm -- -D warnings

# Rust tests (unit and property)
test-rust:
    cargo test --locked

# Build engine.wasm into the npm package
wasm:
    ./scripts/build-wasm.sh

# Loader tests against the built engine.wasm (cross-language checks)
test-js: wasm
    cd npm && npm run typecheck && npm test && npm run build

# Two clean builds must give the same engine.wasm
reproducible:
    ./scripts/check-reproducible.sh

# Regenerate llms.txt and llms-full.txt
docs:
    node scripts/build-llms.mjs

# Everything CI runs; run it before committing
check: fmt clippy test-rust test-js reproducible docs

# Build the distribution commit (dist branch) and tag engine-dist-v<version>; pushes nothing
dist:
    ./scripts/make-dist.sh
