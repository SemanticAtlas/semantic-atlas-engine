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
    cargo clippy --locked --target wasm32-unknown-unknown -p semantic-atlas-engine-wasm -p semantic-atlas-embed-wasm -- -D warnings
    RUSTFLAGS="-C target-feature=+simd128" cargo clippy --locked --target wasm32-wasip1-threads -p semantic-atlas-embed-wasm -- -D warnings

# Rust tests (unit and property); the real-model parity tests run in release (skipped without models)
test-rust:
    cargo test --locked
    cargo test --locked --release -p semantic-atlas-embed --test real

# Build engine.wasm, embed.wasm and embed-mt.wasm into the npm package (fetches the pinned binaryen once)
wasm:
    ./scripts/build-wasm.sh

# Loader tests against the built engine.wasm (cross-language checks)
test-js: wasm
    cd npm && npm run typecheck && npm test && npm run build

# Two clean builds must give the same engine.wasm and embed.wasm
reproducible:
    ./scripts/check-reproducible.sh

# Regenerate llms.txt and llms-full.txt
docs:
    node scripts/build-llms.mjs

# Regenerate the tiny test encoders and their float64 reference (needs Python with numpy)
fixtures:
    python3 -I scripts/make-tiny-models.py

# Regenerate the community-detection fixtures (LFR graphs, networkx and scikit-learn references) in a venv under target/
community-fixtures:
    python3 -m venv target/venv
    target/venv/bin/pip install --quiet networkx==2.8.8 scikit-learn==1.5.2
    target/venv/bin/python -I scripts/make-community-fixtures.py

# Benchmark Leiden, consensus and hierarchy on a 20,000-node kNN-like graph, natively then in Node (pinned to CPU 0)
bench-communities: wasm
    cd npm && npm run build
    cargo build --release -p semantic-atlas-engine --example bench_communities
    taskset -c 0 target/release/examples/bench_communities 20000 10 1.0
    node scripts/bench-communities.mjs --cpu 0

# Convert the real models of the parity tests and the benchmark into target/models (no commit)
models:
    node scripts/prepare-models.mjs

# Benchmark embed.wasm in Node on the real models (pinned to CPU 0); results in target/bench
bench-embed: wasm
    cd npm && npm run build
    node scripts/bench-embed.mjs --runs 7 --cpu 0

# Regenerate the networkx 2.8.8 reference values of the graph measures (needs Python with networkx 2.8.8)
graph-references:
    python3 -I scripts/make-graph-references.py

# Regenerate the native fixture of the measures (compared with engine.wasm by the loader tests)
metrics-fixture:
    SA_UPDATE_FIXTURES=1 cargo test --locked -p semantic-atlas-engine --test native_reference

# Benchmark the graph and vector measures natively and in engine.wasm (pinned to CPU 0)
bench-metrics: wasm
    cd npm && npm run build
    cargo build --locked --release -p semantic-atlas-engine --example bench_metrics
    taskset -c 0 target/release/examples/bench_metrics
    node scripts/bench-metrics.mjs --cpu 0

# Milliseconds per tick of the force simulation, 2,000 and 5,000 nodes, 2D and 3D, in Node (pinned to CPU 0)
bench-physics: wasm
    cd npm && npm run build
    node scripts/bench-physics.mjs --cpu 0

# Quality, speed and stability of the projections on the spike S3 vectors (not versioned), natively then in Node (pinned to CPU 0)
bench-projections: wasm
    cd npm && npm run build
    cargo run --locked --release -q -p semantic-atlas-engine --example bench_projections
    node scripts/bench-projections.mjs --cpu 0

# Everything CI runs; run it before committing
check: fmt clippy test-rust test-js reproducible docs

# Build the distribution commit (dist branch) and tag engine-dist-v<version>; pushes nothing
dist:
    ./scripts/make-dist.sh
