#!/usr/bin/env sh
# Builds the WebAssembly module twice from clean and fails if the bytes differ.
set -eu
cd "$(dirname "$0")/.."
cargo clean --release --target wasm32-unknown-unknown -p semantic-atlas-engine-wasm -p semantic-atlas-engine
./scripts/build-wasm.sh > /dev/null
first=$(sha256sum npm/engine.wasm | cut -d' ' -f1)
cargo clean --release --target wasm32-unknown-unknown -p semantic-atlas-engine-wasm -p semantic-atlas-engine
./scripts/build-wasm.sh > /dev/null
second=$(sha256sum npm/engine.wasm | cut -d' ' -f1)
echo "first $first"
echo "second $second"
[ "$first" = "$second" ] || { echo "engine.wasm is not reproducible" >&2; exit 1; }
