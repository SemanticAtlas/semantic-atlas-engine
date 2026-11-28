#!/usr/bin/env sh
# Builds the WebAssembly modules twice from clean (the workspace crates) and fails if the bytes differ.
set -eu
cd "$(dirname "$0")/.."
clean() {
	cargo clean --release --target wasm32-unknown-unknown -p semantic-atlas-engine-wasm -p semantic-atlas-engine
	cargo clean --profile release-embed --target wasm32-unknown-unknown -p semantic-atlas-embed-wasm -p semantic-atlas-embed
	cargo clean --profile release-embed --target wasm32-wasip1-threads -p semantic-atlas-embed-wasm -p semantic-atlas-embed
}
hashes() { sha256sum npm/engine.wasm npm/embed.wasm npm/embed-mt.wasm | cut -d' ' -f1 | tr '\n' ' '; }
clean
./scripts/build-wasm.sh > /dev/null
first=$(hashes)
clean
./scripts/build-wasm.sh > /dev/null
second=$(hashes)
echo "first  (engine embed embed-mt) $first"
echo "second (engine embed embed-mt) $second"
[ "$first" = "$second" ] || { echo "the WebAssembly modules are not reproducible" >&2; exit 1; }
