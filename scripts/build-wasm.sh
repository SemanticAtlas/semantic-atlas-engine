#!/usr/bin/env sh
# Builds the WebAssembly module and copies it into the npm package.
# The output is reproducible for a given toolchain (rust-toolchain.toml) and Cargo.lock:
# the module embeds no absolute path of the build machine (checked below).
set -eu
cd "$(dirname "$0")/.."
cargo build --locked --release --target wasm32-unknown-unknown -p semantic-atlas-engine-wasm
cp target/wasm32-unknown-unknown/release/semantic_atlas_engine_wasm.wasm npm/engine.wasm
if grep -a -q "$HOME" npm/engine.wasm; then
	echo "engine.wasm embeds a path of this machine" >&2
	exit 1
fi
raw=$(wc -c < npm/engine.wasm)
gz=$(gzip -9 -n -c npm/engine.wasm | wc -c)
echo "engine.wasm: $raw bytes, $gz bytes gzipped, sha256 $(sha256sum npm/engine.wasm | cut -d' ' -f1)"
# Budget: the whole engine must stay far below the plugin's main.js limit (docs/SPEC.md 7.3).
[ "$gz" -le 2000000 ] || { echo "engine.wasm exceeds 2 MB gzipped" >&2; exit 1; }
