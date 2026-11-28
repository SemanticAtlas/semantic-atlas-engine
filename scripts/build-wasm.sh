#!/usr/bin/env sh
# Builds the WebAssembly modules and copies them into the npm package:
#   npm/engine.wasm  the engine (graphs, physics), small, used everywhere;
#   npm/embed.wasm   embedding inference, loaded only by an embedding worker;
#   npm/embed-mt.wasm  the same with kernel threads (target wasm32-wasip1-threads: shared memory
#                    imported, a few WASI functions and `wasi.thread-spawn` provided by the loader).
# The output is reproducible for a given toolchain (rust-toolchain.toml), Cargo.lock and binaryen
# version: the modules embed no absolute path of the build machine (checked below).
# `./scripts/build-wasm.sh engine` builds only engine.wasm.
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
[ "${1:-all}" = engine ] && exit 0

# embed.wasm: candle panics carry source paths, so they are remapped to fixed prefixes.
./scripts/fetch-binaryen.sh > /dev/null
BIN=${BINARYEN_DIR:-target/tools/binaryen}/bin
mkdir -p target/tmp
RUSTFLAGS="-C target-feature=+simd128 --remap-path-prefix=$HOME/.cargo=/cargo --remap-path-prefix=$HOME/.rustup=/rustup --remap-path-prefix=$PWD=/src" \
	cargo build --locked --profile release-embed --target wasm32-unknown-unknown -p semantic-atlas-embed-wasm
RAW=target/wasm32-unknown-unknown/release-embed/semantic_atlas_embed_wasm.wasm
FEATURES="--enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals --enable-reference-types --enable-multivalue"
node scripts/wasm-check.mjs "$RAW" graph sa_ > target/tmp/embed-graph.json
# shellcheck disable=SC2086
"$BIN/wasm-metadce" $FEATURES --graph-file target/tmp/embed-graph.json "$RAW" -o target/tmp/embed-dce.wasm > /dev/null
# shellcheck disable=SC2086
"$BIN/wasm-opt" -O3 $FEATURES --strip-debug --strip-producers target/tmp/embed-dce.wasm -o npm/embed.wasm
# wasm-bindgen's descriptor section (and any other custom section) carries nothing we use.
node scripts/wasm-check.mjs npm/embed.wasm strip
node scripts/wasm-check.mjs npm/embed.wasm check sa_
if grep -a -q "$HOME" npm/embed.wasm; then
	echo "embed.wasm embeds a path of this machine" >&2
	exit 1
fi
raw=$(wc -c < npm/embed.wasm)
gz=$(gzip -9 -n -c npm/embed.wasm | wc -c)
b64=$(gzip -9 -n -c npm/embed.wasm | base64 -w0 | wc -c)
echo "embed.wasm: $raw bytes, $gz bytes gzipped ($b64 in base64), sha256 $(sha256sum npm/embed.wasm | cut -d' ' -f1)"
[ "$gz" -le 1500000 ] || { echo "embed.wasm exceeds 1.5 MB gzipped" >&2; exit 1; }

# embed-mt.wasm: same crate for wasm32-wasip1-threads (its standard library has atomics, on the
# stable toolchain). Memory up to 4 GiB (Qwen3 needs about 660 MB beside the threads' stacks).
RUSTFLAGS="-C target-feature=+simd128 -C link-arg=--max-memory=4294967296 --remap-path-prefix=$HOME/.cargo=/cargo --remap-path-prefix=$HOME/.rustup=/rustup --remap-path-prefix=$PWD=/src" \
	cargo build --locked --profile release-embed --target wasm32-wasip1-threads -p semantic-atlas-embed-wasm
RAW=target/wasm32-wasip1-threads/release-embed/semantic_atlas_embed_wasm.wasm
MT_IMPORTS=env.memory,wasi.thread-spawn,wasi_snapshot_preview1.random_get,wasi_snapshot_preview1.environ_get,wasi_snapshot_preview1.environ_sizes_get,wasi_snapshot_preview1.clock_time_get,wasi_snapshot_preview1.fd_write,wasi_snapshot_preview1.proc_exit,wasi_snapshot_preview1.sched_yield
node scripts/wasm-check.mjs "$RAW" graph sa_ wasi_thread_start > target/tmp/embed-mt-graph.json
# shellcheck disable=SC2086
"$BIN/wasm-metadce" $FEATURES --enable-threads --graph-file target/tmp/embed-mt-graph.json "$RAW" -o target/tmp/embed-mt-dce.wasm > /dev/null
# shellcheck disable=SC2086
"$BIN/wasm-opt" -O3 $FEATURES --enable-threads --strip-debug --strip-producers target/tmp/embed-mt-dce.wasm -o npm/embed-mt.wasm
node scripts/wasm-check.mjs npm/embed-mt.wasm strip
node scripts/wasm-check.mjs npm/embed-mt.wasm check sa_ wasi_thread_start "$MT_IMPORTS"
if grep -a -q "$HOME" npm/embed-mt.wasm; then
	echo "embed-mt.wasm embeds a path of this machine" >&2
	exit 1
fi
raw=$(wc -c < npm/embed-mt.wasm)
gz=$(gzip -9 -n -c npm/embed-mt.wasm | wc -c)
echo "embed-mt.wasm: $raw bytes, $gz bytes gzipped, sha256 $(sha256sum npm/embed-mt.wasm | cut -d' ' -f1)"
[ "$gz" -le 1500000 ] || { echo "embed-mt.wasm exceeds 1.5 MB gzipped" >&2; exit 1; }
