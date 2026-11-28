#!/usr/bin/env sh
# Fetches the pinned binaryen release (wasm-opt, wasm-metadce) into target/tools/binaryen.
# embed.wasm needs it: candle's dependencies link wasm-bindgen, whose exports import JavaScript
# glue; wasm-metadce removes every export but ours, and the unused imports with them.
# A tarball already in target/tools/dl (or given in BINARYEN_TARBALL) is used without network.
set -eu
cd "$(dirname "$0")/.."
VERSION=133
SHA256=2dc9c7813f5375db93d96ead4b78222fcc3e2677bbb832297af4797782a37489
DIR=target/tools/binaryen
[ -x "$DIR/bin/wasm-opt" ] && [ -x "$DIR/bin/wasm-metadce" ] && exit 0
case "$(uname -s)-$(uname -m)" in
	Linux-x86_64) ;;
	*) echo "binaryen version_$VERSION is pinned for Linux x86_64 only; set BINARYEN_DIR to a version_$VERSION install" >&2; exit 1 ;;
esac
TGZ=binaryen-version_${VERSION}-x86_64-linux.tar.gz
mkdir -p target/tools/dl "$DIR"
FILE=${BINARYEN_TARBALL:-target/tools/dl/$TGZ}
if [ ! -f "$FILE" ]; then
	curl -sSfL -o "$FILE.part" "https://github.com/WebAssembly/binaryen/releases/download/version_${VERSION}/$TGZ"
	mv "$FILE.part" "$FILE"
fi
echo "$SHA256  $FILE" | sha256sum -c - >/dev/null || { echo "binaryen tarball: SHA-256 mismatch" >&2; exit 1; }
tar -xzf "$FILE" -C "$DIR" --strip-components=1
"$DIR/bin/wasm-opt" --version
