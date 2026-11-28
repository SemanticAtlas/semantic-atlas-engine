#!/usr/bin/env sh
# Builds the npm package and commits it, with dist/, engine.wasm, embed.wasm and embed-mt.wasm, on the `dist` branch,
# tagged `engine-dist-v<version>`. Consumers depend on it without a Rust toolchain:
#   "@semanticatlas/engine": "github:SemanticAtlas/semantic-atlas-engine#engine-dist-v<version>"
# Nothing is pushed: push the branch and the tag yourself.
set -eu
cd "$(dirname "$0")/.."
[ -z "$(git status --porcelain)" ] || { echo "commit or stash your changes first" >&2; exit 1; }
version=$(node -p "require('./npm/package.json').version")
tag="engine-dist-v$version"
if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then echo "tag $tag already exists" >&2; exit 1; fi
source_sha=$(git rev-parse HEAD)

./scripts/build-wasm.sh
(cd npm && npm ci --silent && npm run build --silent)

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp -r npm/dist npm/engine.wasm npm/embed.wasm npm/embed-mt.wasm LICENSE CHANGELOG.md "$stage/"
cp docs/ABI.md "$stage/ABI.md"
node -e '
const p = require("./npm/package.json");
delete p.devDependencies; delete p.scripts;
p.files = ["dist", "engine.wasm", "embed.wasm", "embed-mt.wasm", "ABI.md"];
p.gitHead = process.argv[1];
require("fs").writeFileSync(process.argv[2] + "/package.json", JSON.stringify(p, null, "\t") + "\n");
' "$source_sha" "$stage"
cat > "$stage/README.md" <<README
# @semanticatlas/engine $version (distribution)

Built package of [semantic-atlas-engine](https://github.com/SemanticAtlas/semantic-atlas-engine) at commit \`$source_sha\`: TypeScript loaders (\`dist/\`) and WebAssembly modules (\`engine.wasm\`, \`embed.wasm\` for embedding workers, SIMD, no threads, no imports, and \`embed-mt.wasm\`, the same with kernel threads on a shared memory). See ABI.md and the source repository.

\`\`\`json
"@semanticatlas/engine": "github:SemanticAtlas/semantic-atlas-engine#$tag"
\`\`\`
README

index=$(mktemp -u)  # must not exist yet: git creates the index
GIT_INDEX_FILE="$index" git --work-tree="$stage" add -A
tree=$(GIT_INDEX_FILE="$index" git write-tree)
rm -f "$index"
parent=""
if git rev-parse -q --verify refs/heads/dist >/dev/null; then parent="-p $(git rev-parse refs/heads/dist)"; fi
# shellcheck disable=SC2086
commit=$(git commit-tree "$tree" $parent -m "dist: @semanticatlas/engine $version

Built from $source_sha.

Assisted-by: AI")
git update-ref refs/heads/dist "$commit"
git tag -a "$tag" "$commit" -m "@semanticatlas/engine $version (distribution, built from $source_sha)"
echo "dist commit $commit, tag $tag (engine.wasm sha256 $(sha256sum npm/engine.wasm | cut -d' ' -f1), embed.wasm sha256 $(sha256sum npm/embed.wasm | cut -d' ' -f1), embed-mt.wasm sha256 $(sha256sum npm/embed-mt.wasm | cut -d' ' -f1))"
