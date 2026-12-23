#!/usr/bin/env bash
# Builds every package at a release's version into dist/:
#   scripts/build-release.sh v1.2.3
# It changes the manifests, so run it on a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."

(cd ts && npm ci --ignore-scripts && npm run build)
python3 scripts/set-version.py "$1"

rm -rf dist
mkdir -p dist/npm
for package in bluebear-sdk bluebear-langchain; do
  cp LICENSE "python/$package/"
  cp LICENSE "ts/$package/"
  uv build --directory python --package "$package" --out-dir "$PWD/dist/python/$package"
  # uv leaves it for git, and it is not a package.
  rm -f "dist/python/$package/.gitignore"
  (cd "ts/$package" && npm pack --ignore-scripts --pack-destination ../../dist/npm)
done
