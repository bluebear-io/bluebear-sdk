#!/usr/bin/env bash
# Checks that the packages in dist/ install and load outside the repository.
set -euo pipefail
cd "$(dirname "$0")/.."

check="$(mktemp -d)"
trap 'rm -rf "$check"' EXIT
uv venv -q "$check/python"
uv pip install -q --python "$check/python" dist/python/*/*.whl
"$check/python/bin/python" -c "import bluebear_sdk, bluebear_langchain"
npm install --silent --ignore-scripts --prefix "$check" ./dist/npm/*.tgz langchain @langchain/langgraph
(cd "$check" && node --input-type=module -e 'await import("@bluebear-io/sdk"); await import("@bluebear-io/langchain")')
