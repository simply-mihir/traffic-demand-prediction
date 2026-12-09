#!/usr/bin/env bash
# Assemble a self-contained Hugging Face Space (Docker SDK) directory for the API.
# Usage: deploy/hf-api/build_space.sh <output-dir>
set -euo pipefail

out="${1:?usage: build_space.sh <output-dir>}"
root="$(cd "$(dirname "$0")/../.." && pwd)"

mkdir -p "$out/app"
cp "$root/deploy/hf-api/Dockerfile" "$root/deploy/hf-api/README.md" "$root/deploy/hf-api/requirements.txt" "$out/"
rm -rf "$out/src" "$out/web" "$out/app/artifacts"
cp -R "$root/src" "$out/src"
cp -R "$root/web" "$out/web"
cp -R "$root/app/artifacts" "$out/app/artifacts"
find "$out" -name "__pycache__" -type d -prune -exec rm -rf {} +
cp "$root/deploy/fly/fly.toml" "$out/fly.toml"
echo "Space files ready in $out"
