#!/bin/sh
# Development-only model provisioning. Runs after the devcontainer is created
# and on each start. Existing files are verified by size and skipped.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

fetch() {
  url="$1"
  dest="$2"
  size="$3"
  if [ -f "$dest" ] && [ "$(stat -c%s "$dest")" = "$size" ]; then
    echo "present: $dest"
    return
  fi
  mkdir -p "$(dirname "$dest")"
  tmp="$dest.part"
  rm -f "$tmp"
  echo "downloading: $url"
  curl -fL --http1.1 --retry 5 --retry-all-errors --retry-delay 2 -o "$tmp" "$url"
  actual="$(stat -c%s "$tmp")"
  if [ "$actual" != "$size" ]; then
    rm -f "$tmp"
    echo "size mismatch for $dest: expected $size, got $actual" >&2
    exit 1
  fi
  mv "$tmp" "$dest"
  echo "ready: $dest"
}

fetch \
  "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/LFM3-Omni-2B-Q4_K_M.gguf" \
  "$ROOT/models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf" \
  1099630080

fetch \
  "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/mmproj-LFM3-Omni-2B-Q8_0.gguf" \
  "$ROOT/models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q8_0.gguf" \
  506842528

fetch \
  "https://huggingface.co/mrutkows/granite-embedding-english-r2-GGUF/resolve/main/granite-embedding-english-r2-Q8_0.gguf" \
  "$ROOT/models/granite-embedding-english-r2-GGUF/granite-embedding-english-r2-Q8_0.gguf" \
  160208224

# Cohere Transcribe 03-2026 Q8_0. The upstream CohereLabs repo is gated; this
# handy-computer re-quantization is Apache-2.0 and ungated.
fetch \
  "https://huggingface.co/handy-computer/cohere-transcribe-03-2026-gguf/resolve/main/cohere-transcribe-03-2026-Q8_0.gguf" \
  "$ROOT/models/cohere-transcribe-03-2026-Q8_0.gguf" \
  2410655232

echo "model assets ready in $ROOT/models"
