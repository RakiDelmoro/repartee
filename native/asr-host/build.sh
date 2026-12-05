#!/usr/bin/env bash
# Build the resident ASR host against a transcribe.cpp build tree.
#
#   native/asr-host/build.sh [BUILD_DIR] [OUT]
#
# Defaults to the CPU-only tree the devcontainer image provides. The host
# links libtranscribe statically, so the result has no runtime dependency on
# transcribe.cpp or CUDA.
set -euo pipefail

BUILD_DIR="${1:-/opt/transcribe.cpp/build-cpu}"
OUT="${2:-/opt/asr-host/repartee-asr-host}"
ROOT="$(cd -- "$(dirname -- "$0")/../.." && pwd)"

if [ ! -f "$BUILD_DIR/src/libtranscribe.a" ]; then
  echo "error: no libtranscribe.a under $BUILD_DIR" >&2
  echo "configure transcribe.cpp first: cmake -S /opt/transcribe.cpp -B $BUILD_DIR -DTRANSCRIBE_CUDA=OFF" >&2
  exit 1
fi

LIBS=(
  "$BUILD_DIR/src/libtranscribe.a"
  "$BUILD_DIR/ggml/src/libggml.a"
  "$BUILD_DIR/ggml/src/libggml-cpu.a"
  "$BUILD_DIR/ggml/src/libggml-base.a"
)
# A CUDA tree also needs the CUDA backend archive and its runtime.
if [ -f "$BUILD_DIR/ggml/src/ggml-cuda/libggml-cuda.a" ]; then
  LIBS+=("$BUILD_DIR/ggml/src/ggml-cuda/libggml-cuda.a")
  for lib in /opt/cuda/lib/libcudart.so /opt/cuda/lib/libcublas.so \
             /opt/cuda/lib/libculibos.a /opt/cuda/lib/libcublasLt.so \
             /opt/cuda/lib64/stubs/libcuda.so; do
    [ -e "$lib" ] && LIBS+=("$lib")
  done
  EXTRA=(-Wl,-rpath,/opt/cuda/lib)
else
  EXTRA=()
fi

mkdir -p "$(dirname -- "$OUT")"
cc -O3 -DNDEBUG -std=gnu11 -Wall -Wextra -DTRANSCRIBE_STATIC \
  -I/opt/transcribe.cpp/include \
  -o "$OUT" "$ROOT/native/asr-host/main.c" \
  "${LIBS[@]}" -lstdc++ -lm -ldl -lpthread "${EXTRA[@]}"

test -x "$OUT"
echo "built $OUT"
