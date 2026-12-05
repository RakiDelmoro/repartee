FROM mcr.microsoft.com/devcontainers/base:noble

USER root

ARG BUN_VERSION=1.4.5

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl git libgomp1 zlib1g tar; \
    rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    curl -fsSL https://bun.sh/install | bash -s -- "bun-v${BUN_VERSION}"; \
    ln -sf /root/.bun/bin/bun /usr/local/bin/bun; \
    bun --version

# llama-server is runtime/toolchain. GGUF model weights are data and are
# provisioned into the workspace by .devcontainer/setup-models.sh.
ARG LLAMA_REF=b12359
ARG CUDA_TAG=12.8

RUN set -eux; \
    mkdir -p /opt/llama.cpp; \
    curl -fL --http1.1 --retry 5 --retry-all-errors --retry-delay 2 -o /tmp/llama.tar.gz \
        "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_REF}/llama-${LLAMA_REF}-bin-ubuntu-cuda-${CUDA_TAG}-x64.tar.gz"; \
    curl -fL --http1.1 --retry 5 --retry-all-errors --retry-delay 2 -o /tmp/cudart.tar.gz \
        "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_REF}/cudart-llama-${LLAMA_REF}-bin-ubuntu-cuda-${CUDA_TAG}-x64.tar.gz"; \
    tar -xzf /tmp/llama.tar.gz -C /opt/llama.cpp; \
    tar -xzf /tmp/cudart.tar.gz -C /opt/llama.cpp; \
    LLAMA_DIR="$(find /opt/llama.cpp -maxdepth 1 -type d -name "llama-${LLAMA_REF}")"; \
    CUDART_DIR="$(find /opt/llama.cpp -maxdepth 1 -type d -name 'cudart-*')"; \
    printf '#!/bin/sh\nexport LD_LIBRARY_PATH="%s:%s${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\nexec "%s/llama-server" "$@"\n' \
        "$LLAMA_DIR" "$CUDART_DIR" "$LLAMA_DIR" > /usr/local/bin/llama-server; \
    chmod +x /usr/local/bin/llama-server; \
    rm -f /tmp/llama.tar.gz /tmp/cudart.tar.gz

ENV REPARTEE_LLAMA_SERVER=/usr/local/bin/llama-server

# transcribe.cpp provides the ASR engine (transcribe-cli). It publishes no
# prebuilt binaries, so it is compiled here. CUDA 12.8 is the toolkit this
# image's prebuilt llama.cpp runtime already ships; pinning the ref keeps the
# build reproducible.
#
# Ubuntu 24.04 is deliberate: CUDA 12.8's math_functions.h clashes with the
# cospi/sinpi/rsqrt declarations glibc added in 2.41 and later, so every .cu
# file fails to compile on Ubuntu 26.04.
ARG TRANSCRIBE_CPP_REF=009bcf1

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake; \
    rm -rf /var/lib/apt/lists/*

# NVIDIA's own nvcc, plus cuBLAS: ggml's CUDA backend links cuBLAS and
# cuBLASLt, and neither is in the nvcc/cudart/cccl archives.
RUN set -eux; \
    mkdir -p /opt/cuda; \
    cd /tmp; \
    for pkg in \
      "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz" \
      "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz" \
      "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz" \
      "libcublas/linux-x86_64/libcublas-linux-x86_64-12.8.4.1-archive.tar.xz"; do \
      curl -fL --http1.1 --retry 5 --retry-all-errors --retry-delay 2 \
        -o "$(basename "$pkg")" \
        "https://developer.download.nvidia.com/compute/cuda/redist/$pkg"; \
      tar xf "$(basename "$pkg")" -C /opt/cuda --strip-components=1; \
    done; \
    rm -f /tmp/*.tar.xz; \
    /opt/cuda/bin/nvcc --version

# ggml-cuda.cu includes <nvml.h>, which the four archives above do not carry.
# Take the header and the link-time stub from NVIDIA's cuda-nvml-dev package
# without installing its dependencies.
RUN set -eux; \
    curl -fsSL -o /tmp/cuda-keyring.deb \
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb"; \
    dpkg -i /tmp/cuda-keyring.deb; \
    apt-get update; \
    cd /tmp; \
    apt-get download cuda-nvml-dev-12-8; \
    dpkg-deb -x cuda-nvml-dev-12-8_*.deb /tmp/nvml; \
    cp /tmp/nvml/usr/local/cuda-12.8/include/nvml.h /opt/cuda/include/nvml.h; \
    cp -n /tmp/nvml/usr/local/cuda-12.8/lib64/stubs/libnvidia-ml.so /opt/cuda/lib64/stubs/ || true; \
    rm -rf /tmp/nvml /tmp/cuda-keyring.deb /tmp/cuda-nvml-dev-12-8_*.deb /var/lib/apt/lists/*; \
    test -f /opt/cuda/include/nvml.h

# Raise BUILD_JOBS if the Docker VM has plenty of RAM; each nvcc job can take
# 1-2 GB. 120 is the RTX 5050 (Blackwell); ggml rewrites it to 120a.
ARG BUILD_JOBS=4

# No `transcribe-cli --help` here: the binary needs libcuda.so.1, which only
# exists once the container runs with --gpus=all.
# The redist archives keep the libraries in lib/ and only the driver stub in
# lib64/stubs/. nvcc links with -L<top>/lib64, so mirror lib/ into it.
RUN set -eux; \
    mkdir -p /opt/cuda/lib64; \
    for f in /opt/cuda/lib/*; do ln -sfn "$f" /opt/cuda/lib64/; done; \
    ls -l /opt/cuda/lib64/libcudart_static.a /opt/cuda/lib64/libcudadevrt.a; \
    git clone https://github.com/handy-computer/transcribe.cpp /opt/transcribe.cpp; \
    cd /opt/transcribe.cpp; \
    git checkout "${TRANSCRIBE_CPP_REF}"; \
    cmake -S . -B build-cuda \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
      -DCUDAToolkit_ROOT=/opt/cuda \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DTRANSCRIBE_CUDA=ON; \
    cmake --build build-cuda --target transcribe-cli -j"${BUILD_JOBS}"; \
    CU_LIB="$(dirname "$(find /opt/cuda -name 'libcudart.so*' -print -quit)")"; \
    printf '#!/bin/sh\nexport LD_LIBRARY_PATH="%s${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\nexec "/opt/transcribe.cpp/build-cuda/bin/transcribe-cli" "$@"\n' \
        "$CU_LIB" > /usr/local/bin/transcribe-cli; \
    chmod +x /usr/local/bin/transcribe-cli; \
    test -x /opt/transcribe.cpp/build-cuda/bin/transcribe-cli

ENV REPARTEE_ASR_BINARY=/usr/local/bin/transcribe-cli

# Bump to upgrade. Changing this ARG invalidates the omp layer and nothing above it.
ARG OMP_VERSION=v19.2.0

# The presigned CDN resets HTTP/2 streams on the 125 MB binary behind the
# devcontainer proxy (curl exit 92). Shim curl -> HTTP/1.1 + retries.
RUN set -eux; \
    mkdir -p /tmp/curl-shim; \
    printf '#!/bin/sh\nexec /usr/bin/curl --http1.1 --retry 5 --retry-all-errors --retry-delay 2 "$@"\n' \
        > /tmp/curl-shim/curl; \
    chmod +x /tmp/curl-shim/curl

# Official installer, pinned. PI_INSTALL_DIR puts omp in a directory already on
# PATH, so no rc edits and no "omp: command not found".
# bash -o pipefail matters: dash would report success even if the script
# download itself failed.
RUN set -eux; \
    PATH="/tmp/curl-shim:$PATH" \
    PI_INSTALL_DIR="/usr/local/bin" \
    OMP_VERSION="${OMP_VERSION}" \
    bash -o pipefail -c 'curl -fsSL https://omp.sh/install | sh -s -- --binary --ref "$OMP_VERSION"'; \
    omp --version; \
    rm -rf /tmp/curl-shim