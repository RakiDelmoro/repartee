FROM mcr.microsoft.com/devcontainers/base:resolute

USER root

ARG BUN_VERSION=1.4.5

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl git libgomp1 libssl3 zlib1g tar; \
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
