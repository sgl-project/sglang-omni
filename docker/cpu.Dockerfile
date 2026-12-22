# syntax=docker/dockerfile:1.7

# CPU image for sglang-omni.
#   docker build -f docker/cpu.Dockerfile -t sglang-omni:cpu .
#   docker run -it --shm-size 32g --ipc host --network host sglang-omni:cpu

ARG SGLANG_IMAGE=lmsysorg/sglang-cpu:v1.0.1-xeon@sha256:a1f0aa4a4641afe3ffaf8dbc110e25f200fe024d471bf534d37af63ac325ad35

FROM ${SGLANG_IMAGE} AS runtime
SHELL ["/bin/bash", "-c"]

# torchcodec loads FFmpeg's shared libraries at import time, and Omni serves
# audio-input models, so FFmpeg and libsndfile are runtime dependencies.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y \
    ffmpeg \
    libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/.venv
ENV PATH="/opt/.venv/bin:$PATH"
ENV SGLANG_USE_CPU_ENGINE=1

COPY pyproject_cpu.toml /tmp/pyproject.toml
# note (ratish): the base image sets UV_TORCH_BACKEND=cpu, so uv takes the PyTorch packages from the CPU wheel index and every other package from PyPI.
RUN uv pip install --upgrade \
        "packaging>=24.2" \
        "setuptools>=77.0.0" && \
    uv pip install --no-build-isolation -r /tmp/pyproject.toml

COPY . /sgl-workspace/sglang-omni
WORKDIR /sgl-workspace/sglang-omni

RUN cp /tmp/pyproject.toml pyproject.toml && \
    uv pip install --no-deps --no-build-isolation -e . && \
    rm /tmp/pyproject.toml
