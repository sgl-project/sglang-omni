#!/usr/bin/env bash
set -euo pipefail

output_directory="${1:?Usage: prepare_sglang_a2.sh OUTPUT_DIRECTORY}"
script_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sglang_version="$(python3 "$script_directory/config.py" --get sglang-version)"

# note (cocoa-liu): SGLang has not published A2 release images after v0.5.20, so we build an experimental development base from the configured release Dockerfile for the shared Omni image build. A2 compatibility and runtime correctness are not fully validated.
mkdir -p -- "$output_directory"
cd -- "$output_directory"
dockerfile="$(mktemp npu.Dockerfile.XXXXXX)"
trap 'rm -f -- "$dockerfile"' EXIT
curl --fail --silent --show-error --location --retry 3 \
    "https://raw.githubusercontent.com/sgl-project/sglang/v${sglang_version}/docker/npu.Dockerfile" \
    --output "$dockerfile"

# note (ratish): the kernel releases carry no 910b archive, so the base takes the a3 one: it is built for the architecture both devices share and holds the 910b kernels of the project's own operators.
# The eight operators it builds from other sources are in it for a3 only, and its DeepEP is the a3 build.
patch --batch --forward --fuzz=0 --reject-file=- "$dockerfile" <<'PATCH'
--- npu.Dockerfile
+++ npu.Dockerfile
@@ -79,6 +79,7 @@
     case "$DEVICE_TYPE" in \
       950) MF_SOC_VERSION="A5" ;; \
       a3)  MF_SOC_VERSION="A3" ;; \
+      910b) MF_SOC_VERSION="A2" ;; \
       *)   echo "Unsupported DEVICE_TYPE for mfcli kernel install: $DEVICE_TYPE" >&2; \
            exit 1 ;; \
     esac; \
@@ -147,7 +148,7 @@
     mkdir /tmp/sgl-kernel-npu; \
     cd /tmp/sgl-kernel-npu; \
     wget \
-        "https://github.com/sgl-project/sgl-kernel-npu/releases/download/${SGLANG_KERNEL_NPU_TAG}/sgl-kernel-npu-${SGLANG_KERNEL_NPU_TAG}-torch${PYTORCH_VERSION}-py312-cann${CANN_VERSION}-${DEVICE_TYPE}-$(arch).zip"; \
+        "https://github.com/sgl-project/sgl-kernel-npu/releases/download/${SGLANG_KERNEL_NPU_TAG}/sgl-kernel-npu-${SGLANG_KERNEL_NPU_TAG}-torch${PYTORCH_VERSION}-py312-cann${CANN_VERSION}-a3-$(arch).zip"; \
     unzip ./*.zip; \
     ${PIP_INSTALL} --no-deps ./sgl_kernel_npu*.whl && \
     ${PIP_INSTALL} ./deep_ep*.whl ./torch_memory_saver*.whl && \
PATCH
mv -- "$dockerfile" npu.Dockerfile
