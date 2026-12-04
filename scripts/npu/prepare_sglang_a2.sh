#!/usr/bin/env bash
set -euo pipefail

output_directory="${1:?Usage: prepare_sglang_a2.sh OUTPUT_DIRECTORY}"
script_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sglang_ref="$(python3 "$script_directory/config.py" --get sglang-base-ref)"
kernel_release_url="$(python3 "$script_directory/config.py" --get kernel-a2-release-url)"
kernel_sha256="$(python3 "$script_directory/config.py" --get kernel-a2-sha256)"

# note (cocoa-liu): The pinned CANN 9.2 bases and kernel release omit A2. Use the same recipe with prebuilt A2 kernels before the shared Omni image build.
mkdir -p -- "$output_directory"
cd -- "$output_directory"
dockerfile="$(mktemp npu.Dockerfile.XXXXXX)"
trap 'rm -f -- "$dockerfile"' EXIT
curl --fail --silent --show-error --location --retry 3 \
    "https://raw.githubusercontent.com/sgl-project/sglang/${sglang_ref}/docker/npu.Dockerfile" \
    --output "$dockerfile"

# note (cocoa-liu): Pin both SGLang checkouts and reuse the recipe's kernel versions with the A2 release archive.
patch --batch --forward --fuzz=0 --reject-file=- "$dockerfile" <<'PATCH'
--- npu.Dockerfile
+++ npu.Dockerfile
@@ -25,10 +25,10 @@
         protobuf-compiler \
     && rm -rf /var/lib/apt/lists/*

-RUN git clone --depth 1 --single-branch \
-        --branch "${SGLANG_TAG}" \
+RUN git clone \
         https://github.com/sgl-project/sglang.git \
         /src/sglang \
+    && git -C /src/sglang checkout "${SGLANG_TAG}" \
     && curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf \
         https://sh.rustup.rs \
         | sh -s -- -y --profile minimal --default-toolchain none \
@@ -132,6 +132,7 @@
     case "$DEVICE_TYPE" in \
       950) MF_SOC_VERSION="A5" ;; \
       a3)  MF_SOC_VERSION="A3" ;; \
+      910b) MF_SOC_VERSION="A2" ;; \
       *)   echo "Unsupported DEVICE_TYPE for mfcli kernel install: $DEVICE_TYPE" >&2; \
            exit 1 ;; \
     esac; \
@@ -178,7 +179,8 @@
     fi

 #Install SGLang
-RUN git clone https://github.com/sgl-project/sglang --branch ${SGLANG_TAG} /sgl-workspace/sglang && \
+RUN git clone https://github.com/sgl-project/sglang /sgl-workspace/sglang && \
+    git -C /sgl-workspace/sglang checkout "${SGLANG_TAG}" && \
     cd /sgl-workspace/sglang/python && rm -rf pyproject.toml && mv pyproject_npu.toml pyproject.toml && \
     ${PIP_INSTALL} -v -e .[all_npu]

@@ -209,12 +211,16 @@
     ldconfig; \
     ldconfig -p | grep libmmpa.so

+ARG KERNEL_A2_RELEASE_URL
+ARG KERNEL_A2_SHA256
+
 RUN set -eux; \
     mkdir /tmp/sgl-kernel-npu; \
     cd /tmp/sgl-kernel-npu; \
-    wget \
-      "https://github.com/sgl-project/sgl-kernel-npu/releases/download/${SGLANG_KERNEL_NPU_TAG}/sgl-kernel-npu-${SGLANG_KERNEL_NPU_TAG}-torch${PYTORCH_VERSION}-py312-cann${CANN_VERSION}-${DEVICE_TYPE}-$(arch).zip"; \
+    kernel_archive="sgl-kernel-npu-${SGLANG_KERNEL_NPU_TAG}-torch${PYTORCH_VERSION}-py312-cann${CANN_VERSION}-${DEVICE_TYPE}-$(arch).zip"; \
+    wget "${KERNEL_A2_RELEASE_URL}/${kernel_archive}"; \
+    printf '%s  %s\n' "$KERNEL_A2_SHA256" "$kernel_archive" | sha256sum --check -; \
     unzip ./*.zip; \
     ${PIP_INSTALL} \
         ./sgl_kernel_npu*.whl \
         ./deep_ep*.whl \
PATCH
{
    printf 'ARG KERNEL_A2_RELEASE_URL=%s\n' "$kernel_release_url"
    printf 'ARG KERNEL_A2_SHA256=%s\n' "$kernel_sha256"
    cat "$dockerfile"
} > npu.Dockerfile
