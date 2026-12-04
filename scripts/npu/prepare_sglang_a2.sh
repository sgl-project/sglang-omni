#!/usr/bin/env bash
set -euo pipefail

output_directory="${1:?Usage: prepare_sglang_a2.sh OUTPUT_DIRECTORY}"
script_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dockerfile_ref="$(python3 "$script_directory/config.py" --get sglang-dockerfile-ref)"
kernel_release_url="$(python3 "$script_directory/config.py" --get kernel-a2-release-url)"
kernel_sha256="$(python3 "$script_directory/config.py" --get kernel-a2-sha256)"

mkdir -p -- "$output_directory"
cd -- "$output_directory"
dockerfile="$(mktemp npu.Dockerfile.XXXXXX)"
trap 'rm -f -- "$dockerfile"' EXIT
curl --fail --silent --show-error --location --retry 3 \
    "https://raw.githubusercontent.com/sgl-project/sglang/${dockerfile_ref}/docker/npu.Dockerfile" \
    --output "$dockerfile"

patch --batch --forward --fuzz=0 --reject-file=- "$dockerfile" <<'PATCH'
--- npu.Dockerfile
+++ npu.Dockerfile
@@ -132,6 +132,7 @@
     case "$DEVICE_TYPE" in \
       950) MF_SOC_VERSION="A5" ;; \
       a3)  MF_SOC_VERSION="A3" ;; \
+      910b) MF_SOC_VERSION="A2" ;; \
       *)   echo "Unsupported DEVICE_TYPE for mfcli kernel install: $DEVICE_TYPE" >&2; \
            exit 1 ;; \
     esac; \
@@ -209,12 +210,16 @@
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
