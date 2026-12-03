#!/usr/bin/env bash
set -euo pipefail

output_directory="${1:?Usage: prepare_sglang_a2.sh OUTPUT_DIRECTORY}"
script_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sglang_ref="$(python3 "$script_directory/config.py" --get sglang-base-ref)"

# note (cocoa-liu): The pinned CANN 9.2 bases and kernel release omit A2. Build the same recipe with an A2 kernel target before the shared Omni image build; A3 and 950 keep their published bases.
mkdir -p -- "$output_directory"
cd -- "$output_directory"
dockerfile="$(mktemp npu.Dockerfile.XXXXXX)"
trap 'rm -f -- "$dockerfile"' EXIT
curl --fail --silent --show-error --location --retry 3 \
    "https://raw.githubusercontent.com/sgl-project/sglang/${sglang_ref}/docker/npu.Dockerfile" \
    --output "$dockerfile"

# note (cocoa-liu): Pin both SGLang checkouts and build every released kernel component for A2; MemFabric and the compiler use different SoC names.
patch --batch --forward --fuzz=0 --reject-file=- "$dockerfile" <<'PATCH'
--- npu.Dockerfile
+++ npu.Dockerfile
@@ -1,3 +1,4 @@
+# syntax=docker/dockerfile:1.7
 ARG CANN_VERSION=9.2.0
 ARG DEVICE_TYPE=950
 ARG OS=ubuntu22.04
@@ -25,10 +26,10 @@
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
@@ -132,6 +133,7 @@
     case "$DEVICE_TYPE" in \
       950) MF_SOC_VERSION="A5" ;; \
       a3)  MF_SOC_VERSION="A3" ;; \
+      910b) MF_SOC_VERSION="A2" ;; \
       *)   echo "Unsupported DEVICE_TYPE for mfcli kernel install: $DEVICE_TYPE" >&2; \
            exit 1 ;; \
     esac; \
@@ -178,7 +180,8 @@
     fi

 #Install SGLang
-RUN git clone https://github.com/sgl-project/sglang --branch ${SGLANG_TAG} /sgl-workspace/sglang && \
+RUN git clone https://github.com/sgl-project/sglang /sgl-workspace/sglang && \
+    git -C /sgl-workspace/sglang checkout "${SGLANG_TAG}" && \
     cd /sgl-workspace/sglang/python && rm -rf pyproject.toml && mv pyproject_npu.toml pyproject.toml && \
     ${PIP_INSTALL} -v -e .[all_npu]

@@ -209,12 +212,33 @@
     ldconfig; \
     ldconfig -p | grep libmmpa.so

-RUN set -eux; \
-    mkdir /tmp/sgl-kernel-npu; \
-    cd /tmp/sgl-kernel-npu; \
-    wget \
-      "https://github.com/sgl-project/sgl-kernel-npu/releases/download/${SGLANG_KERNEL_NPU_TAG}/sgl-kernel-npu-${SGLANG_KERNEL_NPU_TAG}-torch${PYTORCH_VERSION}-py312-cann${CANN_VERSION}-${DEVICE_TYPE}-$(arch).zip"; \
-    unzip ./*.zip; \
+RUN /bin/bash <<'BUILD_KERNEL'
+set -eo pipefail
+python3 -m pip install --no-cache-dir setuptools build packaging pyyaml
+git clone --depth 1 --branch "${SGLANG_KERNEL_NPU_TAG}" --recurse-submodules \
+    https://github.com/sgl-project/sgl-kernel-npu.git /tmp/sgl-kernel-npu
+cd /tmp/sgl-kernel-npu
+patch --batch --forward --fuzz=0 --reject-file=- python/sgl_kernel_npu/build_tools/third_party.py <<'SOC_PATCH'
+--- third_party.py
++++ third_party.py
+@@ -20,7 +20,7 @@
+ _ADAPTERS = {"ops_transformer", "cann_recipes_infer"}
+
+ # Third-party builds use a single SoC target for each architecture.
+-_SOC_BY_ARCH = {"2201": "ascend910_93", "3510": "ascend950"}
++_SOC_BY_ARCH = {"2201": "ascend910b", "3510": "ascend950"}
+
+
+ @lru_cache(maxsize=None)
+SOC_PATCH
+source /usr/local/Ascend/ascend-toolkit/set_env.sh
+export TORCH_DEVICE_BACKEND_AUTOLOAD=0
+export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/runtime/lib64/stub:${ASCEND_HOME_PATH}/$(arch)-linux/devlib:${LD_LIBRARY_PATH}"
+bash build.sh -a deepep Ascend910B1
+bash build.sh -a attentions
+bash build.sh -a memory-saver
+python3 setup.py --arch-version 2201 --ops all --artifact wheel --jobs "$(nproc)"
+cd /tmp/sgl-kernel-npu/output
     ${PIP_INSTALL} \
         ./sgl_kernel_npu*.whl \
         ./deep_ep*.whl \
@@ -224,5 +248,6 @@
     ln -sf deep_ep/deep_ep_cpp*.so; \
     cd /; \
     rm -rf /tmp/sgl-kernel-npu
+BUILD_KERNEL

 CMD ["/bin/bash"]
PATCH
mv -- "$dockerfile" npu.Dockerfile
