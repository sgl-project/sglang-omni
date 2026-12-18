#!/usr/bin/env bash
# Dedicated SGLang service venv for SGLive's vision/router LLM (:28903).
#
# SGLang 1.0.0, the release sglang-omni pins, isolates every multimodal request's
# KV cache namespace by its full media list on Qwen3.8 / Holo4 (#cached-token: 0).
# sgl-project/sglang#54426 keeps KV prefix sharing across requests with different
# media via four-sentinel span binding. Because :28903 is a standalone HTTP
# service, it runs from its own venv without changing sglang-omni's pinned venv.
#
# Usage:
#   examples/sglive/scripts/llm_service.sh install
#   examples/sglive/scripts/llm_service.sh serve <sglang.launch_server arguments>

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SGLIVE_LLM_VENV="${SGLIVE_LLM_VENV:-${REPO_ROOT}/.venv-sglive-llm}"
SGLIVE_LLM_PYTHON="${SGLIVE_LLM_VENV}/bin/python"
# Merge commit of https://github.com/sgl-project/sglang/pull/54426.
SGLANG_COMMIT="f4e7ab7dcbc9c7163e3eaa894c29414a127829c7"
SGLANG_REQUIREMENT="sglang @ git+https://github.com/sgl-project/sglang.git@${SGLANG_COMMIT}#subdirectory=python"
PYTHON_VERSION="3.12"
MARKER="${SGLIVE_LLM_VENV}/.sglang-commit"

install() {
  if [[ -f "${MARKER}" && "$(cat "${MARKER}")" == "${SGLANG_COMMIT}" ]]; then
    echo "SGLive LLM venv at ${SGLIVE_LLM_VENV} already has SGLang ${SGLANG_COMMIT}"
  else
    rm -rf "${SGLIVE_LLM_VENV}"
    echo "Building SGLive LLM venv at ${SGLIVE_LLM_VENV} with SGLang ${SGLANG_COMMIT}"
    uv venv --python "${PYTHON_VERSION}" "${SGLIVE_LLM_VENV}"
    SGLANG_BUILD_RUST_EXTS=none uv pip install \
      --python "${SGLIVE_LLM_PYTHON}" \
      --extra-index-url https://download.pytorch.org/whl/cu130 \
      --index-strategy unsafe-best-match \
      "${SGLANG_REQUIREMENT}" \
      "nvidia-cuda-nvcc==13.0.*" "nvidia-cuda-crt==13.0.*" "nvidia-nvvm==13.0.*"
    cu13="${SGLIVE_LLM_VENV}/lib/python${PYTHON_VERSION}/site-packages/nvidia/cu13"
    if [[ -d "${cu13}" ]]; then
      [[ -e "${cu13}/lib64" ]] || ln -s lib "${cu13}/lib64"
      if [[ -e "${cu13}/lib/libcudart.so.13" && ! -e "${cu13}/lib/libcudart.so" ]]; then
        ln -s libcudart.so.13 "${cu13}/lib/libcudart.so"
      fi
    fi
  fi

  "${SGLIVE_LLM_PYTHON}" - <<'PY'
from importlib.metadata import version

from sglang.srt.managers.req_types import media_kv_namespace_identities

assert callable(media_kv_namespace_identities)
found = {
    name: version(name).split("+")[0]
    for name in ("torch", "flashinfer-python", "sglang-kernel")
}
print(f"SGLive LLM venv checked: {found}")
PY
  echo "${SGLANG_COMMIT}" > "${MARKER}"
}

serve() {
  if [[ ! -f "${MARKER}" || "$(cat "${MARKER}")" != "${SGLANG_COMMIT}" ]]; then
    echo "ERROR: no SGLive LLM venv with SGLang ${SGLANG_COMMIT} at ${SGLIVE_LLM_VENV}. Run $0 install first." >&2
    exit 1
  fi
  cu13="${SGLIVE_LLM_VENV}/lib/python${PYTHON_VERSION}/site-packages/nvidia/cu13"
  if [[ -d "${cu13}" ]]; then
    export CUDA_HOME="${cu13}"
    export PATH="${cu13}/bin:${SGLIVE_LLM_VENV}/bin:${PATH}"
    export LD_LIBRARY_PATH="${cu13}/lib:${cu13}/lib64:${LD_LIBRARY_PATH:-}"
  fi
  exec "${SGLIVE_LLM_PYTHON}" -m sglang.launch_server --enable-cache-report "$@"
}

case "${1:-}" in
  install) install ;;
  serve) shift; serve "$@" ;;
  *) sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
