#!/usr/bin/env bash
# The chat service for Inkling-2-Mini, from a venv of its own.
#
# SGLang 1.0.0, the release sglang-omni pins, has no Inkling-2-Mini model code,
# so the chat service runs from an SGLang commit that adds it. That commit lives
# in a venv apart from the one sglang-omni runs in, so no other model runs on it.
#
# Usage:
#   examples/streaming_cascade/inkling_chat_service.sh install
#   examples/streaming_cascade/inkling_chat_service.sh serve <sglang.launch_server arguments>
#
# The venv is INKLING_VENV, by default .venv-inkling in the repository.
# install builds it once per pinned commit and checks it; serve runs
# sglang_omni.models.streaming_cascade.chat_service from it with the arguments.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
INKLING_VENV="${INKLING_VENV:-${REPO_ROOT}/.venv-inkling}"
INKLING_PYTHON="${INKLING_VENV}/bin/python"
# The merge commit of https://github.com/sgl-project/sglang/pull/51926, which adds
# Inkling-2-Mini and DSpark.
SGLANG_COMMIT="48177212585eeaabca4db7e434c00a9c8a7ae604"
SGLANG_REQUIREMENT="sglang @ git+https://github.com/sgl-project/sglang.git@${SGLANG_COMMIT}#subdirectory=python"
PYTHON_VERSION="3.12"
MARKER="${INKLING_VENV}/.sglang-commit"
AOT_MARKER="${INKLING_VENV}/.flashinfer-sampling-aot.json"
AOT_HELPER="${REPO_ROOT}/examples/streaming_cascade/inkling_sampling_aot.py"

install() {
  if [[ -f "${MARKER}" && "$(cat "${MARKER}")" == "${SGLANG_COMMIT}" ]]; then
    echo "Inkling venv at ${INKLING_VENV} already has SGLang ${SGLANG_COMMIT}"

    if [[ -f "${AOT_MARKER}" ]] &&
        "${INKLING_PYTHON}" "${AOT_HELPER}" check "${AOT_MARKER}"; then
      echo "Previously verified FlashInfer sampling AOT is still valid"
      return 0
    fi
  else
    rm -rf "${INKLING_VENV}"
    echo "Building the Inkling venv at ${INKLING_VENV} with SGLang ${SGLANG_COMMIT}"
    uv venv --python "${PYTHON_VERSION}" "${INKLING_VENV}"
    # SGLang builds its Rust extensions only with a Rust toolchain, which the CI image lacks; Inkling's
    # chat service needs none of them (the radix tree falls back to Python, the others are opt-in).
    SGLANG_BUILD_RUST_EXTS=none uv pip install --python "${INKLING_PYTHON}" "${SGLANG_REQUIREMENT}"
  fi
  rm -f "${AOT_MARKER}"

  PYTHONPATH="${REPO_ROOT}" "${INKLING_PYTHON}" - <<'PY'
from importlib.metadata import version

from sglang.srt.models.registry import ModelRegistry
from sglang.srt.parser.inkling_output import InklingOutputParser

import sglang_omni.models.streaming_cascade.chat_service  # noqa: F401

expected = {"torch": "2.14.1", "flashinfer-python": "0.7.4", "sglang-kernel": "0.4.11"}
found = {name: version(name).split("+")[0] for name in expected}
assert found == expected, f"Inkling venv has {found}, expected {expected}"
assert "Inkling2LoopForConditionalGeneration" in ModelRegistry.get_supported_archs()
missing = [name for name in ("_parse", "_tool_call", "_recover_message", "_payload_ids", "_content_kind_id") if not hasattr(InklingOutputParser, name)]
assert not missing, f"InklingOutputParser has no {missing}, which chat_service overrides or calls"
print(f"Inkling venv checked: {found}")
PY

  if "${INKLING_PYTHON}" - <<'PY'
from flashinfer.jit.env import get_aot_artifacts

raise SystemExit(not get_aot_artifacts("sampling"))
PY
  then
    echo "Compatible FlashInfer sampling AOT artifact found"
  else
    echo "No compatible FlashInfer sampling AOT artifact found; trying the minimal provider installer"
    # FlashInfer 0.7.4 uses pip to resolve the minimal provider wheels.
    if "${INKLING_PYTHON}" -m pip --version >/dev/null 2>&1 || uv pip install --python "${INKLING_PYTHON}" pip; then
      if ! "${INKLING_PYTHON}" -m flashinfer install-jit-cache-wheel --mode minimal; then
        echo "WARNING: FlashInfer sampling AOT installation failed; the existing warmup will use JIT fallback." >&2
      fi
    else
      echo "WARNING: Could not install pip for FlashInfer's minimal installer; the existing warmup will use JIT fallback." >&2
    fi
  fi

  if PYTHONPATH="${REPO_ROOT}" "${INKLING_PYTHON}" \
      "${AOT_HELPER}" verify "${AOT_MARKER}"; then
    echo "FlashInfer sampling AOT verified with JIT disabled"
  else
    echo "WARNING: Sampling AOT verification unsuccessful; using normal sampling warmup." >&2

    PYTHONPATH="${REPO_ROOT}" "${INKLING_PYTHON}" - <<'PY'
import sglang  # noqa: F401

from flashinfer.sampling import get_sampling_module

get_sampling_module()
PY
  fi

  echo "${SGLANG_COMMIT}" > "${MARKER}"
}

serve() {
  if [[ ! -f "${MARKER}" || "$(cat "${MARKER}")" != "${SGLANG_COMMIT}" ]]; then
    echo "ERROR: no Inkling venv with SGLang ${SGLANG_COMMIT} at ${INKLING_VENV}; run $0 install first" >&2
    exit 1
  fi
  export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  exec "${INKLING_VENV}/bin/python" -m sglang_omni.models.streaming_cascade.chat_service "$@"
}

case "${1:-}" in
  install) install ;;
  serve) shift; serve "$@" ;;
  *) sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
