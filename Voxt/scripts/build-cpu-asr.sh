#!/usr/bin/env bash
set -euo pipefail

VOXT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHERPA_VERSION="${SHERPA_VERSION:-v2.0.4}"
OUT_DIR=""
SHERPA_ROOT="${SHERPA_ONNX_ROOT:-}"
SILERO_VAD="${SILERO_VAD_ONNX:-}"
SKIP_TESTS=0
SKIP_VAD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    --sherpa-root)
      SHERPA_ROOT="$2"
      shift 2
      ;;
    --silero-vad)
      SILERO_VAD="$2"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --skip-vad)
      SKIP_VAD=1
      shift
      ;;
    *)
      echo "usage: $0 [--out DIR] [--sherpa-root DIR] [--silero-vad PATH] [--skip-tests] [--skip-vad]" >&2
      exit 2
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
ARCHIVE_SHA256=""
case "${OS}/${ARCH}" in
  Darwin/arm64)
    PLATFORM="darwin-arm64"
    ARCHIVE="sherpa-onnx-${SHERPA_VERSION}-osx-arm64-shared-no-tts.tar.bz2"
    [[ "${SHERPA_VERSION}" == "v2.0.4" ]] && ARCHIVE_SHA256="3cc8adbcccd438e6246c830ad27dff1bae7606fe83353a0af513b4c920dda824"
    ;;
  Darwin/x86_64)
    PLATFORM="darwin-amd64"
    ARCHIVE="sherpa-onnx-${SHERPA_VERSION}-osx-x64-shared-no-tts.tar.bz2"
    [[ "${SHERPA_VERSION}" == "v2.0.4" ]] && ARCHIVE_SHA256="d91a4de138514c454adc7f5c684358e1a8d32b6478ea0ac53529b3ff0e72598c"
    ;;
  Linux/x86_64)
    PLATFORM="linux-amd64"
    ARCHIVE="sherpa-onnx-${SHERPA_VERSION}-linux-x64-shared-no-tts.tar.bz2"
    [[ "${SHERPA_VERSION}" == "v2.0.4" ]] && ARCHIVE_SHA256="cfcec5d93bf52bd3d4653fe766a6cf6018ca2986563a4245617b9353c1eb1327"
    ;;
  Linux/aarch64 | Linux/arm64)
    PLATFORM="linux-arm64"
    ARCHIVE="sherpa-onnx-${SHERPA_VERSION}-linux-aarch64-shared-cpu.tar.bz2"
    [[ "${SHERPA_VERSION}" == "v2.0.4" ]] && ARCHIVE_SHA256="e17a7c8a8871863f7d6ea5521d33b1ac9700dbf5ee131772834fbe17a1eced4e"
    ;;
  *)
    echo "unsupported platform: ${OS}/${ARCH}" >&2
    exit 1
    ;;
esac

SILERO_VAD_SHA256="6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396"

verify_sha256() {
  local file="$1" expected="$2" actual
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "${file}" | awk '{print $1}')"
  else
    actual="$(shasum -a 256 "${file}" | awk '{print $1}')"
  fi
  if [[ "${actual}" != "${expected}" ]]; then
    echo "SHA-256 mismatch for ${file}: got ${actual}, want ${expected}" >&2
    rm -f "${file}"
    exit 1
  fi
}

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${VOXT_DIR}/resources/${PLATFORM}/omni"
fi

BUILD_DIR="${VOXT_DIR}/build/cpu-asr"
DEPS_DIR="${VOXT_DIR}/build/deps"

if [[ -z "${SHERPA_ROOT}" ]]; then
  UNPACK_DIR="${DEPS_DIR}/sherpa-onnx-${SHERPA_VERSION}-${PLATFORM}"
  CAPI_HEADER="$(find "${UNPACK_DIR}" -name 'c-api.h' 2>/dev/null | head -n 1 || true)"
  if [[ -z "${CAPI_HEADER}" ]]; then
    mkdir -p "${DEPS_DIR}" "${UNPACK_DIR}"
    ARCHIVE_PATH="${DEPS_DIR}/${ARCHIVE}"
    if [[ ! -f "${ARCHIVE_PATH}" ]]; then
      URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/${SHERPA_VERSION}/${ARCHIVE}"
      echo "Downloading ${URL}"
      curl -fsSL -L -o "${ARCHIVE_PATH}" "${URL}"
    fi
    if [[ -n "${ARCHIVE_SHA256}" ]]; then
      verify_sha256 "${ARCHIVE_PATH}" "${ARCHIVE_SHA256}"
    fi
    tar -xf "${ARCHIVE_PATH}" -C "${UNPACK_DIR}"
    CAPI_HEADER="$(find "${UNPACK_DIR}" -name 'c-api.h' | head -n 1)"
  fi
  SHERPA_ROOT="$(dirname "$(dirname "$(dirname "$(dirname "${CAPI_HEADER}")")")")"
fi

cmake -S "${VOXT_DIR}/cpu-asr" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSHERPA_ONNX_ROOT="${SHERPA_ROOT}"

NPROC=4
if command -v nproc >/dev/null 2>&1; then
  NPROC="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then
  NPROC="$(sysctl -n hw.ncpu)"
fi
cmake --build "${BUILD_DIR}" -j"${NPROC}"

if [[ "${SKIP_TESTS}" -eq 0 ]]; then
  ctest --test-dir "${BUILD_DIR}" --output-on-failure
fi

BIN_DIR="${OUT_DIR}/bin"
mkdir -p "${BIN_DIR}"
cp -f "${BUILD_DIR}/cpu_asr_server" "${BIN_DIR}/cpu_asr_server"
chmod 755 "${BIN_DIR}/cpu_asr_server"
cp -f "${BUILD_DIR}/voiceprint_encoder" "${BIN_DIR}/voiceprint_encoder"
chmod 755 "${BIN_DIR}/voiceprint_encoder"

if [[ "${OS}" == "Darwin" ]]; then
  find "${SHERPA_ROOT}" -name '*.dylib' -exec cp -fP {} "${BIN_DIR}/" \;
  install_name_tool -add_rpath "@loader_path" "${BIN_DIR}/cpu_asr_server" 2>/dev/null || true
  install_name_tool -add_rpath "@loader_path" "${BIN_DIR}/voiceprint_encoder" 2>/dev/null || true
  if command -v codesign >/dev/null 2>&1; then
    for lib in "${BIN_DIR}"/*.dylib; do
      [[ -f "${lib}" && ! -L "${lib}" ]] || continue
      codesign --force --sign - "${lib}"
    done
    codesign --force --sign - "${BIN_DIR}/cpu_asr_server"
    codesign --force --sign - "${BIN_DIR}/voiceprint_encoder"
  fi
else
  find "${SHERPA_ROOT}" -name '*.so*' -exec cp -fP {} "${BIN_DIR}/" \;
fi

if [[ "${SKIP_VAD}" -eq 0 ]]; then
  if [[ -z "${SILERO_VAD}" ]]; then
    SILERO_CACHE="${DEPS_DIR}/silero_vad_v5.onnx"
    if [[ ! -f "${SILERO_CACHE}" ]]; then
      mkdir -p "${DEPS_DIR}"
      curl -fsSL -L -o "${SILERO_CACHE}" "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx"
    fi
    verify_sha256 "${SILERO_CACHE}" "${SILERO_VAD_SHA256}"
    SILERO_VAD="${SILERO_CACHE}"
  fi
  cp -f "${SILERO_VAD}" "${BIN_DIR}/silero_vad_v5.onnx"
fi

echo "Staged pure-CPU runtime in ${BIN_DIR}"
