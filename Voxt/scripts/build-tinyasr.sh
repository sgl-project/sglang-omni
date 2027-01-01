#!/usr/bin/env bash
set -euo pipefail

VOXT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TINYASR_REV="8bdecc4d2bdd3eb53f3c7961372f8b102ea86dd0"
OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    *)
      echo "usage: $0 [--out DIR]" >&2
      exit 2
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
case "${OS}/${ARCH}" in
  Darwin/arm64) PLATFORM="darwin-arm64" ;;
  Darwin/x86_64) PLATFORM="darwin-amd64" ;;
  Linux/x86_64) PLATFORM="linux-amd64" ;;
  Linux/aarch64 | Linux/arm64) PLATFORM="linux-arm64" ;;
  *)
    echo "unsupported platform: ${OS}/${ARCH}" >&2
    exit 1
    ;;
esac

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${VOXT_DIR}/resources/${PLATFORM}/omni"
fi

DEPS_DIR="${VOXT_DIR}/build/deps"
TINYASR_SRC="${DEPS_DIR}/tinyasr-${TINYASR_REV}"
if [[ ! -f "${TINYASR_SRC}/Cargo.toml" ]]; then
  mkdir -p "${DEPS_DIR}"
  rm -rf "${TINYASR_SRC}"
  git clone --filter=blob:none --no-checkout --depth=1 \
    https://github.com/dkaraush/tinyasr.git "${TINYASR_SRC}"
  git -C "${TINYASR_SRC}" fetch --depth=1 origin "${TINYASR_REV}"
  git -C "${TINYASR_SRC}" sparse-checkout init --cone
  git -C "${TINYASR_SRC}" sparse-checkout set src include
  git -C "${TINYASR_SRC}" checkout "${TINYASR_REV}"
fi

cargo build --release --manifest-path "${VOXT_DIR}/tinyasr-server/Cargo.toml"

BIN_DIR="${OUT_DIR}/bin"
mkdir -p "${BIN_DIR}"
cp -f "${VOXT_DIR}/tinyasr-server/target/release/tinyasr_server" "${BIN_DIR}/tinyasr_server"
chmod 755 "${BIN_DIR}/tinyasr_server"
if [[ "${OS}" == "Darwin" ]] && command -v codesign >/dev/null 2>&1; then
  codesign --force --sign "${VOXTNEW_SIGN_IDENTITY:--}" "${BIN_DIR}/tinyasr_server"
fi

echo "Staged tinyasr_server in ${BIN_DIR}"
