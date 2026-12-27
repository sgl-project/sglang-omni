#!/usr/bin/env bash
# Builds the Omni native runtime for Windows x64 (sglang_omni_mlx/native on MLX's
# CUDA backend) and stages what Voxt runs of it where mygo ships it:
# resources/windows-amd64/omni/ becomes <install dir>/omni/ (internal/omni Locate):
# the speech recognition servers (qwen3_asr_server.exe, its copy
# silero_vad_server.exe, whisper, parakeet, sensevoice, cohere, nemotron and moss),
# MLX and the CUDA headers and MSVC runtime they load, without NVIDIA's CUDA
# libraries, which Voxt downloads with the first MLX model
# (internal/models/cuda.go); and in omni/executorch/ the same servers for the
# models exported for ExecuTorch, with what those load. It needs an NVIDIA GPU
# and driver to run.
#
#   scripts/build-omni-windows.sh            # build and stage it for the installer
#   scripts/build-omni-windows.sh --out DIR  # stage it in DIR (for VOXTNEW_OMNI_RUNTIME)
#
# It runs sglang_omni_mlx/native/scripts/build_runtime_windows.ps1 and
# build_executorch_windows.ps1 beside it (Visual Studio 2022, CUDA Toolkit 13,
# CMake, Ninja); $OMNI_WORK keeps its build tree (default
# build/omni-windows), $CUDNN_DIR an unpacked cuDNN archive to build against.
set -euo pipefail

if [[ "$(go env GOOS)" != "windows" ]]; then
  echo "The Windows Omni runtime must be built on Windows." >&2
  exit 1
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/resources/windows-amd64/omni"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) [[ -n "${2:-}" ]] || { echo "--out needs a directory" >&2; exit 1; }
      OUT="$(mkdir -p "$2" && cd "$2" && pwd)"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
NATIVE="${OMNI_NATIVE:-$ROOT/../sglang_omni_mlx/native}"
WORK="${OMNI_WORK:-$ROOT/build/omni-windows}"
mkdir -p "$WORK"

args=(-Output "$(cygpath -w "$WORK/runtime")" -Work "$(cygpath -w "$WORK/work")")
[[ -n "${CUDNN_DIR:-}" ]] && args+=(-CudnnDir "$(cygpath -w "$CUDNN_DIR")")
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$NATIVE/scripts/build_runtime_windows.ps1")" "${args[@]}"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$NATIVE/scripts/build_executorch_windows.ps1")" \
  -Output "$(cygpath -w "$WORK/executorch")" -Work "$(cygpath -w "$WORK/work/executorch")"

# Only what Voxt runs: the speech servers, Qwen3-ASR's Silero copy (so that Task
# Manager tells the voice detector from the speech model), and what they load.
RT="$WORK/runtime"
rm -rf "$OUT"
mkdir -p "$OUT/bin"
cp -f "$RT/bin/qwen3_asr_server.exe" "$OUT/bin/"
cp -f "$RT/bin/qwen3_asr_server.exe" "$OUT/bin/silero_vad_server.exe"
servers=(whisper_server parakeet_server sensevoice_server cohere_transcribe_server
  nemotron_asr_server moss_transcribe_diarize_server)
for server in "${servers[@]}"; do
  cp -f "$RT/bin/$server.exe" "$OUT/bin/"
done
cp -f "$RT/bin/"*.dll "$OUT/bin/"
rm -f "$OUT/bin/"{cublasLt64_,cufft64_,nvrtc}*.dll
cp -rf "$RT/bin/include" "$OUT/bin/"
cp -rf "$RT/nvidia" "$OUT/"
mkdir -p "$OUT/executorch"
cp -f "$WORK/executorch/"*.exe "$WORK/executorch/"*.dll "$OUT/executorch/"
cp -f "$OUT/executorch/qwen3_asr_server.exe" "$OUT/executorch/silero_vad_server.exe"
probe="$("$OUT/bin/qwen3_asr_server.exe" --model-kind none 2>&1 || true)"
if [[ "$probe" != *"--model-kind must be"* ]]; then
  echo "the staged qwen3_asr_server does not start: $probe" >&2
  exit 1
fi
for server in "${servers[@]}"; do
  probe="$("$OUT/bin/$server.exe" --model-kind none 2>&1 || true)"
  if [[ "$probe" != *"only --model-kind"* ]]; then
    echo "the staged $server does not start: $probe" >&2
    exit 1
  fi
done
for server in qwen3_asr_server "${servers[@]}"; do
  probe="$("$OUT/executorch/$server.exe" --model-kind none 2>&1 || true)"
  if [[ "$probe" != *"--model-kind"* ]]; then
    echo "the staged ExecuTorch $server does not start: $probe" >&2
    exit 1
  fi
done
du -sh "$OUT" | sed "s|^|staged |"
echo "VOXTNEW_OMNI_RUNTIME=$OUT"
