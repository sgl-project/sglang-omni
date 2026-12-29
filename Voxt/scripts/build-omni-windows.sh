#!/usr/bin/env bash
# Builds the Omni native runtime for Windows x64 (sglang_omni_mlx/native on MLX's
# CUDA backend) and stages what Voxt runs of it where mygo ships it:
# resources/windows-amd64/omni/ becomes <install dir>/omni/ (internal/omni Locate):
# the speech recognition servers (qwen3_asr_server.exe, its copy
# silero_vad_server.exe, whisper, parakeet, sensevoice, cohere, nemotron and moss),
# MLX and the CUDA libraries, headers and MSVC runtime they load. It needs an NVIDIA GPU and driver to run.
#
#   scripts/build-omni-windows.sh            # build and stage it for the installer
#   scripts/build-omni-windows.sh --out DIR  # stage it in DIR (for VOXTNEW_OMNI_RUNTIME)
#
# It runs sglang_omni_mlx/native/scripts/build_runtime_windows.ps1 (Visual Studio
# 2022, CUDA Toolkit 13, CMake, Ninja); $OMNI_WORK keeps its build tree (default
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

# Only what Voxt runs: the speech servers, Qwen3-ASR's Silero copy (so that Task
# Manager tells the voice detector from the speech model), and what they load.
RT="$WORK/runtime"
rm -rf "$OUT"
mkdir -p "$OUT/bin"
cp -f "$RT/bin/meeting_voice_encoder.exe" "$OUT/bin/"
cp -f "$RT/bin/qwen3_asr_server.exe" "$OUT/bin/"
cp -f "$RT/bin/qwen3_asr_server.exe" "$OUT/bin/silero_vad_server.exe"
# Resolve the same server set the app exposes. Fail on an unmapped new backend.
server_names="$(cd "$ROOT" && CGO_ENABLED=0 go run ./scripts/runtime-map -platform windows -native "$NATIVE" -servers)"
read -r -a servers <<< "$server_names"
for server in "${servers[@]}"; do
  cp -f "$RT/bin/$server.exe" "$OUT/bin/"
done
cp -f "$RT/bin/"*.dll "$OUT/bin/"
cp -rf "$RT/bin/include" "$OUT/bin/"
cp -rf "$RT/nvidia" "$OUT/"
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
if [[ -f "$RT/bin/cpu_asr_server.exe" && -f "$RT/bin/voxtnew-speaker.exe" ]]; then
  cp -f "$RT/bin/voxtnew-speaker.exe" "$OUT/bin/voxtnew-speaker.exe"
  cp -f "$RT/bin/cpu_asr_server.exe" "$OUT/bin/cpu_asr_server.exe"
  if [[ -f "$RT/bin/silero_vad_v5.onnx" ]]; then
    cp -f "$RT/bin/silero_vad_v5.onnx" "$OUT/bin/silero_vad_v5.onnx"
  fi
else
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$ROOT/scripts/build-cpu-asr.ps1")" -OutDir "$(cygpath -w "$OUT")" -SkipTests
fi
probe="$("$OUT/bin/cpu_asr_server.exe" --model-kind qwen3_asr --model-directory NUL --cache-limit-mb -2 2>&1 || true)"
if [[ "$probe" != *"--cache-limit-mb must"* ]]; then
  echo "the staged cpu_asr_server does not start: $probe" >&2
  exit 1
fi
(cd "$ROOT" && CGO_ENABLED=0 go run ./scripts/runtime-map -platform windows -native "$NATIVE" -verify "$OUT/bin") > "$OUT/voxt-runtime.json"
du -sh "$OUT" | sed "s|^|staged |"
echo "VOXTNEW_OMNI_RUNTIME=$OUT"
