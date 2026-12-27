// SPDX-License-Identifier: Apache-2.0
// Server for Voxt on NVIDIA GPUs, one model per process on asr_service:
// qwen3_asr (OpenAI-style transcriptions, with the realtime API on
// /v1/realtime) from programs exported for ExecuTorch, or silero_vad
// (vad_service.h's API, no transcriptions) on the CPU.
#include <memory>

#include "common/asr_service.h"
#include "qwen3_asr/qwen3_asr_service.h"
#include "silero_vad/silero_vad_model.h"

int main(int argc, char **argv) {
  qwen3_asr::ServerOptions options;
  const asr_service::ServedKind qwen3_asr = qwen3_asr::QwenServedKind(options);
  // Voxt passes the realtime flags to every kind.
  asr_service::ServedKind silero_vad = qwen3_asr;
  silero_vad.model_kind = "silero_vad";
  // It also serves the GPUs older than the programs need.
  silero_vad.needs_gpu = false;
  silero_vad.load = [](const std::filesystem::path &model_directory) {
    return std::make_unique<silero_vad::SileroVADModel>(model_directory);
  };
  return asr_service::Serve(argc, argv, {qwen3_asr, silero_vad});
}
