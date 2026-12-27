// SPDX-License-Identifier: Apache-2.0
// Silero VAD as a model of asr_service, which serves no transcriptions.
#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/asr_service.h"
#include "common/engine.h"
#include "common/wav.h"
#include "silero_vad/vad_service.h"

namespace silero_vad {

class SileroVADModel : public asr_service::ServedModel {
public:
  explicit SileroVADModel(const std::filesystem::path &model_directory)
      : service_(model_directory) {
    // Note (Jiaxin Deng): freed MLX buffers go back to the system, so an idle
    // server holds only the model.
    omni_server::SetCacheLimit(0);
#if !defined(__APPLE__)
    // Note (Jiaxin Deng): as Qwen3-ASR's WarmKernels; a cold first VAD call
    // otherwise takes 16 s of NVRTC.
    const std::vector<float> second(omni_common::kSampleRate);
    service_.SpeechTimestamps(second, service_.defaults());
    StreamState state;
    service_.FeedSamples(second, state);
#endif
  }

  asr_service::Transcription
  Prepare(std::vector<float>, const asr_service::FormFields &) const override {
    throw std::logic_error("silero_vad serves no transcriptions");
  }
  bool Transcribes() const override { return false; }
  std::map<std::string, int>
  RequestStates(const omni_server::TranscriptionWorker &) const override {
    return service_.RequestStates();
  }
  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &) override {
    service_.Register(context);
  }

private:
  VADService service_;
};

} // namespace silero_vad
