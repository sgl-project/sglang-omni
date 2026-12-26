// SPDX-License-Identifier: Apache-2.0
// Native MLX server for Voxt, one model per process on asr_service:
// qwen3_asr (OpenAI-style transcriptions, with the realtime API on
// /v1/realtime), silero_vad (vad_service.h's API, no transcriptions) or
// sortformer (sortformer_service.h's API, no transcriptions).
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "common/asr_service.h"
#include "common/engine.h"
#include "qwen3_asr/qwen3_asr_service.h"
#include "silero_vad/silero_vad_model.h"
#include "sortformer/sortformer_service.h"

namespace {

class SortformerModel : public asr_service::ServedModel {
public:
  explicit SortformerModel(const std::filesystem::path &model_directory)
      : service_(model_directory) {
    omni_server::SetCacheLimit(0);
  }

  asr_service::Transcription
  Prepare(std::vector<float>, const asr_service::FormFields &) const override {
    throw std::logic_error("sortformer serves no transcriptions");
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
  sortformer::SortformerService service_;
};

} // namespace

int main(int argc, char **argv) {
  qwen3_asr::ServerOptions options;
  const asr_service::ServedKind qwen3_asr = qwen3_asr::QwenServedKind(options);
  // Note (khazic): Voxt passes the realtime flags to every kind.
  asr_service::ServedKind silero_vad = qwen3_asr;
  silero_vad.model_kind = "silero_vad";
  silero_vad.load = [](const std::filesystem::path &model_directory) {
    return std::make_unique<silero_vad::SileroVADModel>(model_directory);
  };
  asr_service::ServedKind sortformer = qwen3_asr;
  sortformer.model_kind = "sortformer";
  sortformer.load = [](const std::filesystem::path &model_directory) {
    return std::make_unique<SortformerModel>(model_directory);
  };
  return asr_service::Serve(argc, argv, {qwen3_asr, silero_vad, sortformer});
}
