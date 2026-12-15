// SPDX-License-Identifier: Apache-2.0
// HTTP and realtime transcription for Cohere Transcribe 2.
#include <memory>
#include <sstream>
#include <stdexcept>

#include "cohere2/cohere2_realtime.h"
#include "cohere2/cohere2_transcriber.h"
#include "common/asr_service.h"
#include "common/form.h"

namespace {

struct ServerSettings {
  std::string transcript_mode = "verbatim";
  int first_decode_ms = 100;
  int decode_interval_ms = 1000;
  double max_segment_seconds = 30.0;
  // The encoder layers' bits (0: float16), Cohere2Model's encoder_bits.
  int encoder_bits = 0;
};

class Cohere2ModelService : public asr_service::ServedModel {
public:
  Cohere2ModelService(const std::filesystem::path &model_directory,
                      const ServerSettings &settings)
      : transcriber_(model_directory, mlx::core::float16,
                     settings.encoder_bits),
        settings_(settings),
        realtime_settings_(cohere2_transcribe::MakeRealtimeSettings(
            settings.first_decode_ms, settings.decode_interval_ms,
            settings.max_segment_seconds)) {}

  asr_service::Transcription
  Prepare(std::vector<float> samples,
          const asr_service::FormFields &form) const override {
    cohere2_transcribe::Cohere2Options options = Defaults();
    options.language =
        asr_service::TextField(form, "language").value_or(options.language);
    options.transcript_mode = asr_service::TextField(form, "transcript_mode")
                                  .value_or(options.transcript_mode);
    const auto stop_on_token_loop =
        asr_service::TextField(form, "stop_on_token_loop");
    if (stop_on_token_loop.has_value()) {
      options.stop_on_token_loop = omni_common::FormFlag(stop_on_token_loop);
    } else {
    }
    options.max_new_tokens = asr_service::IntegerField(form, "max_new_tokens")
                                 .value_or(options.max_new_tokens);
    options.temperature = asr_service::NumberField(form, "temperature")
                              .value_or(options.temperature);
    options.chunk_duration_seconds =
        asr_service::NumberField(form, "chunk_duration")
            .value_or(options.chunk_duration_seconds);
    options.min_chunk_duration_seconds =
        asr_service::NumberField(form, "min_chunk_duration")
            .value_or(options.min_chunk_duration_seconds);
    options.Validate();
    return [this, samples = std::move(samples),
            options = std::move(options)](const std::atomic<bool> &cancel) {
      return transcriber_.Transcribe(samples, options, cancel);
    };
  }

  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &worker) override {
    realtime_sessions_ = [this, &worker](
                             omni_server::RealtimeConnection::Sender sender) {
      return std::make_shared<cohere2_transcribe::Cohere2RealtimeSession>(
          worker,
          [&transcriber =
               transcriber_](const std::vector<float> &samples,
                             const cohere2_transcribe::Cohere2Options &options,
                             const std::atomic<bool> &cancel) {
            return transcriber.Transcribe(samples, options, cancel);
          },
          Defaults(), realtime_settings_, std::move(sender));
    };
    asr_service::AddRealtimeHandler(context, realtime_sessions_);
  }

private:
  cohere2_transcribe::Cohere2Options Defaults() const {
    cohere2_transcribe::Cohere2Options options;
    options.transcript_mode = settings_.transcript_mode;
    return options;
  }

  cohere2_transcribe::Cohere2Transcriber transcriber_;
  const ServerSettings settings_;
  const cohere2_transcribe::RealtimeSettings realtime_settings_;
  asr_service::RealtimeFactory realtime_sessions_;
};

} // namespace

int main(int argc, char **argv) {
  ServerSettings settings;
  asr_service::ServedKind kind;
  kind.model_kind = "cohere_transcribe_2";
  kind.flags.emplace("--transcript-mode", [&](const std::string &value) {
    if (value != "verbatim" && value != "clean") {
      throw std::invalid_argument(
          "--transcript-mode must be verbatim or clean");
    } else {
    }
    settings.transcript_mode = value;
  });
  const auto numeric_flag = [&](const std::string &name, auto &target) {
    kind.flags.emplace(name, [name, &target](const std::string &value) {
      std::istringstream input(value);
      if (!(input >> target) || !input.eof()) {
        throw std::invalid_argument("invalid value for " + name);
      } else {
      }
    });
  };
  numeric_flag("--first-decode-ms", settings.first_decode_ms);
  numeric_flag("--decode-interval-ms", settings.decode_interval_ms);
  numeric_flag("--max-segment-seconds", settings.max_segment_seconds);
  numeric_flag("--encoder-bits", settings.encoder_bits);
  kind.check_flags = [&]() {
    if (settings.encoder_bits != 0 && settings.encoder_bits != 8) {
      throw std::invalid_argument("--encoder-bits must be 0 or 8");
    } else {
    }
    cohere2_transcribe::MakeRealtimeSettings(settings.first_decode_ms,
                                             settings.decode_interval_ms,
                                             settings.max_segment_seconds);
  };
  kind.load = [&](const std::filesystem::path &model_directory) {
    return std::make_unique<Cohere2ModelService>(model_directory, settings);
  };
  return asr_service::Serve(argc, argv, kind);
}
