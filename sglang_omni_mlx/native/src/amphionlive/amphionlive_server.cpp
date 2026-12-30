// SPDX-License-Identifier: Apache-2.0
// Serves AmphionLive-1.0 on /v1/realtime: 80 ms full-duplex spoken dialogue,
// with Qwen3-TTS speaking its replies when --talker-model-path is given.
// Usage:
//   amphionlive_server --model-path DIR [--encoder-path DIR] [--vad-path DIR]
//       [--talker-model-path DIR] [--speaker NAME]
//       [--output-sample-rate 24000|48000] [--mode qa|delegation]
//       [--language en|zh] [--max-context-tokens N] [--idle-pause 0|1]
//       [--full-precision] [--host H] [--port P]
//   amphionlive_server --supervised --model-kind amphionlive
//       --model-directory DIR [--host H] [--port P]
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "amphionlive/amphionlive_config.h"
#include "amphionlive/amphionlive_realtime.h"
#include "amphionlive/amphionlive_session.h"
#include "civetweb.h"
#include "common/asr_service.h"
#include "common/gpu_turn_gate.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/memory.h"
#include "qwen3_tts/qwen3_tts_stream.h"

namespace {

int HandleCapabilities(mg_connection *connection, void *data) {
  const std::string &body = *static_cast<const std::string *>(data);
  mg_printf(connection,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\n\r\n%s",
            body.size(), body.c_str());
  return 200;
}

bool ParseBoolFlag(const char *flag, const std::string &v) {
  if (v == "1" || v == "true") {
    return true;
  }
  if (v == "0" || v == "false") {
    return false;
  }
  throw std::invalid_argument(std::string(flag) +
                              " must be 0, 1, true or false");
}

class AmphionLiveServedModel : public asr_service::ServedModel {
public:
  // Without a talker config the server only writes its replies.
  AmphionLiveServedModel(
      const amphionlive::AmphionLiveConfig &config,
      const amphionlive::RuntimeOptions &options,
      const std::optional<qwen3_tts::StreamingTtsConfig> &talker_config)
      : engine_(config, options) {
    if (talker_config.has_value()) {
      talker_ = std::make_unique<qwen3_tts::StreamingTtsEngine>(*talker_config);
    } else {
    }
    capabilities_ = amphionlive::Capabilities(talker_.get()).dump();
    mlx::core::set_cache_limit(asr_service::kDecodeBufferCacheLimitBytes);
    if (mlx::core::metal::is_available()) {
      mlx::core::set_wired_limit(static_cast<size_t>(
          static_cast<double>(mlx::core::get_memory_limit()) * 0.55));
    } else {
    }
    engine_.Warmup();
    if (talker_ != nullptr) {
      talker_->Warmup();
    } else {
    }
    mlx::core::clear_cache();
  }

  void ReleaseIdleMemory() override {
    // The talker's thread uses the GPU outside the worker's requests.
    if (!session_active_.load()) {
      asr_service::ServedModel::ReleaseIdleMemory();
    } else {
    }
  }

  asr_service::Transcription
  Prepare(std::vector<float>, const asr_service::FormFields &) const override {
    throw std::logic_error("amphionlive serves /v1/realtime only");
  }
  bool Transcribes() const override { return false; }

  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &worker) override {
    realtime_ = [this,
                 &worker](omni_server::RealtimeConnection::Sender sender) {
      return std::make_shared<amphionlive::AmphionLiveRealtimeSession>(
          engine_, talker_.get(), worker, gpu_gate_, session_active_,
          std::move(sender));
    };
    asr_service::AddRealtimeHandler(context, realtime_);
    mg_set_request_handler(context, "/v1/realtime/capabilities$",
                           HandleCapabilities, &capabilities_);
  }

private:
  amphionlive::AmphionLiveEngine engine_;
  std::unique_ptr<qwen3_tts::StreamingTtsEngine> talker_;
  omni_common::GpuTurnGate gpu_gate_;
  std::atomic<bool> session_active_{false};
  std::string capabilities_;
  asr_service::RealtimeFactory realtime_;
};

} // namespace

int main(int argc, char **argv) {
  std::filesystem::path encoder_path;
  std::filesystem::path vad_path;
  amphionlive::RuntimeOptions opts;
  qwen3_tts::StreamingTtsConfig talker_cfg;

  asr_service::ServedKind kind;
  kind.model_kind = "amphionlive";
  kind.flags = {
      {"--encoder-path", [&](const std::string &v) { encoder_path = v; }},
      {"--vad-path", [&](const std::string &v) { vad_path = v; }},
      {"--max-context-tokens",
       [&](const std::string &v) { opts.max_context_tokens = std::stoi(v); }},
      {"--idle-pause",
       [&](const std::string &v) {
         opts.idle_pause = ParseBoolFlag("--idle-pause", v);
       }},
      {"--mode", [&](const std::string &v) { opts.default_mode = v; }},
      {"--language", [&](const std::string &v) { opts.default_language = v; }},
      {"--talker-model-path",
       [&](const std::string &v) { talker_cfg.model_dir = v; }},
      {"--speaker", [&](const std::string &v) { talker_cfg.speaker = v; }},
      {"--output-sample-rate",
       [&](const std::string &v) {
         talker_cfg.output_sample_rate = std::stoi(v);
       }},
  };

  kind.check_flags = [&]() {
    if (opts.max_context_tokens < 4096) {
      throw std::invalid_argument("--max-context-tokens must be at least 4096");
    }
    if (!vad_path.empty() && !std::filesystem::is_directory(vad_path)) {
      throw std::invalid_argument("--vad-path must be an existing directory");
    }
    if (!talker_cfg.model_dir.empty() &&
        !std::filesystem::is_directory(talker_cfg.model_dir)) {
      throw std::invalid_argument(
          "--talker-model-path must be an existing directory");
    }
    if (talker_cfg.output_sample_rate != 24000 &&
        talker_cfg.output_sample_rate != 48000) {
      throw std::invalid_argument(
          "--output-sample-rate must be 24000 or 48000");
    }
    if (opts.default_mode != "qa" && opts.default_mode != "delegation") {
      throw std::invalid_argument("--mode must be qa or delegation");
    }
    if (opts.default_language != "en" && opts.default_language != "zh") {
      throw std::invalid_argument("--language must be en or zh");
    }
  };

  kind.load = [&](const std::filesystem::path &model_dir) {
    return std::make_unique<AmphionLiveServedModel>(
        amphionlive::AmphionLiveConfig::Load(model_dir, encoder_path, vad_path),
        opts,
        talker_cfg.model_dir.empty() ? std::nullopt
                                     : std::optional(talker_cfg));
  };
  return asr_service::Serve(argc, argv, kind);
}
