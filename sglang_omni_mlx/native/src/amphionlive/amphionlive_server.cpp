// SPDX-License-Identifier: Apache-2.0
// Native MLX server for AmphionLive-1.0: 80 ms full-duplex spoken dialogue on
// /v1/realtime with co-resident Qwen3-TTS or text-only Talker.
// Usage:
//   amphionlive_server --model-path DIR [--encoder-path DIR] [--vad-path DIR]
//       [--talker-backend none|qwen3_tts] [--talker-model-path DIR]
//       [--speaker NAME] [--output-sample-rate 24000|48000]
//       [--mode qa|delegation] [--language en|zh] [--idle-pause 0|1]
//       [--full-precision] [--host H] [--port P]
//   amphionlive_server --supervised --model-kind amphionlive
//       --model-directory DIR [--host H] [--port P]
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "amphionlive/amphionlive_config.h"
#include "amphionlive/amphionlive_realtime.h"
#include "amphionlive/amphionlive_session.h"
#include "civetweb.h"
#include "common/asr_service.h"
#include "common/gpu_turn_gate.h"
#include "common/layers.h"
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
  AmphionLiveServedModel(const amphionlive::AmphionLiveConfig &cfg,
                         const amphionlive::RuntimeOptions &opts,
                         const qwen3_tts::StreamingTtsConfig &talker_cfg,
                         int warmup_frames)
      : engine_(cfg, opts), talker_(talker_cfg),
        capabilities_(amphionlive::Capabilities(talker_.output_sample_rate(),
                                                talker_cfg.backend,
                                                talker_.voices())
                          .dump()) {
    mlx::core::set_cache_limit(asr_service::kDecodeBufferCacheLimitBytes);
    if (mlx::core::metal::is_available()) {
      const size_t limit = static_cast<size_t>(
          static_cast<double>(mlx::core::get_memory_limit()) * 0.55);
      mlx::core::set_wired_limit(limit);
    }
    if (warmup_frames > 0) {
      engine_.WarmupShaders();
      talker_.Warmup();
      amphionlive::AmphionLiveSession s(engine_);
      (void)s.Start(opts.default_mode, opts.default_language, "");
      std::vector<float> zero(amphionlive::kFrameSamples, 0.0f);
      for (int i = 0; i < warmup_frames; ++i) {
        (void)s.StepBlock(zero.data(), amphionlive::kFrameSamples, false);
      }
      mlx::core::clear_cache();
    }
  }

  void ReleaseIdleMemory() override {
    // Do not call mx::synchronize()/mx::clear_cache() while a realtime session
    // (and its background StreamingTtsSession thread) is active on the default
    // stream; release memory only once all sessions are closed and joined.
    if (session_active_.load(std::memory_order_acquire)) {
      return;
    }
    asr_service::ServedModel::ReleaseIdleMemory();
  }

  asr_service::Transcription
  Prepare(std::vector<float>, const asr_service::FormFields &) const override {
    throw std::logic_error("amphionlive serves /v1/realtime only");
  }
  bool Transcribes() const override { return false; }

  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &worker) override {
    omni_common::GpuTurnGate *gate = talker_.enabled() ? &gpu_gate_ : nullptr;
    realtime_ = [this, &worker,
                 gate](omni_server::RealtimeConnection::Sender sender) {
      return std::make_shared<amphionlive::AmphionLiveRealtimeSession>(
          engine_, talker_, worker, gate, &session_active_, std::move(sender));
    };
    asr_service::AddRealtimeHandler(context, realtime_);
    mg_set_request_handler(context, "/v1/realtime/capabilities$",
                           HandleCapabilities, &capabilities_);
  }

private:
  amphionlive::AmphionLiveEngine engine_;
  qwen3_tts::StreamingTtsEngine talker_;
  omni_common::GpuTurnGate gpu_gate_;
  std::atomic<bool> session_active_{false};
  std::string capabilities_;
  asr_service::RealtimeFactory realtime_;
};

} // namespace

int main(int argc, char **argv) {
  std::filesystem::path encoder_path;
  std::filesystem::path vad_path;
  std::filesystem::path contract_path;
  amphionlive::RuntimeOptions opts;
  qwen3_tts::StreamingTtsConfig talker_cfg;
  int warmup_frames = 4;

  asr_service::ServedKind kind;
  kind.model_kind = "amphionlive";
  kind.flags = {
      {"--encoder-path", [&](const std::string &v) { encoder_path = v; }},
      {"--vad-path", [&](const std::string &v) { vad_path = v; }},
      {"--contract-path", [&](const std::string &v) { contract_path = v; }},
      {"--mlp-bits",
       [&](const std::string &v) { opts.mlp_bits = std::stoi(v); }},
      {"--attn-bits",
       [&](const std::string &v) { opts.attn_bits = std::stoi(v); }},
      {"--lm-head-bits",
       [&](const std::string &v) { opts.lm_head_bits = std::stoi(v); }},
      {"--idle-pause",
       [&](const std::string &v) {
         opts.idle_pause = ParseBoolFlag("--idle-pause", v);
       }},
      {"--mode", [&](const std::string &v) { opts.default_mode = v; }},
      {"--language", [&](const std::string &v) { opts.default_language = v; }},
      {"--warmup-frames",
       [&](const std::string &v) { warmup_frames = std::stoi(v); }},
      {"--talker-backend",
       [&](const std::string &v) { talker_cfg.backend = v; }},
      {"--talker-model-path",
       [&](const std::string &v) { talker_cfg.model_dir = v; }},
      {"--speaker", [&](const std::string &v) { talker_cfg.speaker = v; }},
      {"--output-sample-rate",
       [&](const std::string &v) {
         talker_cfg.output_sample_rate = std::stoi(v);
       }},
  };

  kind.check_flags = [&]() {
    if (warmup_frames < 0) {
      throw std::invalid_argument("--warmup-frames must be >= 0");
    }
    if (!vad_path.empty() && !std::filesystem::is_directory(vad_path)) {
      throw std::invalid_argument("--vad-path must be an existing directory");
    }
    auto check_bits = [](const char *flag, int bits) {
      if (bits != 0 && bits != 4 && bits != 6 && bits != 8) {
        throw std::invalid_argument(std::string(flag) +
                                    " must be 0, 4, 6 or 8");
      }
    };
    check_bits("--mlp-bits", opts.mlp_bits);
    check_bits("--attn-bits", opts.attn_bits);
    check_bits("--lm-head-bits", opts.lm_head_bits);
    if (talker_cfg.backend != "none" && talker_cfg.backend != "qwen3_tts") {
      throw std::invalid_argument("--talker-backend must be none or qwen3_tts");
    }
    if (talker_cfg.backend == "qwen3_tts" && talker_cfg.model_dir.empty()) {
      throw std::invalid_argument(
          "--talker-backend qwen3_tts requires --talker-model-path");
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
    // --full-precision is parsed by asr_service::Serve after model flags.
    if (!omni_common::LoadTimeQuantization()) {
      opts.encoder_dtype = "fp32";
      opts.encoder_bits = 0;
      opts.heads_bits = 0;
    }
    const auto cfg = amphionlive::AmphionLiveConfig::Load(
        model_dir, encoder_path, vad_path, contract_path);
    return std::make_unique<AmphionLiveServedModel>(cfg, opts, talker_cfg,
                                                    warmup_frames);
  };
  return asr_service::Serve(argc, argv, kind);
}
