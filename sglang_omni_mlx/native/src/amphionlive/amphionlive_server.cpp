// SPDX-License-Identifier: Apache-2.0
// Native MLX server for AmphionLive-1.0: 80 ms full-duplex spoken dialogue on
// /v1/realtime with pluggable Talker backends (qwen3_tts, http, or none).
// Usage:
//   amphionlive_server --model-path DIR [--encoder-path DIR] [--vad-path DIR]
//       [--talker-backend none|qwen3_tts|http] [--talker-model-path DIR]
//       [--speaker NAME] [--output-sample-rate 24000|48000] [--mode
//       qa|delegation]
//       [--language en|zh] [--idle-pause 0|1] [--full-precision] [--host H]
//       [--port P]
//   amphionlive_server --supervised --model-kind amphionlive
//       --model-directory DIR [--host H] [--port P]
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "amphionlive/amphionlive_config.h"
#include "amphionlive/amphionlive_realtime.h"
#include "amphionlive/amphionlive_session.h"
#include "amphionlive/amphionlive_talker.h"
#include "civetweb.h"
#include "common/asr_service.h"
#include "common/layers.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/memory.h"

namespace {

int HandleCapabilities(mg_connection *connection, void *data) {
  const std::string &body = *static_cast<const std::string *>(data);
  mg_printf(connection,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\n\r\n%s",
            body.size(), body.c_str());
  return 200;
}

std::string ReadTrimmedFile(const std::filesystem::path &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Cannot open file: " + path.string());
  }
  std::string s((std::istreambuf_iterator<char>(in)),
                std::istreambuf_iterator<char>());
  while (!s.empty() &&
         (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
    s.pop_back();
  }
  return s;
}

class AmphionLiveServedModel : public asr_service::ServedModel {
public:
  AmphionLiveServedModel(const amphionlive::AmphionLiveConfig &cfg,
                         const amphionlive::RuntimeOptions &opts,
                         const amphionlive::TalkerConfig &talker_cfg,
                         int warmup_frames)
      : engine_(cfg, opts), talker_(talker_cfg),
        capabilities_(amphionlive::Capabilities(talker_.output_sample_rate(),
                                                talker_cfg.backend)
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
          engine_, talker_, worker, std::move(sender));
    };
    asr_service::AddRealtimeHandler(context, realtime_);
    mg_set_request_handler(context, "/v1/realtime/capabilities$",
                           HandleCapabilities, &capabilities_);
  }

private:
  amphionlive::AmphionLiveEngine engine_;
  amphionlive::TalkerEngine talker_;
  std::string capabilities_;
  asr_service::RealtimeFactory realtime_;
};

} // namespace

int main(int argc, char **argv) {
  std::filesystem::path encoder_path;
  std::filesystem::path vad_path;
  std::filesystem::path contract_path;
  amphionlive::RuntimeOptions opts;
  amphionlive::TalkerConfig talker_cfg;
  std::filesystem::path http_key_file;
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
      {"--encoder-dtype",
       [&](const std::string &v) { opts.encoder_dtype = v; }},
      {"--encoder-bits",
       [&](const std::string &v) { opts.encoder_bits = std::stoi(v); }},
      {"--heads-bits",
       [&](const std::string &v) { opts.heads_bits = std::stoi(v); }},
      {"--fast-fusion-cache",
       [&](const std::string &v) {
         opts.fast_fusion_cache = (v != "0" && v != "false");
       }},
      {"--fused-metal-kernels",
       [&](const std::string &v) {
         opts.fused_metal_kernels = (v != "0" && v != "false");
       }},
      {"--custom-qmv",
       [&](const std::string &v) {
         opts.custom_qmv_q4 = (v != "0" && v != "false");
       }},
      {"--closed-slot-fast-lm-head",
       [&](const std::string &v) {
         opts.closed_slot_fast_lm_head = (v != "0" && v != "false");
       }},
      {"--spec-header",
       [&](const std::string &v) {
         opts.spec_header_coprefill = (v != "0" && v != "false");
       }},
      {"--spec-dual-frame",
       [&](const std::string &v) {
         opts.spec_dual_frame = (v != "0" && v != "false");
       }},
      {"--spec-tool-xml",
       [&](const std::string &v) {
         opts.spec_tool_xml = (v != "0" && v != "false");
       }},
      {"--talker-gpu-gate",
       [&](const std::string &v) {
         opts.talker_gpu_gate = (v != "0" && v != "false");
       }},
      {"--fuse-projections",
       [&](const std::string &v) {
         opts.fuse_projections = (v != "0" && v != "false");
       }},
      {"--pre-add-norm-gain",
       [&](const std::string &v) {
         opts.pre_add_norm_gain = (v != "0" && v != "false");
       }},
      {"--gpu-clock-hold",
       [&](const std::string &v) {
         opts.gpu_clock_hold = (v != "0" && v != "false");
       }},
      {"--idle-pause",
       [&](const std::string &v) {
         opts.idle_pause = (v != "0" && v != "false");
       }},
      {"--mode", [&](const std::string &v) { opts.default_mode = v; }},
      {"--language", [&](const std::string &v) { opts.default_language = v; }},
      {"--warmup-frames",
       [&](const std::string &v) { warmup_frames = std::stoi(v); }},
      {"--talker-backend",
       [&](const std::string &v) { talker_cfg.backend = v; }},
      {"--talker-model-path",
       [&](const std::string &v) { talker_cfg.qwen3_tts_dir = v; }},
      {"--speaker", [&](const std::string &v) { talker_cfg.speaker = v; }},
      {"--output-sample-rate",
       [&](const std::string &v) {
         talker_cfg.output_sample_rate = std::stoi(v);
       }},
      {"--http-tts-url",
       [&](const std::string &v) { talker_cfg.http_url = v; }},
      {"--http-tts-model",
       [&](const std::string &v) { talker_cfg.http_model = v; }},
      {"--http-tts-key-file", [&](const std::string &v) { http_key_file = v; }},
  };

  kind.check_flags = [&]() {
    if (warmup_frames < 0) {
      throw std::invalid_argument("--warmup-frames must be >= 0");
    }
    if (opts.encoder_dtype != "fp32" && opts.encoder_dtype != "fp16" &&
        opts.encoder_dtype != "bf16") {
      throw std::invalid_argument("--encoder-dtype must be fp32, fp16 or bf16");
    }
    if (opts.encoder_bits != 0 && opts.encoder_bits != 8) {
      throw std::invalid_argument("--encoder-bits must be 0 or 8");
    }
    if (opts.heads_bits != 0 && opts.heads_bits != 8) {
      throw std::invalid_argument("--heads-bits must be 0 or 8");
    }
    if (talker_cfg.backend != "none" && talker_cfg.backend != "qwen3_tts" &&
        talker_cfg.backend != "http") {
      throw std::invalid_argument(
          "--talker-backend must be none, qwen3_tts or http");
    }
    if (talker_cfg.backend == "qwen3_tts" && talker_cfg.qwen3_tts_dir.empty()) {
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
    if (!http_key_file.empty()) {
      talker_cfg.http_api_key = ReadTrimmedFile(http_key_file);
    }
    const auto cfg = amphionlive::AmphionLiveConfig::Load(
        model_dir, encoder_path, vad_path, contract_path);
    return std::make_unique<AmphionLiveServedModel>(cfg, opts, talker_cfg,
                                                    warmup_frames);
  };
  return asr_service::Serve(argc, argv, kind);
}
