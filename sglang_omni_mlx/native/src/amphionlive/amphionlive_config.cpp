// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_config.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "common/layers.h"

namespace amphionlive {

namespace {

BackboneConfig ParseBackboneConfig(const nlohmann::json &cfg) {
  BackboneConfig b;
  b.model_type = cfg.at("model_type").get<std::string>();
  if (b.model_type != "qwen3_5_text" && b.model_type != "qwen3_5" &&
      b.model_type != "qwen3") {
    throw std::runtime_error("Unsupported AmphionLive model_type: " +
                             b.model_type);
  }
  b.hidden_size = cfg.at("hidden_size").get<int>();
  b.intermediate_size = cfg.at("intermediate_size").get<int>();
  b.vocab_size = cfg.at("vocab_size").get<int>();
  b.num_hidden_layers = cfg.at("num_hidden_layers").get<int>();
  b.num_attention_heads = cfg.at("num_attention_heads").get<int>();
  b.num_key_value_heads = cfg.at("num_key_value_heads").get<int>();
  b.head_dim = cfg.contains("head_dim") && !cfg.at("head_dim").is_null()
                   ? cfg.at("head_dim").get<int>()
                   : b.hidden_size / b.num_attention_heads;
  b.rms_norm_eps = cfg.value("rms_norm_eps", 1e-6f);
  if (cfg.contains("rope_parameters") &&
      cfg.at("rope_parameters").is_object()) {
    const auto &rp = cfg.at("rope_parameters");
    b.rope_theta = rp.value("rope_theta", 1000000.0f);
    b.partial_rotary_factor = rp.value("partial_rotary_factor", 1.0f);
  } else {
    b.rope_theta = cfg.value("rope_theta", 1000000.0f);
    b.partial_rotary_factor = cfg.value("partial_rotary_factor", 1.0f);
  }
  b.attn_output_gate = cfg.value("attn_output_gate", b.is_hybrid());
  b.linear_layers.assign(b.num_hidden_layers, false);
  if (b.is_hybrid()) {
    b.linear_conv_kernel_dim = cfg.value("linear_conv_kernel_dim", 4);
    b.linear_key_head_dim = cfg.value("linear_key_head_dim", 128);
    b.linear_num_key_heads = cfg.value("linear_num_key_heads", 16);
    b.linear_value_head_dim = cfg.value("linear_value_head_dim", 128);
    b.linear_num_value_heads = cfg.value("linear_num_value_heads", 32);
    const int interval = cfg.value("full_attention_interval", 4);
    const nlohmann::json types = cfg.value("layer_types", nlohmann::json());
    for (int layer = 0; layer < b.num_hidden_layers; ++layer) {
      b.linear_layers[layer] = types.is_array()
                                   ? types.at(layer) == "linear_attention"
                                   : (layer + 1) % interval != 0;
    }
  } else {
  }
  return b;
}

template <typename T>
void ReadIfSet(const nlohmann::json &object, const char *key, T &value) {
  if (object.contains(key) && !object.at(key).is_null()) {
    value = object.at(key).get<T>();
  } else {
  }
}

void ApplyDecodePresetOverrides(DecodePreset &preset,
                                const nlohmann::json &overrides) {
  ReadIfSet(overrides, "yield_readout", preset.yield_readout);
  ReadIfSet(overrides, "yield_threshold", preset.yield_threshold);
  ReadIfSet(overrides, "yield_window", preset.yield_window);
  ReadIfSet(overrides, "min_user_speech_frames", preset.min_user_speech_frames);
  ReadIfSet(overrides, "yield_speech_grace_frames",
            preset.yield_speech_grace_frames);
  ReadIfSet(overrides, "start_pad_bias", preset.start_pad_bias);
  ReadIfSet(overrides, "replay_barge_in", preset.replay_barge_in);
  std::vector<int> bias_window = {preset.bias_window_start_frames,
                                  preset.bias_window_end_frames};
  ReadIfSet(overrides, "bias_window", bias_window);
  preset.bias_window_start_frames = bias_window.at(0);
  preset.bias_window_end_frames = bias_window.at(1);
}

std::string InferPromptProfile(const BackboneConfig &b) {
  if (b.model_type == "qwen3" && b.vocab_size == 151936 &&
      ((b.hidden_size == 1024 && b.num_hidden_layers == 28 &&
        b.intermediate_size == 3072) ||
       (b.hidden_size == 2048 && b.num_hidden_layers == 28 &&
        b.intermediate_size == 6144) ||
       (b.hidden_size == 2560 && b.num_hidden_layers == 36 &&
        b.intermediate_size == 9728))) {
    return "training";
  }
  return "9b_reproduction";
}

} // namespace

AmphionLiveConfig
AmphionLiveConfig::Load(const std::filesystem::path &model_dir,
                        const std::filesystem::path &encoder_dir,
                        const std::filesystem::path &vad_dir) {
  AmphionLiveConfig out;
  out.model_dir = std::filesystem::weakly_canonical(model_dir);
  out.thinker_dir = std::filesystem::is_regular_file(
                        out.model_dir / "thinker_mlx" / "config.json")
                        ? (out.model_dir / "thinker_mlx")
                        : out.model_dir;
  out.vad_dir = vad_dir;

  const nlohmann::json backbone_json =
      omni_common::ReadJson(out.thinker_dir / "config.json");
  out.backbone = ParseBackboneConfig(backbone_json);
  out.prompt_profile = InferPromptProfile(out.backbone);

  if (!encoder_dir.empty()) {
    out.encoder_dir = std::filesystem::weakly_canonical(encoder_dir);
  } else if (std::filesystem::is_directory(out.model_dir / "encoder")) {
    out.encoder_dir = out.model_dir / "encoder";
  } else {
    throw std::runtime_error(
        "No encoder directory found under model_dir/encoder; pass "
        "--encoder-path");
  }

  out.frontend_contract = nlohmann::ordered_json::parse(
      omni_common::ReadFile(out.model_dir / "frontend_contract.json"));

  auto load_string_map = [](const std::filesystem::path &path) {
    std::map<std::string, std::string> mapping;
    if (!std::filesystem::is_regular_file(path)) {
      return mapping;
    }
    const nlohmann::json raw = omni_common::ReadJson(path);
    if (!raw.is_object()) {
      return mapping;
    }
    for (auto it = raw.begin(); it != raw.end(); ++it) {
      if (it.value().is_string()) {
        mapping[it.key()] = it.value().get<std::string>();
      }
    }
    return mapping;
  };
  out.delegation_prompts_v5_1 =
      load_string_map(out.model_dir / "serving_delegation_prompts_v5_1.json");
  out.chinese_system_prompts =
      load_string_map(out.model_dir / "system_prompts_zh.json");

  // Require exported or published MLX bundle manifest (amphionlive.json).
  const auto manifest_path = out.model_dir / "amphionlive.json";
  if (!std::filesystem::is_regular_file(manifest_path)) {
    throw std::runtime_error(
        "Missing amphionlive.json in " + out.model_dir.string() +
        "; use an AmphionLive-1.0-*-MLX-4bit bundle or run "
        "scripts/export_amphionlive.py");
  }
  const nlohmann::json m = omni_common::ReadJson(manifest_path);
  out.pad_token_id = m.at("pad_id").get<int>();
  out.im_start_token_id = m.at("im_start_id").get<int>();
  out.im_end_token_id = m.at("im_end_id").get<int>();
  out.tool_open_token_id = m.at("tool_open_id").get<int>();
  out.tool_close_token_id = m.at("tool_close_id").get<int>();
  out.speech_delay_frames = m.value("speech_delay_frames", 1);
  out.user_frame_lag = m.value("user_frame_lag", 1);
  out.encoder_prime_frames = m.value("encoder_prime_frames", 76);
  if (m.contains("att_context_size") && m.at("att_context_size").is_array() &&
      m.at("att_context_size").size() == 2) {
    out.att_left_context = m.at("att_context_size")[0].get<int>();
    out.att_right_context = m.at("att_context_size")[1].get<int>();
  }
  out.encoder_dim = m.value("encoder_dim", 1024);
  out.fusion_dim = m.value("fusion_dim", 1024);
  out.fusion_window_frames = m.value("fusion_window_frames", 37);
  out.open_user_norm = m.value("open_user_norm", false);
  out.fused_call_after_reply = m.value("fused_call_after_reply", true);
  if (m.value("header_frames", 0) != 0) {
    throw std::invalid_argument(
        "header_frames other than 0 is not supported by the MLX runtime");
  } else {
  }
  if (m.contains("yield_audio_config") &&
      m.at("yield_audio_config").is_object()) {
    const auto &ya = m.at("yield_audio_config");
    YieldAudioConfig yc;
    yc.audio_dim = ya.value("audio_dim", out.encoder_dim);
    yc.dim = ya.value("dim", 256);
    yc.window_frames = ya.value("window_frames", 37);
    yc.num_layers = ya.value("num_layers", 2);
    yc.num_heads = ya.value("num_heads", 4);
    yc.ffn_mult = ya.value("ffn_mult", 4);
    yc.banded = m.value("yield_audio_banded", true);
    yc.null_hidden = ya.value("null_hidden", true);
    out.yield_audio = yc;
  }
  if (out.yield_audio && !out.yield_audio->null_hidden) {
    out.decode_preset.yield_threshold = 0.25f;
    out.decode_preset.min_user_speech_frames = 0;
    out.decode_preset.yield_speech_grace_frames = 0;
    out.decode_preset.bias_window_start_frames = 6;
  }
  if (m.contains("decode_preset") && m.at("decode_preset").is_object()) {
    ApplyDecodePresetOverrides(out.decode_preset, m.at("decode_preset"));
  }
  return out;
}

} // namespace amphionlive
