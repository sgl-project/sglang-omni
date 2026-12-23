// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_config.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "common/layers.h"
#include "common/tokenizer.h"

namespace amphionlive {

namespace {

const char *kDefaultFrontendContractV5_1 = R"json({
  "protocol": "duplex_v5_1",
  "delegate_tool_override": {
    "description": "Hand the user's request to the background coding agent, which works in the user's workspace and can search the web.",
    "required": ["text"]
  },
  "system_prompt": "You are the voice of a coding assistant. You talk with the user; a background coding agent does the work in their workspace.\nInputs: the user's voice; [USER TEXT #n] for typed or pasted text and [USER TEXT #n SUMMARY] for a long paste; [USER IMAGE #n] for images; [USER TYPING]; and <tool_response> events from the agent: progress, or result with done, failed or stopped.\nUse an available frontend tool when it directly and fully satisfies the user's request. Use delegate for workspace tasks, and for looking things up (the web, live or recent information, specific facts, or anything the user asks to search), when the available frontend tools cannot fully handle them. Follow each tool's description and input schema.",
  "tool_schemas": [
    {
      "name": "delegate",
      "description": "Hand the user's request to the background coding agent, which works in the user's workspace and can search the web. kind is task for a request or a follow-up, interrupt to correct or replace the goal, cancel to stop the running task. text is the user's own words; typed, pasted and image input appear as [paste #n] and [image #n]. A tool call does not require a spoken acknowledgement; stay silent unless a reply is useful.",
      "parameters": {
        "type": "object",
        "additionalProperties": false,
        "required": ["text", "kind"],
        "properties": {
          "text": {"type": "string", "minLength": 1},
          "kind": {"type": "string", "enum": ["task", "interrupt", "cancel"]}
        }
      }
    },
    {
      "name": "memory",
      "description": "Save a note to the user's saved memories (op add) or remove one (op remove). Save when the user asks you to remember something, or when the user settles something they will need later, after this session (where they parked, an appointment, a promise, a deadline); do not save what is only needed right now. Wait for corrections to settle and preserve the user's meaning. Remove when the user asks you to forget something. For remove, text is the saved note exactly as listed. A tool call does not require a spoken acknowledgement; stay silent unless a reply is useful.",
      "parameters": {
        "type": "object",
        "additionalProperties": false,
        "required": ["op", "text"],
        "properties": {
          "op": {"type": "string", "enum": ["add", "remove"]},
          "text": {"type": "string", "minLength": 1}
        }
      }
    }
  ],
  "qa_system_prompt": "You are a helpful voice assistant. You talk with the user by voice and answer their questions directly."
})json";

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
  b.tie_word_embeddings = cfg.value("tie_word_embeddings", false);
  b.attn_output_gate = cfg.value("attn_output_gate", b.is_hybrid());
  b.has_qk_norm = true;

  if (b.is_hybrid()) {
    b.linear_conv_kernel_dim = cfg.value("linear_conv_kernel_dim", 4);
    b.linear_key_head_dim = cfg.value("linear_key_head_dim", 128);
    b.linear_num_key_heads = cfg.value("linear_num_key_heads", 16);
    b.linear_value_head_dim = cfg.value("linear_value_head_dim", 128);
    b.linear_num_value_heads = cfg.value("linear_num_value_heads", 32);
    if (cfg.contains("layer_types") && cfg.at("layer_types").is_array()) {
      b.layer_types = cfg.at("layer_types").get<std::vector<std::string>>();
    } else {
      const int interval = cfg.value("full_attention_interval", 4);
      b.layer_types.reserve(static_cast<size_t>(b.num_hidden_layers));
      for (int i = 0; i < b.num_hidden_layers; ++i) {
        b.layer_types.push_back((i + 1) % interval == 0 ? "full_attention"
                                                        : "linear_attention");
      }
    }
  } else {
    b.layer_types.assign(static_cast<size_t>(b.num_hidden_layers),
                         "full_attention");
  }
  return b;
}

void ApplyDecodePresetOverrides(DecodePreset &preset,
                                const nlohmann::json &obj) {
  if (!obj.is_object()) {
    return;
  }
  if (obj.contains("yield_readout") && !obj.at("yield_readout").is_null()) {
    preset.yield_readout = obj.at("yield_readout").get<std::string>();
  }
  if (obj.contains("yield_threshold") && !obj.at("yield_threshold").is_null()) {
    preset.yield_threshold = obj.at("yield_threshold").get<float>();
  }
  if (obj.contains("yield_window") && !obj.at("yield_window").is_null()) {
    preset.yield_window = obj.at("yield_window").get<int>();
  }
  if (obj.contains("min_user_speech_frames") &&
      !obj.at("min_user_speech_frames").is_null()) {
    preset.min_user_speech_frames = obj.at("min_user_speech_frames").get<int>();
  }
  if (obj.contains("yield_speech_grace_frames") &&
      !obj.at("yield_speech_grace_frames").is_null()) {
    preset.yield_speech_grace_frames =
        obj.at("yield_speech_grace_frames").get<int>();
  }
  if (obj.contains("start_pad_bias") && !obj.at("start_pad_bias").is_null()) {
    preset.start_pad_bias = obj.at("start_pad_bias").get<float>();
  }
  if (obj.contains("bias_window") && obj.at("bias_window").is_array() &&
      obj.at("bias_window").size() == 2) {
    preset.bias_window_start_frames = obj.at("bias_window")[0].get<int>();
    preset.bias_window_end_frames = obj.at("bias_window")[1].get<int>();
  }
  if (obj.contains("eos_threshold") && !obj.at("eos_threshold").is_null()) {
    preset.eos_threshold = obj.at("eos_threshold").get<float>();
  }
  if (obj.contains("replay_barge_in") && !obj.at("replay_barge_in").is_null()) {
    preset.replay_barge_in = obj.at("replay_barge_in").get<bool>();
  }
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
                        const std::filesystem::path &encoder_dir_override,
                        const std::filesystem::path &vad_dir,
                        const std::filesystem::path &contract_override) {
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

  if (!encoder_dir_override.empty()) {
    out.encoder_dir = std::filesystem::weakly_canonical(encoder_dir_override);
  } else if (std::filesystem::is_directory(out.model_dir / "encoder")) {
    out.encoder_dir = out.model_dir / "encoder";
  } else {
    throw std::runtime_error(
        "No encoder directory found under model_dir/encoder; pass "
        "--encoder-path");
  }

  // Load frontend contract if present, else use embedded v5.1 default.
  // Use ordered_json so tool parameter property order matches Jinja tojson
  // byte-for-byte.
  if (!contract_override.empty()) {
    out.frontend_contract =
        nlohmann::ordered_json::parse(omni_common::ReadFile(contract_override));
  } else if (std::filesystem::is_regular_file(out.model_dir /
                                              "frontend_contract.json")) {
    out.frontend_contract = nlohmann::ordered_json::parse(
        omni_common::ReadFile(out.model_dir / "frontend_contract.json"));
  } else {
    out.frontend_contract =
        nlohmann::ordered_json::parse(kDefaultFrontendContractV5_1);
  }

  // Prefer amphionlive.json (exported bundle), else read duplex_config.json +
  // infer head shapes from heads.safetensors / audio_proj.safetensors.
  const auto manifest_path = out.model_dir / "amphionlive.json";
  if (std::filesystem::is_regular_file(manifest_path)) {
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
    out.header_frames = m.value("header_frames", 0);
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

  // Raw HF checkpoint directory path: read duplex_config.json + tokenizer +
  // inspect safetensors shapes for heads & audio_proj.
  const auto duplex_cfg_path = out.model_dir / "duplex_config.json";
  if (std::filesystem::is_regular_file(duplex_cfg_path)) {
    const nlohmann::json dc = omni_common::ReadJson(duplex_cfg_path);
    out.speech_delay_frames = dc.value("speech_delay_frames", 1);
    out.header_frames = dc.value("header_frames", 0);
    out.fused_call_after_reply = dc.value("fused_call_after_reply", true);
    if (dc.contains("decode_preset") && dc.at("decode_preset").is_object()) {
      ApplyDecodePresetOverrides(out.decode_preset, dc.at("decode_preset"));
    }
  }

  // Resolve special token IDs from tokenizer.json / tokenizer_config.json
  omni_common::Tokenizer tok(out.thinker_dir);
  auto require_token = [&](const char *token_str) -> int {
    int id = tok.AddedTokenId(token_str);
    if (id < 0) {
      auto enc = tok.Encode(token_str);
      if (enc.size() == 1) {
        id = enc[0];
      }
    }
    if (id < 0) {
      throw std::runtime_error(
          std::string("AmphionLive tokenizer missing required token: ") +
          token_str);
    }
    return id;
  };
  out.im_start_token_id = require_token("<|im_start|>");
  out.im_end_token_id = require_token("<|im_end|>");
  out.tool_open_token_id = require_token("<tool_call>");
  out.tool_close_token_id = require_token("</tool_call>");

  // pad_token_id: check tokenizer_config.json pad_token -> eos_token -> config
  int pad_id = -1;
  const auto tok_cfg_path = out.thinker_dir / "tokenizer_config.json";
  if (std::filesystem::is_regular_file(tok_cfg_path)) {
    const auto tc = omni_common::ReadJson(tok_cfg_path);
    auto resolve_tok_field = [&](const char *key) -> int {
      if (!tc.contains(key) || tc.at(key).is_null()) {
        return -1;
      }
      if (tc.at(key).is_string()) {
        return tok.AddedTokenId(tc.at(key).get<std::string>());
      }
      if (tc.at(key).is_object() && tc.at(key).contains("content")) {
        return tok.AddedTokenId(tc.at(key).at("content").get<std::string>());
      }
      return -1;
    };
    pad_id = resolve_tok_field("pad_token");
    if (pad_id < 0) {
      pad_id = resolve_tok_field("eos_token");
    }
  }
  if (pad_id < 0 && backbone_json.contains("eos_token_id") &&
      backbone_json.at("eos_token_id").is_number_integer()) {
    pad_id = backbone_json.at("eos_token_id").get<int>();
  }
  if (pad_id < 0) {
    throw std::runtime_error("Could not resolve pad_token_id from "
                             "tokenizer_config.json/config.json");
  }
  out.pad_token_id = pad_id;

  // Infer DuplexHeads geometry by reading safetensors metadata headers.
  auto inspect_heads = [&](const std::filesystem::path &heads_file,
                           const std::filesystem::path &proj_file) {
    auto [h_map, h_meta] = mlx::core::load_safetensors(heads_file.string());
    if (!proj_file.empty() && std::filesystem::is_regular_file(proj_file)) {
      auto [p_map, p_meta] = mlx::core::load_safetensors(proj_file.string());
      for (const auto &[k, v] : p_map) {
        const std::string key =
            k.starts_with("audio_proj.") ? k : "audio_proj." + k;
        h_map.insert_or_assign(key, v);
      }
    }
    if (h_map.count("audio_proj.norm.weight")) {
      out.encoder_dim = h_map.at("audio_proj.norm.weight").shape(0);
    }
    if (h_map.count("fusion.norm.weight")) {
      out.fusion_dim = h_map.at("fusion.norm.weight").shape(0);
    }
    out.open_user_norm = h_map.count("fusion.text_rms") > 0;
    int fusion_lookback_sum = 0;
    int fusion_bias_count = 0;
    for (const auto &[k, v] : h_map) {
      if (k.starts_with("fusion.window_transformer.") &&
          k.ends_with(".relative_bias")) {
        fusion_lookback_sum += v.shape(1) - 1;
        ++fusion_bias_count;
      }
    }
    if (fusion_bias_count > 0) {
      out.fusion_window_frames = 1 + fusion_lookback_sum;
    }

    int max_yield_layer = -1;
    int yield_bias_sum = 0;
    int yield_bias_count = 0;
    int yield_heads = 4;
    for (const auto &[k, v] : h_map) {
      if (k.starts_with("audio_yield_head.layers.")) {
        const size_t start = std::string("audio_yield_head.layers.").size();
        const size_t dot = k.find('.', start);
        if (dot != std::string::npos) {
          const int idx = std::stoi(k.substr(start, dot - start));
          max_yield_layer = std::max(max_yield_layer, idx);
        }
        if (k.ends_with(".relative_bias")) {
          yield_heads = v.shape(0);
          yield_bias_sum += v.shape(1) - 1;
          ++yield_bias_count;
        }
      }
    }
    if (max_yield_layer >= 0) {
      YieldAudioConfig yc;
      yc.audio_dim = h_map.at("audio_yield_head.audio_proj.0.weight").shape(0);
      yc.dim = h_map.at("audio_yield_head.audio_proj.1.weight").shape(0);
      const int ffn_w =
          h_map.at("audio_yield_head.layers.0.linear1.weight").shape(0);
      yc.ffn_mult = std::max(1, ffn_w / yc.dim);
      yc.num_layers = max_yield_layer + 1;
      yc.banded = yield_bias_count > 0;
      yc.num_heads = yield_heads;
      yc.window_frames =
          yc.banded ? (1 + yield_bias_sum) : out.fusion_window_frames;
      yc.null_hidden = h_map.count("audio_yield_head.null_hidden") > 0;
      out.yield_audio = yc;
    }
  };

  if (std::filesystem::is_regular_file(out.model_dir /
                                       "duplex_heads.safetensors")) {
    inspect_heads(out.model_dir / "duplex_heads.safetensors", {});
  } else if (std::filesystem::is_regular_file(out.model_dir /
                                              "heads.safetensors")) {
    inspect_heads(out.model_dir / "heads.safetensors",
                  out.model_dir / "audio_proj.safetensors");
  } else {
    throw std::runtime_error(
        "Missing duplex_heads.safetensors or heads.safetensors in " +
        out.model_dir.string());
  }

  if (out.yield_audio && !out.yield_audio->null_hidden) {
    out.decode_preset.yield_threshold = 0.25f;
    out.decode_preset.min_user_speech_frames = 0;
    out.decode_preset.yield_speech_grace_frames = 0;
    out.decode_preset.bias_window_start_frames = 6;
  }
  if (std::filesystem::is_regular_file(duplex_cfg_path)) {
    const nlohmann::json dc = omni_common::ReadJson(duplex_cfg_path);
    if (dc.contains("decode_preset") && dc.at("decode_preset").is_object()) {
      ApplyDecodePresetOverrides(out.decode_preset, dc.at("decode_preset"));
    }
  }
  return out;
}

} // namespace amphionlive
