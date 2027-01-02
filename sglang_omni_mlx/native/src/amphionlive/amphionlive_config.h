// SPDX-License-Identifier: Apache-2.0
// An AmphionLive bundle's configuration, and the server's options.
#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

namespace amphionlive {

inline constexpr int kInputSampleRate = 16000;
inline constexpr int kFrameDurationMs = 80;
inline constexpr int kFrameSamples = 1280; // 80 ms @ 16 kHz
inline constexpr int kControlSlots = 5;
inline constexpr int kYieldControlSlot = 0;

struct YieldAudioConfig {
  int audio_dim = 1024;
  int dim = 256;
  int window_frames = 37;
  int num_layers = 2;
  int num_heads = 4;
  int ffn_mult = 4;
  bool banded = true;
  bool null_hidden = true;
};

struct DecodePreset {
  // "real", "null", or "either"
  std::string yield_readout = "either";
  float yield_threshold = 0.5f;
  int yield_window = 1;
  int min_user_speech_frames = 2;
  int yield_speech_grace_frames = 10;
  float start_pad_bias = -1.5f;
  int bias_window_start_frames = 10;
  int bias_window_end_frames = 38;
  bool replay_barge_in = true;
};

struct BackboneConfig {
  // "qwen3_5_text" (Gated DeltaNet and full attention) or "qwen3" (dense).
  std::string model_type;
  int hidden_size = 0;
  int intermediate_size = 0;
  int vocab_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  float partial_rotary_factor = 1.0f;
  bool attn_output_gate = false;

  // The Gated DeltaNet layers; every other layer attends in full.
  std::vector<bool> linear_layers;
  int linear_conv_kernel_dim = 4;
  int linear_key_head_dim = 128;
  int linear_num_key_heads = 16;
  int linear_value_head_dim = 128;
  int linear_num_value_heads = 32;

  bool is_hybrid() const {
    return model_type == "qwen3_5_text" || model_type == "qwen3_5";
  }
  bool is_linear_layer(int layer) const { return linear_layers.at(layer); }
};

struct RuntimeOptions {
  // Stops running the Thinker after a few seconds of silence.
  bool idle_pause = false;
  // A session ends once its context holds this many tokens; nothing is
  // dropped from the context before that.
  int max_context_tokens = 16384;
  std::string default_mode = "qa";     // "qa" or "delegation"
  std::string default_language = "en"; // "en" or "zh"
};

struct AmphionLiveConfig {
  std::filesystem::path model_dir;
  // Directory holding backbone config.json, tokenizer.json, and
  // model*.safetensors (equals model_dir for standard HF/export bundles, or
  // model_dir/thinker_mlx for official AmphionLive-1.0-*-MLX-4bit bundles).
  std::filesystem::path thinker_dir;
  std::filesystem::path encoder_dir;
  std::filesystem::path vad_dir; // optional Silero VAD v6 directory

  BackboneConfig backbone;
  int pad_token_id = 0;
  int im_start_token_id = 0;
  int im_end_token_id = 0;
  int tool_open_token_id = 0;
  int tool_close_token_id = 0;

  int speech_delay_frames = 1;
  int user_frame_lag = 1;
  int encoder_prime_frames = 76;
  int att_left_context = 56;
  int att_right_context = 1;
  int encoder_dim = 1024;
  int fusion_dim = 1024;
  int fusion_window_frames = 37;
  bool open_user_norm = false;
  std::optional<YieldAudioConfig> yield_audio;
  bool fused_call_after_reply = true;
  DecodePreset decode_preset;

  // "training" or "9b_reproduction"; see prompt_profiles.py.
  std::string prompt_profile = "9b_reproduction";
  // Ordered, so tool schemas render with their keys as the model was trained.
  nlohmann::ordered_json frontend_contract;
  // serving_delegation_prompts_v5_1.json: a delegation prompt per language.
  std::map<std::string, std::string> delegation_prompts_v5_1;
  // system_prompts_zh.json: the contract's English prompts to Chinese ones.
  std::map<std::string, std::string> chinese_system_prompts;

  // Reads a published MLX bundle or one scripts/export_amphionlive.py wrote.
  // An empty encoder_dir means the bundle's own.
  static AmphionLiveConfig Load(const std::filesystem::path &model_dir,
                                const std::filesystem::path &encoder_dir = {},
                                const std::filesystem::path &vad_dir = {});
};

} // namespace amphionlive
