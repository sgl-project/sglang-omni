// SPDX-License-Identifier: Apache-2.0
// Configuration, manifest loading, and runtime optimization options for
// AmphionLive-1.0 native MLX serving (supports Qwen3.5 9B hybrid and Qwen3
// 1.7B/4B dense backbones).
#pragma once

#include <filesystem>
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
  float eos_threshold = 0.8f;
  bool replay_barge_in = true;
};

struct BackboneConfig {
  // "qwen3_5_text" (hybrid 24 GDN + 8 full-attn) or "qwen3" (dense)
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
  bool tie_word_embeddings = false;
  bool attn_output_gate = false;
  bool has_qk_norm = true;

  // Hybrid Qwen3.5 linear attention (Gated DeltaNet) fields:
  std::vector<std::string> layer_types;
  int linear_conv_kernel_dim = 4;
  int linear_key_head_dim = 128;
  int linear_num_key_heads = 16;
  int linear_value_head_dim = 128;
  int linear_num_value_heads = 32;

  bool is_hybrid() const {
    return model_type == "qwen3_5_text" || model_type == "qwen3_5";
  }
  int key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
  int value_dim() const {
    return linear_num_value_heads * linear_value_head_dim;
  }
  int conv_dim() const { return 2 * key_dim() + value_dim(); }
};

struct RuntimeOptions {
  // Load-time affine quantization bit widths (0 = keep checkpoint dtype,
  // typically 4/6/8). Ignored if checkpoint is already pre-quantized.
  int mlp_bits = 0;
  int attn_bits = 0;
  int lm_head_bits = 0;
  int group_size = 64;

  // Perception encoder precision: "fp32", "fp16", or "bf16", plus optional
  // 8-bit quantization on encoder FFN/attention linears and DuplexHeads.
  std::string encoder_dtype = "fp16";
  int encoder_bits = 8;
  int heads_bits = 8;

  // Verified default optimizations (each overrideable for ablation/debugging):
  bool fuse_projections = true;
  bool compile_ops = true;
  bool gpu_clock_hold = false;
  bool async_eval_pipeline = true;
  bool pre_add_norm_gain = true;
  bool fast_fusion_cache = true;
  bool fused_metal_kernels = true;
  bool custom_qmv_q4 = true;
  bool closed_slot_fast_lm_head = true;
  bool spec_header_coprefill = true;
  bool spec_dual_frame = true;
  bool spec_tool_xml = true;
  bool talker_gpu_gate = true;

  // Runtime behavior:
  bool idle_pause = false;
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
  int header_frames = 0;
  DecodePreset decode_preset;

  // Prompt profile ("training" vs "9b_reproduction") and contract JSON
  // (ordered_json preserves exact tool property key order for chat_template
  // parity).
  std::string prompt_profile = "9b_reproduction";
  nlohmann::ordered_json frontend_contract;

  // Loads from either an exported bundle (amphionlive.json) or a raw HF
  // AmphionLive Thinker directory (+ separate encoder_dir).
  static AmphionLiveConfig
  Load(const std::filesystem::path &model_dir,
       const std::filesystem::path &encoder_dir_override = {},
       const std::filesystem::path &vad_dir = {},
       const std::filesystem::path &contract_override = {});
};

} // namespace amphionlive
