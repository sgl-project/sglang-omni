// SPDX-License-Identifier: Apache-2.0
// FireRedTTS3 RedAE acoustic encoder and streaming decoder: Qwen3 sliding-
// window backbones, CLS-token downsampler, and fp32 overlap-add iSTFT.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace firered_tts3 {

struct RedAEConfig {
  int audio_patch_size = 480;
  int audio_sample_rate = 24000;
  int bottleneck_dim = 64;

  int enc_hidden_size = 896;
  int enc_intermediate_size = 3584;
  int enc_num_hidden_layers = 18;
  int enc_num_attention_heads = 14;
  int enc_num_key_value_heads = 2;
  // HuggingFace Qwen3Config defaults head_dim to 128 when omitted.
  int enc_head_dim = 128;
  int enc_sliding_window = 64;
  bool enc_use_sliding_window = true;
  int enc_max_window_layers = 0;
  int enc_downsample_num_hidden_layers = 4;
  int enc_extra_downsample_rate = 2;

  int dec_hidden_size = 896;
  int dec_intermediate_size = 3584;
  int dec_num_hidden_layers = 18;
  int dec_num_attention_heads = 14;
  int dec_num_key_value_heads = 2;
  int dec_head_dim = 128;
  int dec_sliding_window = 64;
  bool dec_use_sliding_window = true;
  int dec_max_window_layers = 0;

  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;

  // Parses RedAE fields from a FireRedTTS3 checkpoint config.json and
  // validates all dimensions and invariants.
  static RedAEConfig FromJson(const nlohmann::json &config);

  void Validate() const;
  int DownsampleRate() const {
    return audio_patch_size * enc_extra_downsample_rate;
  }
  int FftSize() const { return audio_patch_size * 4; }
  int HopLength() const { return audio_patch_size; }
};

struct RedAEDecoderState {
  std::vector<omni_common::KVCache> caches;
  std::optional<mlx::core::array> istft_cache;
  int frames_seen = 0;
};

class RedAEAudioEncoder {
public:
  RedAEAudioEncoder(const omni_common::Checkpoint &checkpoint,
                    RedAEConfig config, std::string prefix = "encoder");

  // Encodes 24 kHz waveform [batch, samples] (samples divisible by
  // DownsampleRate) to bottleneck latents [batch, frames, bottleneck_dim].
  mlx::core::array Encode(const mlx::core::array &audio) const;

  const RedAEConfig &config() const { return config_; }
  int DownsampleRate() const { return config_.DownsampleRate(); }
  int SampleRate() const { return config_.audio_sample_rate; }

private:
  std::string Name(const std::string &suffix) const;
  mlx::core::array Downsample(const mlx::core::array &hidden_states) const;

  const omni_common::Checkpoint &checkpoint_;
  RedAEConfig config_;
  std::string prefix_;
  mlx::core::Dtype input_dtype_;
  omni_common::Qwen3Decoder qwen3_;
  std::optional<omni_common::Qwen3Decoder> downsample_;
};

class RedAEAudioDecoder {
public:
  RedAEAudioDecoder(const omni_common::Checkpoint &checkpoint,
                    RedAEConfig config, std::string prefix = "decoder");

  // Decodes full latent sequence [batch, frames, bottleneck_dim] to float32
  // waveform [batch, frames * DownsampleRate].
  mlx::core::array Decode(const mlx::core::array &latents) const;

  // Decodes one latent chunk [batch, frames, bottleneck_dim] incrementally,
  // updating attention and overlap-add caches in state. When last_chunk is
  // false, the first chunk must produce at least n_fft/hop_length - 1 decoder
  // frames.
  mlx::core::array DecodeStream(const mlx::core::array &latents,
                                RedAEDecoderState &state,
                                bool last_chunk = false) const;

  // Emits the terminal overlap tail after the final non-terminal stream chunk.
  mlx::core::array FlushStream(const RedAEDecoderState &state) const;

  RedAEDecoderState NewState() const;
  const RedAEConfig &config() const { return config_; }
  int SampleRate() const { return config_.audio_sample_rate; }

private:
  std::string Name(const std::string &suffix) const;
  mlx::core::array ProjectInput(const mlx::core::array &latents) const;
  mlx::core::array WindowedFrames(const mlx::core::array &hidden_states) const;
  std::pair<mlx::core::array, mlx::core::array>
  OverlapAddWithEnvelope(const mlx::core::array &windowed_frames) const;

  const omni_common::Checkpoint &checkpoint_;
  RedAEConfig config_;
  std::string prefix_;
  mlx::core::Dtype input_dtype_;
  mlx::core::Dtype istft_out_dtype_;
  omni_common::Qwen3Decoder qwen3_;
  mlx::core::array window_;
  mlx::core::array window_squared_;
};

} // namespace firered_tts3
