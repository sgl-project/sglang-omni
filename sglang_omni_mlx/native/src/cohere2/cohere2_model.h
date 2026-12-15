// SPDX-License-Identifier: Apache-2.0
// Cohere Transcribe 2 encoder and decoder without word timestamp heads.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/nemo_features.h"
#include "mlx/mlx.h"

namespace cohere2_transcribe {

struct Cohere2Config {
  int mel_bin_count = 0;
  int subsampling_channels = 0;
  int encoder_width = 0;
  int encoder_head_count = 0;
  int encoder_layer_count = 0;
  float encoder_rope_theta = 0.0f;
  int decoder_width = 0;
  int decoder_head_count = 0;
  int decoder_kv_head_count = 0;
  int decoder_head_width = 0;
  int decoder_layer_count = 0;
  float decoder_rope_theta = 0.0f;
  int max_positions = 0;
  int vocabulary_size = 0;
  // Both stacks' RMSNorm epsilon (2^-32 in the release).
  float rms_norm_epsilon = 0.0f;
  int decoder_start_token_id = 0;
  int end_of_text_token_id = 0;
};

// Self-attention keys and values grow by one token per step; cross-attention
// keys and values are projected once from the encoder output.
struct DecoderLayerCache {
  omni_common::KVCache self_attention;
  std::optional<mlx::core::array> cross_keys;
  std::optional<mlx::core::array> cross_values;
};

class Cohere2Model {
public:
  // Reads config.json and model.safetensors of CohereLabs/cohere-transcribe-
  // 2.0. The weights run in dtype (float16 by default; bfloat16 as stored for
  // parity checks); the decoder's layers and the tied token embedding are
  // quantized to 8 bits at load unless load-time quantization is off, and
  // with encoder_bits the encoder layers' linear weights too (less memory,
  // no faster: the encoder is compute-bound).
  explicit Cohere2Model(const std::filesystem::path &model_directory,
                        mlx::core::Dtype dtype = mlx::core::float16,
                        int encoder_bits = 0);

  const Cohere2Config &config() const { return config_; }
  mlx::core::Dtype dtype() const { return dtype_; }

  // 16 kHz samples to the decoder's memory, the encoder output through the
  // encoder bridge [1, frames, decoder_width].
  mlx::core::array Encode(const std::vector<float> &samples) const;

  // Token ids [rows, length] placed from start_position on, to the logits of
  // each row's last position [rows, vocabulary]. memory_mask, additive [rows,
  // 1, 1, frames], hides the memory frames past a shorter row's.
  mlx::core::array Decode(const mlx::core::array &token_ids, int start_position,
                          const mlx::core::array &memory,
                          const std::optional<mlx::core::array> &memory_mask,
                          std::vector<DecoderLayerCache> &caches) const;

private:
  // The stages Encode runs.
  // Normalized log-mel features [1, samples / 160, mel_bins], float32.
  mlx::core::array Features(const std::vector<float> &samples) const;
  // Features to the subsampled sequence [1, frames, encoder_width].
  mlx::core::array Subsample(const mlx::core::array &features) const;
  mlx::core::array EncoderLayer(const mlx::core::array &x, int layer) const;
  // The encoder's final RMSNorm.
  mlx::core::array EncoderOutput(const mlx::core::array &x) const;
  // The encoder output projected to the decoder width.
  mlx::core::array Bridge(const mlx::core::array &encoded) const;
  mlx::core::array EncoderAttention(const mlx::core::array &x,
                                    const std::string &prefix) const;
  mlx::core::array FeedForward(const mlx::core::array &x,
                               const std::string &prefix) const;
  // [batch, length, heads * width] to RMS-normed heads [batch, heads, length,
  // width].
  mlx::core::array NormedHeads(const mlx::core::array &x, int head_count,
                               const std::string &norm) const;

  Cohere2Config config_;
  mlx::core::Dtype dtype_;
  // Log-mel features, unnormalized (1, mel_bins, frames + 1).
  omni_common::NemoFeatureExtractor features_;
  omni_common::Checkpoint checkpoint_;
};

} // namespace cohere2_transcribe
