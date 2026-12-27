// SPDX-License-Identifier: Apache-2.0
// Cohere Transcribe on MLX: checkpoint loading, the log-mel front end, the
// Conformer encoder and the Transformer decoder, op for op as Voxt's Swift
// port runs them.
#pragma once

#include <atomic>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/chunk_tokens.h"
#include "common/kv_cache.h"
#include "common/layers.h"
#include "mlx/mlx.h"

namespace cohere_transcribe {

using omni_common::DecoderLayerCache;

struct CohereConfig {
  int encoder_width = 0;
  int encoder_head_count = 0;
  int encoder_layer_count = 0;
  int convolution_kernel_size = 0;
  int relative_position_count = 0;
  int mel_bin_count = 0;
  int decoder_width = 0;
  int decoder_head_count = 0;
  int decoder_layer_count = 0;
  int max_sequence_length = 0;
};

class CohereModel {
public:
  // Reads config.json and model.safetensors of an MLX Cohere Transcribe
  // checkpoint.
  explicit CohereModel(const std::filesystem::path &model_directory);

  const CohereConfig &config() const { return config_; }
  // 16 kHz samples to encoder states projected to the decoder width [1,
  // frames, width].
  mlx::core::array Encode(const std::vector<float> &samples) const;
  // Token ids [rows, length] placed from start_position on, to the logits of
  // each row's last position [rows, vocabulary]. encoder_mask, additive
  // [rows, 1, 1, frames], hides the encoder frames past a shorter row's.
  mlx::core::array Decode(const mlx::core::array &token_ids, int start_position,
                          const mlx::core::array &encoder_states,
                          const std::optional<mlx::core::array> &encoder_mask,
                          std::vector<DecoderLayerCache> &caches) const;

  // As omni_common::DecodeChunks.
  std::vector<omni_common::ChunkTokens>
  DecodeChunks(const std::vector<float> &samples,
               const std::vector<std::pair<size_t, size_t>> &chunks,
               const omni_common::ChunkDecodeOptions &options,
               int end_of_text_id, const std::atomic<bool> &cancel) const;

private:
  mlx::core::array RelativePositions(int length, mlx::core::Dtype dtype) const;
  mlx::core::array EncoderSelfAttention(const mlx::core::array &x,
                                        const mlx::core::array &positions,
                                        const std::string &prefix) const;
  mlx::core::array EncoderLayer(const mlx::core::array &x,
                                const mlx::core::array &positions,
                                int layer) const;
  mlx::core::array
  DecoderAttention(const mlx::core::array &queries_input,
                   const mlx::core::array &keys, const mlx::core::array &values,
                   const std::string &prefix, bool is_causal,
                   const std::optional<mlx::core::array> &mask) const;

  CohereConfig config_;
  // The log-mel front end's centered Hann window [512] and mel filters
  // [257, mel_bins].
  mlx::core::array hann_window_;
  mlx::core::array mel_filters_;
  // The encoder's relative positions [1, 2 * relative_position_count - 1,
  // width], from relative_position_count - 1 down.
  mlx::core::array relative_position_table_;
  // The decoder's fixed sinusoidal positions [max_sequence_length, width].
  mlx::core::array decoder_positions_;
  omni_common::Checkpoint checkpoint_;
};

} // namespace cohere_transcribe
