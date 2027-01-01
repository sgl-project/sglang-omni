// SPDX-License-Identifier: Apache-2.0
// MOSS-Transcribe-Diarize on MLX: Whisper encoder, frame-merging adaptor and
// Qwen3 text decoder, loaded from the checkpoint as published.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "mlx/mlx.h"

namespace moss {

// The checkpoint's weights as the model reads them: Conv1d weights in MLX's
// layout, and the tied embedding as the output projection unless the
// checkpoint carries a prequantized one.
omni_common::WeightMap LoadedWeights(omni_common::WeightMap weights);

struct WhisperEncoderConfig {
  int num_mel_bins = 0;
  int encoder_layers = 0;
  int encoder_attention_heads = 0;
};

// The frames kept whole end at a multiple of this (0.8 s), so windows have few
// lengths: MLX on CUDA takes longer over each length it meets first.
inline constexpr int kDenseFrameStep = 40;

// The encoder frames kept of a window whose audio ends before it does: every
// frame of the audio and of the start of its silence, then one in a few, which
// stands for the frames around it.
struct KeptFrames {
  std::vector<int> positions;
  // The log of how many frames each one stands for, which the attention adds
  // to the scores of its key.
  std::vector<float> log_counts;
};
KeptFrames ThinSilence(int audio_frame_count, int window_frame_count);

class MossTranscribeDiarize {
public:
  explicit MossTranscribeDiarize(const std::filesystem::path &model_directory);

  // Window features [windows, frames, mel_bins] to audio token embeddings
  // [tokens, hidden], window_token_counts[i] tokens from window i.
  // Note (Dayuxiaoshui): the counts follow each window's own samples, so a
  // short last window contributes fewer tokens than a full one.
  // Features shorter than 30 s are of one window and end in silence, which
  // goes on to the 30 s.
  mlx::core::array
  EncodeAudio(const mlx::core::array &window_features,
              const std::vector<int> &window_token_counts) const;
  const omni_common::Qwen3Decoder &decoder() const { return decoder_; }
  // WarmQuantizedMatmul for the bits this model quantizes its layers to.
  void WarmQuantizedMatmuls() const;

  int mel_bin_count() const { return whisper_.num_mel_bins; }
  int audio_token_id() const { return audio_token_id_; }
  int audio_merge_size() const { return audio_merge_size_; }

private:
  MossTranscribeDiarize(const nlohmann::json &config,
                        const std::filesystem::path &model_directory);
  mlx::core::array Conv1d(const mlx::core::array &x, const std::string &prefix,
                          int stride) const;

  WhisperEncoderConfig whisper_;
  float adaptor_norm_eps_ = 0.0f;
  int audio_token_id_ = 0;
  int audio_merge_size_ = 0;
  omni_common::Checkpoint checkpoint_;
  omni_common::Qwen3Decoder decoder_;
};

} // namespace moss
