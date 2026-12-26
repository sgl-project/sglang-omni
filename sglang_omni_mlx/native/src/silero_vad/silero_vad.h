// SPDX-License-Identifier: Apache-2.0
// Silero VAD v6 on MLX, as Voxt's Swift MLXAudioVAD computes it.
#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/layers.h"
#include "mlx/mlx.h"
#include "silero_vad/timestamps.h"

namespace silero_vad {

// One stream's state between 512-sample chunks.
struct StreamState {
  // LSTM (hidden, cell); none before the first chunk, as in the Swift port.
  std::optional<mlx::core::array> hidden;
  std::optional<mlx::core::array> cell;
  // The previous chunk's last 64 samples (zeros at the start).
  std::vector<float> context = std::vector<float>(kContextSamples, 0.0f);
};

class SileroVAD {
public:
  // Loads config.json and model.safetensors (16 kHz branch only).
  explicit SileroVAD(const std::filesystem::path &model_directory);

  // Speech probability of each of chunk_count consecutive 512-sample chunks;
  // advances state.
  std::vector<float> Feed(const float *samples, int chunk_count,
                          StreamState &state) const;
  // Per-chunk probabilities of a whole buffer: zero-padded to whole chunks,
  // fed in order from a fresh state (Swift predictProba).
  std::vector<float>
  PredictProbabilities(const std::vector<float> &samples) const;

  const TimestampOptions &defaults() const { return defaults_; }

private:
  omni_common::Checkpoint checkpoint_;
  int filter_length_ = 256;
  int hop_length_ = 128;
  int pad_ = 64;
  int cutoff_ = 129;
  TimestampOptions defaults_;
};

// The Silero VAD of the last directory asked for, loaded on first use. The old
// model goes before a new one loads, so two never sit in memory together; a
// server keeps one, since Voxt sends the same directory every time.
class SileroVADCache {
public:
  const SileroVAD &Load(const std::string &model_directory);

private:
  std::unique_ptr<SileroVAD> model_;
  std::string model_directory_;
};

} // namespace silero_vad
