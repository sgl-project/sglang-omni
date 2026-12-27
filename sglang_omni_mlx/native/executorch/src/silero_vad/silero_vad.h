// SPDX-License-Identifier: Apache-2.0
// Silero VAD v6 on the CPU, where a chunk takes less time than starting the
// GPU for it would.
#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "silero_vad/timestamps.h"

namespace silero_vad {

inline constexpr int kLstmSize = 128;

// One stream's state between 512-sample chunks.
struct StreamState {
  std::vector<float> hidden = std::vector<float>(kLstmSize, 0.0f);
  std::vector<float> cell = std::vector<float>(kLstmSize, 0.0f);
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
  // fed in order from a fresh state.
  std::vector<float>
  PredictProbabilities(const std::vector<float> &samples) const;

  const TimestampOptions &defaults() const { return defaults_; }

private:
  // Weights [kernel_size, inputs, outputs] and one bias for each output.
  struct Layer {
    int outputs = 0;
    int kernel_size = 0;
    int inputs = 0;
    std::vector<float> weights;
    std::vector<float> biases;

    // Input [steps, inputs], already padded, to [new steps, outputs].
    std::vector<float> Convolve(const std::vector<float> &input,
                                int stride) const;
  };

  // What the LSTM reads of a chunk: kLstmSize values.
  std::vector<float> Features(const float *context, const float *samples) const;
  // The probability of the chunk with these features; advances state's LSTM.
  float Advance(const std::vector<float> &features, StreamState &state) const;

  std::map<std::string, Layer> layers_;
  TimestampOptions defaults_;
};

} // namespace silero_vad
