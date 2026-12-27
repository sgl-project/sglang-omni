// SPDX-License-Identifier: Apache-2.0
// The programs of a model that runs on the GPU from samples to token ids, and
// keeps what one call leaves for the next in buffers of its own.
#pragma once

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "common/chunk_tokens.h"
#include "common/transducer.h"
#include "nlohmann/json.hpp"
#include "runtime/programs.h"

namespace omni_executorch {

// Lives on one thread.
class SpeechProgram {
public:
  // Loads these methods of the model in directory.
  SpeechProgram(const std::filesystem::path &directory,
                const std::vector<std::string> &methods);

  const nlohmann::json &settings() const { return settings_; }

  // What a method returns for the samples, which only some methods take, and
  // then for each list of numbers.
  std::vector<int> Run(const std::string &method,
                       const std::vector<float> &samples,
                       const std::vector<std::vector<int>> &numbers);

  // The methods begin and round of a decoder that reads encoded_rows rows of
  // the encoder: the tokens after the prompt, which has at least two, until
  // the end of text or max_new_tokens.
  omni_common::ChunkTokens
  DecodeText(int encoded_rows, const omni_common::ChunkDecodeOptions &options,
             int max_new_tokens, int end_of_text_id,
             const std::atomic<bool> &cancel);

  // The method round of a transducer: the tokens of the frames that were
  // encoded last, which belong to stream and begin with first_frame.
  std::vector<omni_common::TransducerToken>
  DecodeFrames(int stream, int first_frame, const std::atomic<bool> &cancel);

private:
  const nlohmann::json settings_;
  Program program_;
  // The inputs of a call, and in the first its output too.
  size_t byte_count_ = 0;
  PinnedMemory host_;
  DeviceMemory device_;
};

// Samples with silence before and after them, sample_count in all.
std::vector<float> Padded(const std::vector<float> &samples, size_t before,
                          size_t sample_count);

// The encoders that NVIDIA's NeMo trained take a recording this way: features
// every 10 ms, and a row for every 8 of them.
struct NemoInput {
  std::vector<float> samples;
  int frame_count = 0;
};
// Throws std::invalid_argument if samples have more than most_rows rows.
NemoInput NemoInputOf(const std::vector<float> &samples, int most_rows);

} // namespace omni_executorch
