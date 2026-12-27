// SPDX-License-Identifier: Apache-2.0
// One Nemotron audio stream encoded chunk by chunk and decoded greedily with
// exported programs.
#pragma once

#include <atomic>
#include <vector>

#include "common/transducer.h"
#include "nemotron/nemotron_model.h"

namespace nemotron {

class NemotronDecoder {
public:
  // Throws std::invalid_argument unless chunk_frames is positive and at most
  // the model's own.
  NemotronDecoder(const NemotronModel &model, int prompt_index,
                  int chunk_frames);
  ~NemotronDecoder();
  NemotronDecoder(const NemotronDecoder &) = delete;
  NemotronDecoder &operator=(const NemotronDecoder &) = delete;

  // Decodes the chunks whose mel frames later audio cannot change.
  void Append(const std::vector<float> &samples,
              const std::atomic<bool> &cancel);
  // Decodes everything left, tail included.
  void Finish(const std::atomic<bool> &cancel);

  const std::vector<omni_common::TransducerToken> &tokens() const {
    return tokens_;
  }

private:
  // Decodes the mel frames up to mel_frame_count, with is_last those too that
  // do not fill a chunk.
  void Decode(int mel_frame_count, bool is_last,
              const std::atomic<bool> &cancel);
  // Decodes the next frame_count encoder frames, whose chunks are together if
  // there is more than one.
  void DecodeChunks(int frame_count, bool is_one_chunk, int mel_frame_count,
                    const std::atomic<bool> &cancel);

  // The first sample that the next chunk is computed from.
  size_t FirstSample() const;

  const NemotronModel &model_;
  const int prompt_index_;
  const int chunk_frames_;
  const int stream_;
  // The audio from dropped_count_ on, after the silence before it.
  std::vector<float> samples_;
  size_t dropped_count_ = 0;
  int decoded_frames_ = 0;
  std::vector<omni_common::TransducerToken> tokens_;
};

} // namespace nemotron
