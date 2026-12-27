// SPDX-License-Identifier: Apache-2.0
// One Nemotron audio stream encoded chunk by chunk and decoded greedily on
// MLX.
#pragma once

#include <atomic>
#include <optional>
#include <vector>

#include "common/transducer.h"
#include "nemotron/nemotron_model.h"

namespace nemotron {

class NemotronDecoder {
public:
  // Throws std::invalid_argument unless chunk_frames is positive.
  NemotronDecoder(const NemotronModel &model, int prompt_index,
                  int chunk_frames);

  // Decodes the chunks whose mel frames later audio cannot change.
  void Append(const std::vector<float> &samples,
              const std::atomic<bool> &cancel);
  // Decodes everything left, tail included.
  void Finish(const std::atomic<bool> &cancel);

  const std::vector<omni_common::TransducerToken> &tokens() const {
    return tokens_;
  }

private:
  void Decode(int mel_frame_limit, bool flush, const std::atomic<bool> &cancel);
  // Subsampled frames of mel frames consumed_mel_frames_ up to end, from the
  // kept audio's mel, which starts at first_frame; none once the last chunk
  // adds no frame.
  std::optional<mlx::core::array> SubsampleTo(const mlx::core::array &mel,
                                              int first_frame, int end,
                                              bool last_chunk);
  void DecodeChunk(const mlx::core::array &prompted);

  const NemotronModel &model_;
  int prompt_index_ = 0;
  int chunk_frames_ = 0;
  // The audio from sample_offset_ on; earlier samples feed no mel frame that
  // is still to be decoded, so they are dropped.
  std::vector<float> samples_;
  int sample_offset_ = 0;

  // Encoder state between chunks.
  std::vector<LayerCache> layer_caches_;
  std::optional<mlx::core::array> mel_cache_;
  int emitted_frames_ = 0;
  int consumed_mel_frames_ = 0;

  // Greedy RNN-T state between chunks.
  int last_token_ = 0;
  std::optional<LstmState> prediction_state_;
  int decoded_frames_ = 0;
  std::vector<omni_common::TransducerToken> tokens_;
};

} // namespace nemotron
