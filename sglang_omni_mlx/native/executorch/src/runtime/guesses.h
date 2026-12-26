// SPDX-License-Identifier: Apache-2.0
// The likely text of a recording, such as its live preview's, which often
// differs from the transcription in only a few places.
#pragma once

#include <span>
#include <utility>
#include <vector>

namespace omni_executorch {

class Guesses {
public:
  explicit Guesses(std::vector<int> token_ids)
      : token_ids_(std::move(token_ids)) {}

  // The number of proposed tokens that the model predicted.
  int Accept(std::span<const int> proposed, std::span<const int> predicted);
  // At most most_tokens guesses after the place near the last one used where
  // the last two tokens of output_ids occur.
  std::vector<int> Propose(const std::vector<int> &output_ids, int most_tokens);

private:
  std::vector<int> token_ids_;
  int next_ = 0;
  bool has_failed_ = false;
};

} // namespace omni_executorch
