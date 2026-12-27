// SPDX-License-Identifier: Apache-2.0
#include "runtime/guesses.h"

#include <algorithm>
#include <cstdlib>

namespace omni_executorch {

namespace {

constexpr int kSearchTokens = 16;

} // namespace

int Guesses::Accept(std::span<const int> proposed,
                    std::span<const int> predicted) {
  int accepted = 0;
  while (accepted < static_cast<int>(proposed.size()) &&
         proposed[accepted] == predicted[accepted]) {
    ++accepted;
  }
  next_ += accepted;
  has_failed_ = accepted == 0;
  return accepted;
}

std::vector<int> Guesses::Propose(const std::vector<int> &output_ids,
                                  int most_tokens) {
  // note (XXXXRT): after a proposal of which nothing held, the draft goes
  // first.
  if (has_failed_ || output_ids.size() < 2) {
    has_failed_ = false;
    return {};
  } else {
  }
  const int count = static_cast<int>(token_ids_.size());
  const int last = std::min(count - 1, next_ + kSearchTokens);
  int nearest = -1;
  for (int i = std::max(1, next_ - kSearchTokens); i < last; ++i) {
    if (token_ids_[i - 1] == output_ids[output_ids.size() - 2] &&
        token_ids_[i] == output_ids.back() &&
        (nearest < 0 || std::abs(i - next_) < std::abs(nearest - next_))) {
      nearest = i;
    } else {
    }
  }
  if (nearest < 0) {
    return {};
  } else {
    next_ = nearest + 1;
    const int length = std::clamp(count - next_, 0, most_tokens);
    return {token_ids_.begin() + next_, token_ids_.begin() + next_ + length};
  }
}

} // namespace omni_executorch
