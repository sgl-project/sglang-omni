// SPDX-License-Identifier: Apache-2.0
#include "common/repetition_penalty.h"

#include <limits>
#include <vector>

namespace omni_common {

namespace mx = mlx::core;

namespace {

std::vector<mx::array> PenalizeGraph(const std::vector<mx::array> &inputs) {
  const mx::array scores = mx::astype(inputs[0], mx::float32);
  const mx::array is_penalized = mx::less_equal(inputs[1], inputs[2]);
  const mx::array &penalty = inputs[3];
  const mx::array penalized =
      mx::where(mx::less(scores, mx::array(0.0f)),
                mx::multiply(scores, penalty), mx::divide(scores, penalty));
  return {mx::where(is_penalized, penalized, scores)};
}

// Compiled into one kernel, so a long guess's rows need no intermediate copies.
mx::array Penalize(const mx::array &logits,
                   const mx::array &first_penalized_row, const mx::array &rows,
                   const mx::array &penalty) {
  static const auto compiled = mx::compile(PenalizeGraph, /*shapeless=*/true);
  return compiled({logits, first_penalized_row, rows, penalty})[0];
}

} // namespace

RepetitionPenalty::RepetitionPenalty(float penalty, int vocab_size)
    : is_active_(penalty != 1.0f), penalty_(penalty),
      first_penalized_row_(
          mx::full({vocab_size}, std::numeric_limits<int>::max(), mx::int32)) {}

void RepetitionPenalty::Record(const mx::array &token_ids) {
  if (is_active_ && token_ids.size() > 0) {
    first_penalized_row_ =
        mx::put_along_axis(first_penalized_row_, token_ids, mx::array(0), 0);
  } else {
  }
}

mx::array RepetitionPenalty::Apply(const mx::array &logits) const {
  if (is_active_) {
    return Penalize(logits, first_penalized_row_, mx::array(0), penalty_);
  } else {
    return logits;
  }
}

mx::array RepetitionPenalty::Apply(const mx::array &logits,
                                   const mx::array &speculative_ids) const {
  if (is_active_) {
    const int count = speculative_ids.shape(0);
    const mx::array rows = mx::expand_dims(mx::arange(count + 1, mx::int32), 1);
    // The minimum keeps a repeated token's first row, and a recorded one's 0.
    const mx::array first_penalized_row =
        count == 0
            ? first_penalized_row_
            : mx::scatter_min(first_penalized_row_, speculative_ids,
                              mx::slice(rows, {1, 0}, {count + 1, 1}), 0);
    return Penalize(logits, first_penalized_row, rows, penalty_);
  } else {
    return logits;
  }
}

} // namespace omni_common
