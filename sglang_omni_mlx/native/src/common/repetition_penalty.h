// SPDX-License-Identifier: Apache-2.0
// The repetition penalty of greedy decoding: divides the logits of tokens
// already in the output, or multiplies them when negative. A penalty of 1
// leaves the logits as they are.
#pragma once

#include "mlx/mlx.h"

namespace omni_common {

class RepetitionPenalty {
public:
  RepetitionPenalty(float penalty, int vocab_size);
  // Adds token_ids, int [count], to the output the penalty covers.
  void Record(const mlx::core::array &token_ids);
  // Logits [vocab] of the token after the recorded output.
  mlx::core::array Apply(const mlx::core::array &logits) const;
  // Logits [count + 1, vocab], where row i follows the recorded output and the
  // first i of speculative_ids, int32 [count].
  mlx::core::array Apply(const mlx::core::array &logits,
                         const mlx::core::array &speculative_ids) const;

private:
  bool is_active_;
  mlx::core::array penalty_;
  // The first row each token is penalized in: 0 once recorded.
  mlx::core::array first_penalized_row_;
};

} // namespace omni_common
