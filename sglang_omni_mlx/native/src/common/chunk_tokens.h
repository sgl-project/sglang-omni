// SPDX-License-Identifier: Apache-2.0
// How the chunks of long audio are decoded, and what each gave.
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace omni_common {

struct ChunkDecodeOptions {
  std::vector<int> prompt_ids;
  // One budget the chunks share in order; without it, each chunk has the
  // decoder's positions past the prompt.
  std::optional<int> max_new_tokens;
  // Zero decodes greedily.
  float temperature = 0.0f;
  // A chunk whose last 24 tokens use at most 3 ids stops, cut back to the
  // first copy of the repeating unit.
  bool stop_on_token_loop = false;
  // A shorter chunk is padded to this with silence.
  size_t min_chunk_samples = 0;
};

struct ChunkTokens {
  std::vector<int> token_ids;
  bool reached_token_limit = false;
};

} // namespace omni_common
