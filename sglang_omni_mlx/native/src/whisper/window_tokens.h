// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>

#include "common/transcription.h"

namespace whisper {

inline constexpr int kWindowSampleCount = 30 * 16000;

// What was decoded of a 30 s window, before the end of text.
struct WindowTokens {
  std::vector<int> token_ids;
  bool reached_token_limit = false;
  omni_common::DraftStatistics draft_statistics;
};

} // namespace whisper
