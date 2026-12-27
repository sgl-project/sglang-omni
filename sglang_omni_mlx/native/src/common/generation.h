// SPDX-License-Identifier: Apache-2.0
// How an ASR or TTS generation ends: a finish reason, cancellation, or a
// request that the model cannot do.
#pragma once

#include <stdexcept>

namespace omni_common {

enum class FinishReason { kStop, kLength };

inline const char *FinishReasonName(FinishReason reason) {
  return reason == FinishReason::kStop ? "stop" : "length";
}

class GenerationCancelled : public std::runtime_error {
public:
  GenerationCancelled() : std::runtime_error("generation cancelled") {}
};

// Its message tells the client what to change.
class UnsupportedRequest : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

} // namespace omni_common
