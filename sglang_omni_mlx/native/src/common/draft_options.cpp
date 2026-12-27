// SPDX-License-Identifier: Apache-2.0
#include "common/draft_options.h"

#include <stdexcept>

namespace omni_common {

DraftPolicy ParseDraftPolicy(const std::string &value) {
  if (value == "adaptive") {
    return DraftPolicy::kAdaptive;
  } else if (value == "fixed") {
    return DraftPolicy::kFixed;
  } else {
    throw std::invalid_argument("--draft-policy must be adaptive or fixed");
  }
}

std::map<std::string, std::function<void(const std::string &)>>
DraftOptions::Flags() {
  return {
      {"--draft-model-path",
       [this](const std::string &value) { directory = value; }},
      {"--draft-bits",
       [this](const std::string &value) {
         quantization_bits = std::stoi(value);
       }},
      {"--draft-policy",
       [this](const std::string &value) { policy = ParseDraftPolicy(value); }},
  };
}

void DraftOptions::Check() const {
  if (quantization_bits != 0 && quantization_bits != 4 &&
      quantization_bits != 6 && quantization_bits != 8) {
    throw std::invalid_argument("--draft-bits must be 4, 6 or 8");
  } else if (quantization_bits != 0 && directory.empty()) {
    throw std::invalid_argument("--draft-bits needs --draft-model-path");
  } else {
  }
}

} // namespace omni_common
