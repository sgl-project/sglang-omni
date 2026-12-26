// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <string>

namespace omni_common {

enum class DraftPolicy { kAdaptive, kFixed };

DraftPolicy ParseDraftPolicy(const std::string &value);

// A DFlash draft as every server and CLI that takes one reads it, from
// --draft-model-path DIR, --draft-bits 4|6|8 and --draft-policy
// adaptive|fixed.
struct DraftOptions {
  // Empty decodes without a draft.
  std::filesystem::path directory;
  // 0 keeps the weights as stored, otherwise the linear layers are quantized
  // on load.
  int quantization_bits = 0;
  // Adaptive backs off to plain decoding while the draft is slower.
  DraftPolicy policy = DraftPolicy::kFixed;

  // Setters for the three flags, as ServedKind::flags takes them.
  std::map<std::string, std::function<void(const std::string &)>> Flags();
  // Throws std::invalid_argument for bits other than 4, 6 or 8, or for bits
  // without a draft.
  void Check() const;
};

} // namespace omni_common
