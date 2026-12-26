// SPDX-License-Identifier: Apache-2.0
// The tokens of a tokenizer.json: their numbers and their text.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace executorch_asr {

class Vocabulary {
public:
  explicit Vocabulary(const std::filesystem::path &tokenizer_json);

  // Throws std::out_of_range for text that is not one token.
  int64_t Id(const std::string &text) const { return ids_.at(text); }
  std::vector<int64_t> Ids(const std::vector<std::string> &texts) const;
  std::string Text(const std::vector<int64_t> &ids) const;

private:
  std::vector<std::string> texts_;
  std::unordered_map<std::string, int64_t> ids_;
};

} // namespace executorch_asr
