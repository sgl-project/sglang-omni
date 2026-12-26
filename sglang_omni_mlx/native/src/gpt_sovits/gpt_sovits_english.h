// SPDX-License-Identifier: Apache-2.0
// English text to ARPAbet phones: numbers and symbols read out, then the CMU
// dictionary, homographs by part of speech, and for words outside the
// dictionary compound splitting and a small GRU model.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace gpt_sovits {

// text with numbers, currency, dates, units and symbols read out in words
// (gpt_sovits_english_normalization.cpp).
std::string NormalizeEnglish(const std::string &text);

class EnglishFrontend {
public:
  explicit EnglishFrontend(const std::filesystem::path &frontend_directory);
  ~EnglishFrontend();

  std::vector<std::string> Phones(const std::string &normalized_text) const;

private:
  struct Tables;
  std::unique_ptr<const Tables> tables_;
};

} // namespace gpt_sovits
