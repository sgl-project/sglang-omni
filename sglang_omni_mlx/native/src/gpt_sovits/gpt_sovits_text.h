// SPDX-License-Identifier: Apache-2.0
// The text frontend: a request's text cut into sentences, each sentence into
// Chinese and English spans, and every span into phone ids with its BERT
// features.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "gpt_sovits/gpt_sovits_bert.h"
#include "gpt_sovits/gpt_sovits_chinese.h"
#include "gpt_sovits/gpt_sovits_english.h"
#include "mlx/mlx.h"

namespace gpt_sovits {

// kChinese reads Latin-script spans as English and the rest as Chinese;
// kEnglish reads everything as English.
enum class TextLanguage { kChinese, kEnglish };

inline constexpr size_t kMaxRequestCharacters = 10000;

// The sentences to synthesize one by one: balanced for length within each
// line, punctuation kept. Throws std::invalid_argument for text that is
// empty, has nothing to speak, or is over kMaxRequestCharacters.
std::vector<std::string> SplitSentences(const std::string &text);

// A reference transcript closed with a full stop unless it already ends a
// clause. Throws std::invalid_argument when it is empty, holds kana or hangul,
// or is over 510 characters with that full stop.
std::string PreparePromptText(const std::string &text);
// One sentence cleaned for synthesis: repeated punctuation collapsed, every
// line closed, a pause before a very short first clause. Throws
// std::invalid_argument when nothing is left, it holds kana or hangul, or it is
// over 510 characters.
std::string PrepareTargetText(const std::string &text, TextLanguage language);

struct PhoneSequence {
  std::vector<int> phone_ids;
  // [phones, kBertFeatureSize], zero for English phones.
  mlx::core::array bert_features;
};

class TextFrontend {
public:
  // text_data_directory holds the dictionaries the build generates.
  TextFrontend(const std::filesystem::path &frontend_directory,
               const std::filesystem::path &text_data_directory,
               const std::filesystem::path &g2pw_directory,
               const std::filesystem::path &bert_directory,
               mlx::core::Dtype dtype);

  // The phones and features of prepared texts, encoded together. The
  // features may still be computing. Throws std::invalid_argument for text it
  // cannot read: in prepared text a character without pinyin, an English
  // number of over 36 digits, or Chinese over BERT's length once its numbers
  // are read out.
  std::vector<PhoneSequence> Process(const std::vector<std::string> &texts,
                                     TextLanguage language) const;

private:
  std::unique_ptr<const ChineseFrontend> chinese_;
  std::unique_ptr<const EnglishFrontend> english_;
  std::unique_ptr<const ChineseBert> bert_;
  mlx::core::Dtype dtype_;
};

} // namespace gpt_sovits
