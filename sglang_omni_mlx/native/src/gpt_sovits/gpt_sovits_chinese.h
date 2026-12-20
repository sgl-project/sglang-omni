// SPDX-License-Identifier: Apache-2.0
// Chinese text to phones: numbers, dates and units read out in characters,
// words segmented, polyphonic characters resolved by G2PW, then tone sandhi
// and erhua.
#pragma once

#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpt_sovits/gpt_sovits_bert.h"
#include "gpt_sovits/gpt_sovits_pinyin.h"
#include "gpt_sovits/gpt_sovits_segmenter.h"

namespace gpt_sovits {

// The sentences of text with every number, date, time, unit and symbol read
// out in Chinese characters (gpt_sovits_chinese_normalization.cpp).
std::vector<std::u32string>
NormalizeChineseSentences(const std::u32string &text,
                          const PinyinDictionary &dictionary);

// Merges segmented words that tone sandhi reads together
// (gpt_sovits_tone_sandhi.cpp).
std::vector<TaggedWord> MergeForToneSandhi(std::vector<TaggedWord> words,
                                           const PinyinDictionary &dictionary);
// Applies 不, 一, neutral-tone and third-tone sandhi to a word's toned finals,
// one for each character and none empty.
std::vector<std::string> ApplyToneSandhi(const std::u32string &word,
                                         const std::string &part_of_speech,
                                         std::vector<std::string> finals,
                                         const ChineseSegmenter &segmenter);

class ChineseFrontend {
public:
  ChineseFrontend(const std::filesystem::path &frontend_directory,
                  std::shared_ptr<const ChineseSegmenter> segmenter,
                  std::shared_ptr<const PinyinDictionary> dictionary,
                  std::shared_ptr<const G2pwPredictor> g2pw);

  // text read out in Chinese characters and phone punctuation only, with
  // repeated punctuation collapsed.
  std::u32string Normalize(const std::u32string &text) const;
  // Queues the prediction of the texts' polyphonic characters, in one batch;
  // the future waits for it. The phones of each normalized text. Throws
  // std::invalid_argument for a character without pinyin.
  std::future<std::vector<std::vector<std::string>>>
  Phones(const std::vector<std::u32string> &normalized_texts) const;

private:
  // segment holds at most one punctuation mark, its last character.
  void AppendSegmentPhones(
      const std::u32string &segment,
      const std::vector<std::optional<std::string>> &predicted_pinyins,
      std::vector<std::string> &phones) const;
  // The initial and toned final phones of a pinyin initial and toned final.
  std::pair<std::string, std::string>
  SyllablePhones(const std::string &initial, const std::string &final) const;

  std::shared_ptr<const ChineseSegmenter> segmenter_;
  std::shared_ptr<const PinyinDictionary> dictionary_;
  std::shared_ptr<const G2pwPredictor> g2pw_;
  std::unordered_map<std::string, std::pair<std::string, std::string>>
      phones_by_syllable_;
  std::unordered_map<std::u32string, std::vector<std::string>>
      polyphonic_words_;
};

} // namespace gpt_sovits
