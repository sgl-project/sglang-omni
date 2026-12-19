// SPDX-License-Identifier: Apache-2.0
// jieba's Chinese word segmentation and part-of-speech tags: a word
// dictionary searched for its most probable path, and hidden Markov models
// for the characters no word covers.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace gpt_sovits {

struct TaggedWord {
  std::u32string word;
  std::string part_of_speech;
};

class ChineseSegmenter {
public:
  // Reads the dictionary and model tables under text_data_directory.
  explicit ChineseSegmenter(const std::filesystem::path &text_data_directory);
  ~ChineseSegmenter();
  ChineseSegmenter(const ChineseSegmenter &) = delete;
  ChineseSegmenter &operator=(const ChineseSegmenter &) = delete;

  // Both cuts read normalized text only: characters from 一 to 龥 and at most
  // one phone punctuation mark, at the end, which becomes a word of its own.

  // jieba.posseg's cut with the hidden Markov model on.
  std::vector<TaggedWord> CutTagged(const std::u32string &text) const;
  // jieba's cut_for_search with the hidden Markov model on.
  std::vector<std::u32string> CutForSearch(const std::u32string &text) const;

private:
  struct Tables;
  std::unique_ptr<const Tables> tables_;
};

} // namespace gpt_sovits
