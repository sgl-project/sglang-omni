// SPDX-License-Identifier: Apache-2.0
// What the Chinese dictionaries share: reading the files
// scripts/gpt_sovits_text_data.py writes, the trie that finds their words in
// text, and cutting text into runs.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/text.h"

namespace gpt_sovits {

// The fields of a dictionary file in order; spaces and line ends part them.
class FieldReader {
public:
  explicit FieldReader(const std::filesystem::path &path)
      : path_(path.string()) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    contents_.resize(file ? static_cast<size_t>(file.tellg()) : 0);
    file.seekg(0);
    if (!file.read(contents_.data(),
                   static_cast<std::streamsize>(contents_.size()))) {
      throw std::runtime_error("cannot read " + path_);
    } else {
    }
  }

  bool AtEnd() const { return position_ >= contents_.size(); }

  std::string Text() {
    const size_t end = contents_.find_first_of(" \n", position_);
    if (end == std::string::npos) {
      throw std::runtime_error(path_ + " ends early");
    } else {
      std::string field = contents_.substr(position_, end - position_);
      position_ = end + 1;
      return field;
    }
  }

  std::u32string Word() { return omni_common::FromUtf8(Text()); }

  double Number() {
    const char *begin = contents_.c_str() + position_;
    char *end = nullptr;
    const double number = std::strtod(begin, &end);
    if (end == begin) {
      throw std::runtime_error(path_ + " lacks a number");
    } else {
      position_ += static_cast<size_t>(end - begin) + 1;
      return number;
    }
  }

  size_t Count() { return static_cast<size_t>(Number()); }

private:
  std::string path_;
  std::string contents_;
  size_t position_ = 0;
};

// Words by their characters. Nodes are in breadth-first order, so the children
// of one node are neighbours, sorted by character.
class WordTrie {
public:
  static constexpr int kNoWord = -1;

  // A word at the start of some text, by its place in the sorted words.
  struct Match {
    size_t length = 0;
    int word = kNoWord;
  };

  WordTrie() = default;

  // words must be sorted by code point and differ.
  explicit WordTrie(const std::vector<std::u32string> &words) {
    struct WordRange {
      uint32_t begin;
      uint32_t end;
      uint32_t length;
    };
    std::vector<WordRange> ranges = {
        {0, static_cast<uint32_t>(words.size()), 0}};
    characters_.push_back(0);
    for (size_t node = 0; node < ranges.size(); ++node) {
      auto [begin, end, length] = ranges[node];
      if (begin < end && words[begin].size() == length) {
        words_.push_back(static_cast<int>(begin));
        ++begin;
      } else {
        words_.push_back(kNoWord);
      }
      first_children_.push_back(static_cast<uint32_t>(ranges.size()));
      while (begin < end) {
        const char32_t character = words[begin][length];
        uint32_t next = begin + 1;
        while (next < end && words[next][length] == character) {
          ++next;
        }
        characters_.push_back(character);
        ranges.push_back({begin, next, length + 1});
        begin = next;
      }
    }
    first_children_.push_back(static_cast<uint32_t>(ranges.size()));
    characters_.shrink_to_fit();
    words_.shrink_to_fit();
    first_children_.shrink_to_fit();
  }

  // Calls visit(match) for every word text starts with, the shortest first.
  // Returns how many characters of text some word starts with.
  template <typename Visit>
  size_t VisitPrefixes(std::u32string_view text, Visit visit) const {
    size_t node = 0;
    for (size_t i = 0; i < text.size(); ++i) {
      const auto begin = characters_.begin() + first_children_[node];
      const auto end = characters_.begin() + first_children_[node + 1];
      const auto child = std::lower_bound(begin, end, text[i]);
      if (child == end || *child != text[i]) {
        return i;
      } else {
        node = static_cast<size_t>(child - characters_.begin());
      }
      if (words_[node] != kNoWord) {
        visit(Match{i + 1, words_[node]});
      } else {
      }
    }
    return text.size();
  }

  // The longest word text starts with.
  Match LongestPrefix(std::u32string_view text) const {
    Match longest;
    VisitPrefixes(text, [&](const Match &match) { longest = match; });
    return longest;
  }

  // The word's place in the sorted words, or kNoWord.
  int Find(std::u32string_view word) const {
    const Match longest = LongestPrefix(word);
    return longest.length == word.size() ? longest.word : kNoWord;
  }

private:
  std::vector<char32_t> characters_;
  std::vector<uint32_t> first_children_;
  std::vector<int> words_;
};

// Calls visit_matching for every run of characters that match, and visit_other
// for the runs between them.
template <typename Predicate, typename VisitMatching, typename VisitOther>
void VisitRuns(std::u32string_view text, Predicate matches,
               VisitMatching visit_matching, VisitOther visit_other) {
  while (!text.empty()) {
    const bool is_matching = matches(text[0]);
    size_t length = 1;
    while (length < text.size() && matches(text[length]) == is_matching) {
      ++length;
    }
    const std::u32string_view run = text.substr(0, length);
    text.remove_prefix(length);
    if (is_matching) {
      visit_matching(run);
    } else {
      visit_other(run);
    }
  }
}

} // namespace gpt_sovits
