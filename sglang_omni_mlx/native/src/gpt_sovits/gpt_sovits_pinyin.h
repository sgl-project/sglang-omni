// SPDX-License-Identifier: Apache-2.0
// Dictionary pinyin, and the traditional to simplified conversion run before
// it. Syllables are written with a trailing tone digit, 5 for the neutral
// tone, and v for ü, as in lv4.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace gpt_sovits {

class PinyinDictionary {
public:
  // Reads the pinyin and character tables under text_data_directory.
  explicit PinyinDictionary(const std::filesystem::path &text_data_directory);
  ~PinyinDictionary();
  PinyinDictionary(const PinyinDictionary &) = delete;
  PinyinDictionary &operator=(const PinyinDictionary &) = delete;

  // The toned final of each Chinese character of text, phrases read as their
  // dictionary entry, and empty for a syllable without a final: pypinyin's
  // lazy_pinyin with Style.FINALS_TONE3 and neutral_tone_with_five. A run of
  // other characters stays one entry, unchanged.
  std::vector<std::string> Finals(const std::u32string &text) const;
  // The syllable of each character of text, as G2PW looks up the characters
  // its model does not cover. Phrases are cut from the whole text, not from
  // each run of Chinese characters, and a character without a syllable stays
  // as it is, a Chinese one with the neutral tone's digit.
  std::vector<std::u32string>
  CharacterSyllables(const std::u32string &text) const;
  // OpenCC's t2s.
  std::u32string Simplified(const std::u32string &text) const;
  // OpenCC's s2tw, the script G2PW reads; it keeps the number of characters.
  std::u32string Traditional(const std::u32string &text) const;

private:
  struct Tables;
  std::unique_ptr<const Tables> tables_;
};

// pypinyin.contrib.tone_convert's to_initials and to_finals_tone3 (strict,
// neutral_tone_with_five) of one syllable with a tone digit.
std::string SyllableInitial(const std::string &syllable);
std::string SyllableFinal(const std::string &syllable);

} // namespace gpt_sovits
