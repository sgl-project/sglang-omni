// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_pinyin.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "common/text.h"
#include "gpt_sovits/gpt_sovits_text_data.h"

namespace gpt_sovits {

namespace {

constexpr std::array<std::string_view, 21> kInitials = {
    "b", "p", "m", "f",  "d",  "t",  "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s"};
constexpr std::array<std::string_view, 37> kFinals = {
    "i",   "u",   "v",    "a",   "ia",   "ua",  "o",   "uo",  "e",    "ie",
    "ve",  "ai",  "uai",  "ei",  "uei",  "ao",  "iao", "ou",  "iou",  "an",
    "ian", "uan", "van",  "en",  "in",   "uen", "vn",  "ang", "iang", "uang",
    "eng", "ing", "ueng", "ong", "iong", "er",  "ê"};
// The inclusive code point ranges pypinyin reads as Chinese.
constexpr std::array<std::pair<char32_t, char32_t>, 15> kHanRanges = {
    {{0x3007, 0x3007},
     {0x3400, 0x4DBF},
     {0x4E00, 0x9FFF},
     {0xE815, 0xE864},
     {0xF900, 0xFAFF},
     {0x20000, 0x2A6DF},
     {0x2A703, 0x2B73F},
     {0x2B740, 0x2B81D},
     {0x2B825, 0x2BF6E},
     {0x2C029, 0x2CE93},
     {0x2D016, 0x2D016},
     {0x2D11B, 0x2EBD9},
     {0x2F80A, 0x2FA1F},
     {0x30000, 0x3134A},
     {0x31350, 0x32389}}};

bool IsHan(char32_t character) {
  return std::any_of(
      kHanRanges.begin(), kHanRanges.end(), [&](const auto &range) {
        return character >= range.first && character <= range.second;
      });
}

bool IsFinal(std::string_view text) {
  return std::find(kFinals.begin(), kFinals.end(), text) != kFinals.end();
}

std::string_view Initial(std::string_view syllable) {
  const auto found = std::find_if(
      kInitials.begin(), kInitials.end(),
      [&](std::string_view initial) { return syllable.starts_with(initial); });
  return found == kInitials.end() ? std::string_view() : *found;
}

// A syllable without its tone, its final spelled out: yi is i, ju jv and
// lun luen.
std::string SpelledOut(const std::string &syllable) {
  std::string spelled = syllable;
  const bool is_u_next = syllable.size() > 1 && syllable[1] == 'u';
  if (syllable.starts_with('y')) {
    if (is_u_next) {
      spelled = "v" + syllable.substr(2);
    } else if (syllable.size() > 1 && syllable[1] == 'i') {
      spelled = syllable.substr(1);
    } else {
      spelled = "i" + syllable.substr(1);
    }
  } else if (syllable.starts_with('w')) {
    spelled = is_u_next ? syllable.substr(1) : "u" + syllable.substr(1);
  } else {
  }
  if (!IsFinal(spelled)) {
    spelled = syllable;
  } else {
  }
  if (is_u_next &&
      std::string_view("jqx").find(spelled[0]) != std::string_view::npos) {
    spelled[1] = 'v';
  } else {
  }
  // iu, ui and un drop the vowel they have without an initial.
  constexpr std::array<std::pair<std::string_view, char>, 3> kShortened = {
      {{"iu", 'o'}, {"ui", 'e'}, {"un", 'e'}}};
  for (const auto &[shortened, vowel] : kShortened) {
    if (spelled.size() > shortened.size() && spelled.ends_with(shortened)) {
      spelled.insert(spelled.size() - 1, 1, vowel);
    } else {
    }
  }
  return spelled;
}

// Text replaced piece by piece with what a dictionary gives for the longest
// match; the rest stays.
class Conversion {
public:
  explicit Conversion(FieldReader reader) {
    std::vector<std::u32string> sources;
    while (!reader.AtEnd()) {
      sources.push_back(reader.Word());
      targets_.push_back(reader.Word());
    }
    sources_ = WordTrie(sources);
  }

  // Calls emit(replacement) for each piece of text.
  template <typename Emit>
  void VisitPieces(std::u32string_view text, Emit emit) const {
    while (!text.empty()) {
      const WordTrie::Match match = sources_.LongestPrefix(text);
      if (match.word == WordTrie::kNoWord) {
        emit(text.substr(0, 1));
        text.remove_prefix(1);
      } else {
        emit(std::u32string_view(targets_[match.word]));
        text.remove_prefix(match.length);
      }
    }
  }

  std::u32string Convert(std::u32string_view text) const {
    std::u32string converted;
    VisitPieces(text, [&](std::u32string_view piece) { converted += piece; });
    return converted;
  }

private:
  WordTrie sources_;
  std::vector<std::u32string> targets_;
};

} // namespace

struct PinyinDictionary::Tables {
  struct Syllable {
    std::u32string text;
    std::string final;
  };

  static constexpr uint16_t kNoSyllable = UINT16_MAX;

  explicit Tables(const std::filesystem::path &directory)
      : unified_characters(FieldReader(directory / "unified_characters.txt")),
        simplified(FieldReader(directory / "simplified.txt")),
        traditional(FieldReader(directory / "traditional.txt")),
        taiwan_variants(FieldReader(directory / "taiwan_variants.txt")) {
    std::unordered_map<std::string, uint16_t> indices;
    const auto read_syllable = [&](FieldReader &reader) {
      const std::string syllable = reader.Text();
      const auto [found, is_new] =
          indices.emplace(syllable, static_cast<uint16_t>(syllables.size()));
      if (is_new) {
        syllables.push_back({std::u32string(syllable.begin(), syllable.end()),
                             SyllableFinal(syllable)});
      } else {
      }
      return found->second;
    };
    FieldReader character_reader(directory / "pinyin_characters.txt");
    while (!character_reader.AtEnd()) {
      const char32_t character = character_reader.Word().at(0);
      character_syllables.emplace(character, read_syllable(character_reader));
    }
    FieldReader phrase_reader(directory / "pinyin_phrases.txt");
    std::vector<std::u32string> sorted_phrases;
    while (!phrase_reader.AtEnd()) {
      sorted_phrases.push_back(phrase_reader.Word());
      phrase_begins.push_back(static_cast<uint32_t>(phrase_syllables.size()));
      for (size_t i = 0; i < sorted_phrases.back().size(); ++i) {
        phrase_syllables.push_back(read_syllable(phrase_reader));
      }
    }
    phrases = WordTrie(sorted_phrases);
  }

  // The syllable of each character of text, phrases read together. kNoSyllable
  // where a character has none.
  std::vector<uint16_t> SyllableIndices(std::u32string_view text) const {
    std::vector<uint16_t> syllable_indices;
    syllable_indices.reserve(text.size());
    bool is_phrase_possible = true;
    while (!text.empty()) {
      WordTrie::Match phrase;
      if (is_phrase_possible) {
        const size_t followed = phrases.VisitPrefixes(
            text, [&](const WordTrie::Match &match) { phrase = match; });
        // Text that ends inside a longer phrase is read character by
        // character, without a look for shorter phrases in it.
        is_phrase_possible =
            phrase.word != WordTrie::kNoWord || followed < text.size();
      } else {
      }
      if (phrase.word != WordTrie::kNoWord) {
        const auto begin =
            phrase_syllables.begin() + phrase_begins[phrase.word];
        syllable_indices.insert(syllable_indices.end(), begin,
                                begin + phrase.length);
        text.remove_prefix(phrase.length);
      } else {
        const auto found = character_syllables.find(text[0]);
        syllable_indices.push_back(
            found == character_syllables.end() ? kNoSyllable : found->second);
        text.remove_prefix(1);
      }
    }
    return syllable_indices;
  }

  // A character's syllable; a Chinese character without one is written with
  // the neutral tone's digit, as pypinyin does.
  std::u32string SyllableText(char32_t character, uint16_t index) const {
    if (index != kNoSyllable) {
      return syllables[index].text;
    } else if (IsHan(character)) {
      return {character, U'5'};
    } else {
      return {character};
    }
  }

  std::unordered_map<char32_t, uint16_t> character_syllables;
  WordTrie phrases;
  std::vector<uint32_t> phrase_begins;
  std::vector<uint16_t> phrase_syllables;
  std::vector<Syllable> syllables;
  // OpenCC first unifies compatibility characters.
  Conversion unified_characters;
  Conversion simplified;
  Conversion traditional;
  Conversion taiwan_variants;
};

PinyinDictionary::PinyinDictionary(
    const std::filesystem::path &text_data_directory)
    : tables_(std::make_unique<const Tables>(text_data_directory)) {}

PinyinDictionary::~PinyinDictionary() = default;

std::vector<std::string>
PinyinDictionary::Finals(const std::u32string &text) const {
  std::vector<std::string> finals;
  VisitRuns(
      text, IsHan,
      [&](std::u32string_view run) {
        for (const uint16_t index : tables_->SyllableIndices(run)) {
          finals.push_back(index == Tables::kNoSyllable
                               ? std::string()
                               : tables_->syllables[index].final);
        }
      },
      [&](std::u32string_view run) {
        finals.push_back(omni_common::ToUtf8(run));
      });
  return finals;
}

std::vector<std::u32string>
PinyinDictionary::CharacterSyllables(const std::u32string &text) const {
  const std::vector<uint16_t> indices = tables_->SyllableIndices(text);
  std::vector<std::u32string> syllables;
  syllables.reserve(text.size());
  for (size_t i = 0; i < text.size(); ++i) {
    syllables.push_back(tables_->SyllableText(text[i], indices[i]));
  }
  return syllables;
}

std::u32string PinyinDictionary::Simplified(const std::u32string &text) const {
  return tables_->simplified.Convert(tables_->unified_characters.Convert(text));
}

std::u32string PinyinDictionary::Traditional(const std::u32string &text) const {
  // A variant phrase is only looked for within one phrase, or within the
  // characters between two.
  std::u32string traditional;
  std::u32string characters;
  const auto flush_characters = [&] {
    traditional += tables_->taiwan_variants.Convert(characters);
    characters.clear();
  };
  tables_->traditional.VisitPieces(
      tables_->unified_characters.Convert(text),
      [&](std::u32string_view piece) {
        if (piece.size() > 1) {
          flush_characters();
          traditional += tables_->taiwan_variants.Convert(piece);
        } else {
          characters += piece;
        }
      });
  flush_characters();
  return traditional;
}

std::string SyllableInitial(const std::string &syllable) {
  return std::string(Initial(syllable));
}

std::string SyllableFinal(const std::string &syllable) {
  std::string letters;
  char tone = '5';
  bool has_tone = false;
  for (const char character : syllable) {
    if (character < '0' || character > '9') {
      letters.push_back(character);
    } else if (!has_tone && character != '5') {
      tone = character;
      has_tone = true;
    } else {
    }
  }
  const std::string spelled = SpelledOut(letters);
  std::string final = spelled.substr(Initial(spelled).size());
  if (!IsFinal(final)) {
    // yo has no other spelling of its final.
    const bool is_glide = spelled.starts_with('y') || spelled.starts_with('w');
    final = is_glide ? spelled.substr(1) : std::string();
  } else {
  }
  return IsFinal(final) ? final + tone : std::string();
}

} // namespace gpt_sovits
