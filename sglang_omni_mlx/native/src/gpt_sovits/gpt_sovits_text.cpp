// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_text.h"

#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "common/text.h"
#include "gpt_sovits/gpt_sovits_symbols.h"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

using CharacterRange = std::pair<char32_t, char32_t>;

// Characters that count as digits without being decimal digits: superscripts,
// subscripts and circled, parenthesized or dotted numbers.
constexpr CharacterRange kDigitSymbolRanges[] = {
    {0xB2, 0xB3},       {0xB9, 0xB9},       {0x1369, 0x1371},
    {0x19DA, 0x19DA},   {0x2070, 0x2070},   {0x2074, 0x2079},
    {0x2080, 0x2089},   {0x2460, 0x2468},   {0x2474, 0x247C},
    {0x2488, 0x2490},   {0x24EA, 0x24EA},   {0x24F5, 0x24FD},
    {0x24FF, 0x24FF},   {0x2776, 0x277E},   {0x2780, 0x2788},
    {0x278A, 0x2792},   {0x10A40, 0x10A43}, {0x10E60, 0x10E68},
    {0x11052, 0x1105A}, {0x1F100, 0x1F10A}};
constexpr CharacterRange kHanRanges[] = {
    {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xF900, 0xFAFF}, {0x20000, 0x323AF}};
constexpr CharacterRange kLatinRanges[] = {
    {'A', 'Z'}, {'a', 'z'}, {0xC0, 0xD6}, {0xD8, 0xF6}, {0xF8, 0x24F}};
// Every kana and hangul block, enclosed and half-width forms included, but
// the katakana middle dot.
constexpr CharacterRange kKanaAndHangulRanges[] = {
    {0x1100, 0x11FF}, {0x3040, 0x30FA},  {0x30FC, 0x30FF}, {0x3130, 0x318F},
    {0x31F0, 0x31FF}, {0x3200, 0x321E},  {0x3260, 0x327E}, {0x32D0, 0x32FE},
    {0x3300, 0x3357}, {0xA960, 0xA97F},  {0xAC00, 0xD7FF}, {0xFF66, 0xFF9F},
    {0xFFA0, 0xFFDC}, {0x1AFF0, 0x1B16F}};

constexpr std::u32string_view kChinesePunctuation =
    U"，。！？、；：“”‘’（）《》【】—…,.!?;:()-'\"";
constexpr std::u32string_view kSentencePunctuation = U",.!?，。！？";
constexpr std::u32string_view kClausePunctuation = U"，。？！,.?!~:：—…";
constexpr std::u32string_view kSentenceEnds = U"。？！!?";
constexpr std::u32string_view kClosingMarks = U"\"'”’」』）)";
constexpr std::u32string_view kLineBreaks = U"\n\v\f\r\x1c\x1d\x1e\x85  ";
constexpr std::array<std::u32string_view, 7> kTitles = {
    U"mr", U"mrs", U"ms", U"dr", U"prof", U"sr", U"jr"};

// Roughly one to ten seconds of speech at normal speed, a Chinese character
// being one unit and an English word one and a half.
constexpr double kMinSentenceUnits = 6.0;
constexpr double kMaxSentenceUnits = 48.0;
constexpr double kEnglishWordUnits = 1.5;
// BERT reads at most 512 tokens with its two special tokens.
constexpr size_t kMaxTextCharacters = 510;
// Preparing a sentence can add a leading pause and a final stop.
constexpr size_t kMaxSentenceCharacters = kMaxTextCharacters - 2;
constexpr size_t kMinFirstClauseCharacters = 4;
constexpr size_t kMinPhones = 6;
constexpr size_t kMinEnglishPhones = 4;

template <size_t count>
bool IsInRanges(char32_t character, const CharacterRange (&ranges)[count]) {
  return std::any_of(std::begin(ranges), std::end(ranges),
                     [character](const CharacterRange &range) {
                       return character >= range.first &&
                              character <= range.second;
                     });
}

bool IsOneOf(char32_t character, std::u32string_view characters) {
  return characters.find(character) != std::u32string_view::npos;
}

bool IsHan(char32_t character) { return IsInRanges(character, kHanRanges); }

bool IsAsciiLetter(char32_t character) {
  return (character >= 'a' && character <= 'z') ||
         (character >= 'A' && character <= 'Z');
}

bool IsDecimalDigit(char32_t character) {
  static const CFCharacterSetRef decimal_digits =
      CFCharacterSetGetPredefined(kCFCharacterSetDecimalDigit);
  if (character < 0x80) {
    return character >= '0' && character <= '9';
  } else {
    return CFCharacterSetIsLongCharacterMember(decimal_digits, character);
  }
}

// A letter, digit or underscore of any script; combining marks are not.
bool IsWordCharacter(char32_t character) {
  static const CFCharacterSetRef letters_marks_and_digits =
      CFCharacterSetGetPredefined(kCFCharacterSetAlphaNumeric);
  static const CFCharacterSetRef marks =
      CFCharacterSetGetPredefined(kCFCharacterSetNonBase);
  if (character < 0x80) {
    return IsAsciiLetter(character) || IsDecimalDigit(character) ||
           character == '_';
  } else if (IsHan(character)) {
    return true;
  } else {
    return CFCharacterSetIsLongCharacterMember(letters_marks_and_digits,
                                               character) &&
           !CFCharacterSetIsLongCharacterMember(marks, character);
  }
}

bool HasWordCharacter(std::u32string_view text) {
  return std::any_of(text.begin(), text.end(), IsWordCharacter);
}

std::u32string_view Strip(std::u32string_view text) {
  while (!text.empty() && omni_common::IsUnicodeSpace(text.front()))
    text.remove_prefix(1);
  while (!text.empty() && omni_common::IsUnicodeSpace(text.back()))
    text.remove_suffix(1);
  return text;
}

std::u32string_view StripLineFeeds(std::u32string_view text) {
  const size_t begin = std::min(text.find_first_not_of(U'\n'), text.size());
  return text.substr(begin, text.find_last_not_of(U'\n') + 1 - begin);
}

enum class ScriptLabel { kHan, kLatin, kDigit };

struct ScriptRun {
  ScriptLabel label;
  std::u32string text;
};

// Runs of Han characters, Latin letters or digits; any other character joins
// the run before it, or the first run when it leads.
std::vector<ScriptRun> SplitScriptRuns(std::u32string_view text) {
  text = Strip(text);
  if (text.empty()) {
    return {};
  } else if (std::all_of(text.begin(), text.end(), [](char32_t character) {
               return IsHan(character) ||
                      omni_common::IsUnicodeSpace(character) ||
                      IsOneOf(character, kChinesePunctuation);
             })) {
    return {{ScriptLabel::kHan, std::u32string(text)}};
  } else {
  }
  std::vector<ScriptRun> runs;
  std::u32string leading_text;
  const auto add = [&](ScriptLabel label, char32_t character) {
    if (runs.empty() || runs.back().label != label) {
      runs.push_back({label, std::exchange(leading_text, {}) + character});
    } else {
      runs.back().text.push_back(character);
    }
  };
  for (size_t i = 0; i < text.size(); ++i) {
    const char32_t character = text[i];
    // The C or F of °C and °F stays with the number before it.
    const bool is_degree_unit =
        (character == 'C' || character == 'F') && i > 0 && text[i - 1] == U'°';
    if (IsHan(character)) {
      add(ScriptLabel::kHan, character);
    } else if (IsDecimalDigit(character) ||
               IsInRanges(character, kDigitSymbolRanges)) {
      add(ScriptLabel::kDigit, character);
    } else if (IsInRanges(character, kLatinRanges) && !is_degree_unit) {
      add(ScriptLabel::kLatin, character);
    } else if (!runs.empty()) {
      runs.back().text.push_back(character);
    } else {
      leading_text.push_back(character);
    }
  }
  if (!leading_text.empty()) {
    runs.push_back({ScriptLabel::kHan, leading_text});
  } else {
  }
  return runs;
}

// The end of the spoken token that starts at begin, an English word with its
// apostrophes or one other word character; begin when none does.
size_t SpokenTokenEnd(std::u32string_view text, size_t begin) {
  const auto skip_letters = [text](size_t position) {
    while (position < text.size() && IsAsciiLetter(text[position]))
      ++position;
    return position;
  };
  if (IsAsciiLetter(text[begin])) {
    size_t end = skip_letters(begin);
    while (end + 1 < text.size() && IsOneOf(text[end], U"'’") &&
           IsAsciiLetter(text[end + 1])) {
      end = skip_letters(end + 1);
    }
    return end;
  } else {
    return IsWordCharacter(text[begin]) ? begin + 1 : begin;
  }
}

double SpeechUnits(std::u32string_view text) {
  double units = 0.0;
  for (size_t begin = 0; begin < text.size();) {
    const size_t end = SpokenTokenEnd(text, begin);
    if (end == begin) {
    } else if (IsAsciiLetter(text[begin])) {
      units += kEnglishWordUnits;
    } else {
      units += 1.0;
    }
    begin = std::max(end, begin + 1);
  }
  return units;
}

// Where the spoken tokens of text start, a number with its points and commas
// being one.
std::vector<size_t> BreakableTokenStarts(std::u32string_view text) {
  std::vector<size_t> starts;
  for (size_t begin = 0; begin < text.size();) {
    size_t end = begin;
    while (end < text.size() &&
           (IsDecimalDigit(text[end]) ||
            (end > begin && IsOneOf(text[end], U".,，") &&
             end + 1 < text.size() && IsDecimalDigit(text[end + 1])))) {
      ++end;
    }
    end = end > begin ? end : SpokenTokenEnd(text, begin);
    if (end > begin) {
      starts.push_back(begin);
    } else {
    }
    begin = std::max(end, begin + 1);
  }
  return starts;
}

using TextSpan = std::pair<size_t, size_t>;

std::vector<TextSpan> FindQuotes(std::u32string_view text) {
  constexpr std::u32string_view kOpeningQuotes = U"“「『\"";
  constexpr std::u32string_view kClosingQuotes = U"”」』\"";
  std::vector<TextSpan> quotes;
  for (size_t begin = text.find_first_of(kOpeningQuotes);
       begin != std::u32string_view::npos;
       begin = text.find_first_of(kOpeningQuotes, begin)) {
    const size_t closing =
        text.find(kClosingQuotes[kOpeningQuotes.find(text[begin])], begin + 1);
    if (closing != std::u32string_view::npos) {
      quotes.emplace_back(begin, closing + 1);
      begin = closing + 1;
    } else {
      ++begin;
    }
  }
  return quotes;
}

bool IsInsideQuotes(size_t position, const std::vector<TextSpan> &quotes) {
  return std::any_of(quotes.begin(), quotes.end(),
                     [position](const TextSpan &quote) {
                       return quote.first < position && position < quote.second;
                     });
}

// Whether a semicolon or comma is a pause: a comma between digits is not.
bool IsSoftBreak(std::u32string_view text, size_t position) {
  const bool is_between_digits = position > 0 && position + 1 < text.size() &&
                                 IsDecimalDigit(text[position - 1]) &&
                                 IsDecimalDigit(text[position + 1]);
  return IsOneOf(text[position], U";；") ||
         (IsOneOf(text[position], U",，") && !is_between_digits);
}

// Appends text cut at the pauses nearest its midpoint, each part speakable
// on its own, until every part fits a sentence.
void SplitLongSentence(std::u32string_view text,
                       std::vector<std::u32string_view> &pieces) {
  const double total_units = SpeechUnits(text);
  const bool fits_sentence = Strip(text).size() <= kMaxSentenceCharacters;
  if (total_units <= kMaxSentenceUnits && fits_sentence) {
    pieces.push_back(text);
    return;
  } else {
  }
  const std::vector<TextSpan> quotes = FindQuotes(text);
  size_t cut = 0;
  double least_imbalance = 0.0;
  double units_before = 0.0;
  size_t clause_begin = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    if (IsSoftBreak(text, i) && !IsInsideQuotes(i + 1, quotes)) {
      units_before +=
          SpeechUnits(text.substr(clause_begin, i + 1 - clause_begin));
      clause_begin = i + 1;
      const double imbalance = std::abs(total_units - 2.0 * units_before);
      if (std::min(units_before, total_units - units_before) >=
              kMinSentenceUnits &&
          (cut == 0 || imbalance < least_imbalance)) {
        cut = i + 1;
        least_imbalance = imbalance;
      } else {
      }
    } else {
    }
  }
  if (cut == 0 && (total_units > 2.0 * kMaxSentenceUnits || !fits_sentence)) {
    const std::vector<size_t> token_starts = BreakableTokenStarts(text);
    cut = token_starts.size() < 2 ? 0 : token_starts[token_starts.size() / 2];
  } else {
  }
  if (cut == 0) {
    pieces.push_back(text);
  } else {
    SplitLongSentence(text.substr(0, cut), pieces);
    SplitLongSentence(text.substr(cut), pieces);
  }
}

// The next end of a sentence at or after begin, closing marks included: marks
// such as 。！？, or full stops before a space, a closing mark or the line's
// end. An empty span at the line's end when there is none.
TextSpan FindSentenceEnd(std::u32string_view line, size_t begin) {
  size_t end = begin;
  while (begin < line.size() && end == begin) {
    if (IsOneOf(line[begin], kSentenceEnds)) {
      end = line.find_first_not_of(kSentenceEnds, begin);
    } else if (line[begin] == '.') {
      const size_t dots_end =
          std::min(line.find_first_not_of(U'.', begin), line.size());
      if (dots_end == line.size() ||
          omni_common::IsUnicodeSpace(line[dots_end]) ||
          IsOneOf(line[dots_end], U"\"'”’)")) {
        end = dots_end;
      } else {
        begin = end = dots_end;
      }
    } else {
      begin = end = begin + 1;
    }
  }
  end = std::min(
      line.find_first_not_of(kClosingMarks, std::min(end, line.size())),
      line.size());
  return {begin, end};
}

// Whether the full stop text ends with belongs to a title such as Dr. or to a
// single letter.
bool EndsWithAbbreviation(std::u32string_view text) {
  text.remove_suffix(1);
  std::u32string word;
  while (!text.empty() && text.back() < 0x80 && IsWordCharacter(text.back())) {
    word.insert(word.begin(), text.back() | 0x20);
    text.remove_suffix(1);
  }
  return (word.size() == 1 && IsAsciiLetter(word[0])) ||
         std::find(kTitles.begin(), kTitles.end(), word) != kTitles.end();
}

// Appends the sentences of one line.
void SplitLine(std::u32string_view line, std::vector<std::string> &sentences) {
  const std::vector<TextSpan> quotes = FindQuotes(line);
  std::vector<std::u32string> parts;
  double previous_units = 0.0;
  size_t part_begin = 0;
  TextSpan sentence_end = {0, 0};
  do {
    sentence_end = FindSentenceEnd(line, sentence_end.second);
    const auto [mark_begin, part_end] = sentence_end;
    const std::u32string_view part =
        line.substr(part_begin, part_end - part_begin);
    const bool is_one_stop =
        part_end == mark_begin + 1 && line[mark_begin] == '.';
    if ((is_one_stop && EndsWithAbbreviation(part)) ||
        IsInsideQuotes(part_end, quotes) || !HasWordCharacter(part)) {
      continue;
    } else {
      part_begin = part_end;
    }
    std::vector<std::u32string_view> pieces;
    SplitLongSentence(part, pieces);
    for (const std::u32string_view piece : pieces) {
      const double units = SpeechUnits(piece);
      if (!parts.empty() &&
          std::min(previous_units, units) < kMinSentenceUnits &&
          previous_units + units <= kMaxSentenceUnits &&
          Strip(parts.back() + std::u32string(piece)).size() <=
              kMaxSentenceCharacters) {
        parts.back() += piece;
        previous_units += units;
      } else {
        parts.emplace_back(piece);
        previous_units = units;
      }
    }
  } while (sentence_end.first < line.size());
  for (const std::u32string &part : parts) {
    sentences.push_back(omni_common::ToUtf8(Strip(part)));
  }
}

std::u32string CollapseSpaces(std::u32string text) {
  text.erase(std::unique(text.begin(), text.end(),
                         [](char32_t left, char32_t right) {
                           return left == ' ' && right == ' ';
                         }),
             text.end());
  return text;
}

// Throws std::invalid_argument for text with kana or hangul.
void RequireSupportedScripts(std::u32string_view text) {
  if (std::any_of(text.begin(), text.end(), [](char32_t character) {
        return IsInRanges(character, kKanaAndHangulRanges);
      })) {
    throw std::invalid_argument("Japanese and Korean text is not supported");
  } else {
  }
}

struct LanguageSpan {
  TextLanguage language;
  std::u32string text;
};

// Chinese and English spans of mixed text; a digit run joins the neighbouring
// span it reads with.
std::vector<LanguageSpan> SplitLanguages(const std::u32string &text) {
  const std::vector<ScriptRun> runs = SplitScriptRuns(text);
  const auto script_language = [](const ScriptRun &run) {
    return run.label == ScriptLabel::kLatin ? TextLanguage::kEnglish
                                            : TextLanguage::kChinese;
  };
  std::vector<LanguageSpan> spans;
  for (size_t i = 0; i < runs.size(); ++i) {
    const ScriptRun &run = runs[i];
    TextLanguage language = script_language(run);
    if (run.label != ScriptLabel::kDigit || runs.size() == 1) {
    } else if (i == 0) {
      language = script_language(runs[1]);
    } else if (i + 1 == runs.size()) {
      language = spans.back().language;
    } else {
      const LanguageSpan &left = spans.back();
      const ScriptRun &right = runs[i + 1];
      const bool joins_left =
          !IsOneOf(left.text.back(), kSentencePunctuation) &&
          (IsOneOf(run.text.back(), U"。.") ||
           left.text.size() >= right.text.size());
      language = joins_left ? left.language : script_language(right);
    }
    if (!spans.empty() && spans.back().language == language) {
      spans.back().text += run.text;
    } else {
      spans.push_back({language, run.text});
    }
  }
  return spans;
}

// Every character but punctuation has an initial and a final, whichever
// pronunciation is predicted.
std::vector<int> CountPhones(const std::u32string &normalized_text) {
  std::vector<int> counts;
  for (const char32_t character : normalized_text) {
    counts.push_back(IsPhonePunctuation(character) ? 1 : 2);
  }
  return counts;
}

} // namespace

std::vector<std::string> SplitSentences(const std::string &text) {
  const std::u32string characters = omni_common::FromUtf8(text);
  const std::u32string_view stripped = Strip(characters);
  if (stripped.empty()) {
    throw std::invalid_argument("Text is empty");
  } else if (stripped.size() > kMaxRequestCharacters) {
    throw std::invalid_argument("Text is longer than " +
                                std::to_string(kMaxRequestCharacters) +
                                " characters");
  } else {
  }
  std::vector<std::string> sentences;
  for (size_t begin = 0; begin < stripped.size();) {
    const size_t end =
        std::min(stripped.find_first_of(kLineBreaks, begin), stripped.size());
    SplitLine(stripped.substr(begin, end - begin), sentences);
    begin = end + 1;
  }
  if (sentences.empty()) {
    throw std::invalid_argument("Text has nothing to speak");
  } else {
    return sentences;
  }
}

std::string PreparePromptText(const std::string &text) {
  const std::u32string characters = omni_common::FromUtf8(text);
  std::u32string prompt(StripLineFeeds(characters));
  if (prompt.empty()) {
    throw std::invalid_argument("Prompt text is empty");
  } else {
  }
  prompt.append(IsOneOf(prompt.back(), kClausePunctuation) ? 0 : 1, U'。');
  if (prompt.size() > kMaxTextCharacters) {
    throw std::invalid_argument("ref_text must be at most " +
                                std::to_string(kMaxTextCharacters) +
                                " characters with its closing punctuation");
  } else {
    RequireSupportedScripts(prompt);
    return omni_common::ToUtf8(prompt);
  }
}

std::string PrepareTargetText(const std::string &text, TextLanguage language) {
  const char32_t full_stop = language == TextLanguage::kEnglish ? U'.' : U'。';
  const std::u32string collapsed =
      CollapsePunctuation(omni_common::FromUtf8(text));
  const std::u32string_view lines = StripLineFeeds(collapsed);
  if (lines.empty()) {
    throw std::invalid_argument("Text is empty");
  } else {
  }
  std::u32string prepared;
  for (size_t begin = 0; begin < lines.size();) {
    const size_t end = std::min(lines.find(U'\n', begin), lines.size());
    const std::u32string_view line = lines.substr(begin, end - begin);
    begin = end + 1;
    if (HasWordCharacter(line)) {
      prepared.append(prepared.empty() ? U"" : U" ").append(line);
      prepared.append(IsOneOf(line.back(), kClausePunctuation) ? 0 : 1,
                      full_stop);
    } else {
    }
  }
  if (prepared.empty()) {
    throw std::invalid_argument("Text has nothing to speak");
  } else {
  }
  // Note (XXXXRT666): the model reads a very short opening clause badly
  // without a pause before it.
  const size_t first_clause_end = prepared.find_first_of(kClausePunctuation);
  if (first_clause_end != 0 &&
      Strip(std::u32string_view(prepared).substr(0, first_clause_end)).size() <
          kMinFirstClauseCharacters) {
    prepared.insert(prepared.begin(), full_stop);
  } else {
  }
  if (prepared.size() > kMaxTextCharacters) {
    throw std::invalid_argument("Text is longer than " +
                                std::to_string(kMaxTextCharacters) +
                                " characters; split it first");
  } else {
    RequireSupportedScripts(prepared);
    return omni_common::ToUtf8(prepared);
  }
}

TextFrontend::TextFrontend(const std::filesystem::path &frontend_directory,
                           const std::filesystem::path &text_data_directory,
                           const std::filesystem::path &g2pw_directory,
                           const std::filesystem::path &bert_directory,
                           mx::Dtype dtype)
    : dtype_(dtype) {
  // Note (XXXXRT666): the Chinese dictionaries take the longest, so they are
  // read beside the rest.
  auto segmenter_task = std::async(std::launch::async, [&] {
    return std::make_shared<const ChineseSegmenter>(text_data_directory);
  });
  auto dictionary_task = std::async(std::launch::async, [&] {
    return std::make_shared<const PinyinDictionary>(text_data_directory);
  });
  english_ = std::make_unique<const EnglishFrontend>(frontend_directory);
  bert_ = std::make_unique<const ChineseBert>(bert_directory, dtype);
  const std::shared_ptr<const PinyinDictionary> dictionary =
      dictionary_task.get();
  chinese_ = std::make_unique<const ChineseFrontend>(
      frontend_directory, segmenter_task.get(), dictionary,
      std::make_shared<const G2pwPredictor>(g2pw_directory, dictionary, dtype));
}

std::vector<PhoneSequence>
TextFrontend::Process(const std::vector<std::string> &texts,
                      TextLanguage language) const {
  // A Chinese span's normalized text, its phones predicted for all spans
  // together, or an English span's phones.
  struct SpanReading {
    std::u32string chinese_text;
    std::vector<std::string> english_phones;
  };
  const auto read_spans = [&](const std::u32string &text) {
    std::vector<SpanReading> readings;
    for (const LanguageSpan &span :
         language == TextLanguage::kEnglish
             ? std::vector<LanguageSpan>{{TextLanguage::kEnglish, text}}
             : SplitLanguages(text)) {
      if (span.language == TextLanguage::kChinese) {
        readings.push_back({chinese_->Normalize(span.text), {}});
      } else {
        std::vector<std::string> phones =
            english_->Phones(NormalizeEnglish(omni_common::ToUtf8(span.text)));
        if (phones.size() < kMinEnglishPhones) {
          phones.insert(phones.begin(), ",");
        } else {
        }
        readings.push_back({{}, std::move(phones)});
      }
    }
    return readings;
  };

  std::vector<std::vector<SpanReading>> sentences;
  std::vector<std::u32string> chinese_texts;
  std::vector<ChineseSpan> chinese_spans;
  for (const std::string &text : texts) {
    const std::u32string characters =
        CollapseSpaces(omni_common::FromUtf8(text));
    RequireSupportedScripts(characters);
    if (Strip(characters).empty()) {
      throw std::invalid_argument("Text is empty");
    } else {
    }
    std::vector<SpanReading> readings = read_spans(characters);
    size_t phone_count = 0;
    for (const SpanReading &reading : readings) {
      const std::vector<int> counts = CountPhones(reading.chinese_text);
      phone_count += std::accumulate(counts.begin(), counts.end(),
                                     reading.english_phones.size());
    }
    if (phone_count < kMinPhones) {
      readings = read_spans(U"." + characters);
    } else {
    }
    for (const SpanReading &reading : readings) {
      if (!reading.chinese_text.empty()) {
        chinese_texts.push_back(reading.chinese_text);
        chinese_spans.push_back(
            {reading.chinese_text, CountPhones(reading.chinese_text)});
      } else {
      }
    }
    sentences.push_back(std::move(readings));
  }

  std::vector<std::vector<std::string>> chinese_phones;
  std::vector<mx::array> chinese_features;
  if (!chinese_spans.empty()) {
    // Note (XXXXRT666): the GPU runs BERT while the predicted pinyin becomes
    // phones here.
    auto phones = chinese_->Phones(chinese_texts);
    chinese_features = bert_->PhoneFeatures(chinese_spans);
    mx::async_eval(chinese_features);
    chinese_phones = phones.get();
  } else {
  }
  std::vector<PhoneSequence> sequences;
  size_t chinese_index = 0;
  for (const std::vector<SpanReading> &readings : sentences) {
    std::vector<int> phone_ids;
    std::vector<mx::array> features;
    for (const SpanReading &reading : readings) {
      const bool is_chinese = !reading.chinese_text.empty();
      const std::vector<std::string> &phones =
          is_chinese ? chinese_phones[chinese_index] : reading.english_phones;
      for (const std::string &phone : phones) {
        phone_ids.push_back(SymbolId(phone));
      }
      if (is_chinese) {
        features.push_back(chinese_features[chinese_index]);
        ++chinese_index;
      } else {
        features.push_back(mx::zeros(
            {static_cast<int>(phones.size()), kBertFeatureSize}, dtype_));
      }
    }
    sequences.push_back({std::move(phone_ids), mx::concatenate(features, 0)});
    if (sequences.back().bert_features.shape(0) !=
        static_cast<int>(sequences.back().phone_ids.size())) {
      throw std::logic_error("a sentence's phones and BERT features differ in "
                             "number");
    } else {
    }
  }
  return sequences;
}

} // namespace gpt_sovits
