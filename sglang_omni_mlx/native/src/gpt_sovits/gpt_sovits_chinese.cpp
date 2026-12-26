// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_chinese.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#include "common/layers.h"
#include "common/text.h"
#include "gpt_sovits/gpt_sovits_symbols.h"
#include "nlohmann/json.hpp"

namespace gpt_sovits {

namespace {

// Words ending in 儿 that always merge it into the syllable before it.
bool IsErhuaWord(std::u32string_view word) {
  static const std::unordered_set<std::u32string_view> words = {
      U"小院儿", U"胡同儿",   U"范儿",   U"老汉儿",
      U"撒欢儿", U"寻老礼儿", U"妥妥儿", U"媳妇儿"};
  return words.contains(word);
}

// Words whose 儿 is a syllable of its own.
bool IsSeparateErWord(std::u32string_view word) {
  static const std::unordered_set<std::u32string_view> words = {
      U"虐儿",   U"为儿",   U"护儿",   U"瞒儿",   U"救儿",   U"替儿",
      U"有儿",   U"一儿",   U"我儿",   U"俺儿",   U"妻儿",   U"拐儿",
      U"聋儿",   U"乞儿",   U"患儿",   U"幼儿",   U"孤儿",   U"婴儿",
      U"婴幼儿", U"连体儿", U"脑瘫儿", U"流浪儿", U"体弱儿", U"混血儿",
      U"蜜雪儿", U"舫儿",   U"祖儿",   U"美儿",   U"应采儿", U"可儿",
      U"侄儿",   U"孙儿",   U"侄孙儿", U"女儿",   U"男儿",   U"红孩儿",
      U"花儿",   U"虫儿",   U"马儿",   U"鸟儿",   U"猪儿",   U"猫儿",
      U"狗儿",   U"少儿"};
  return words.contains(word);
}

// The phone punctuation a mark pauses like, or the character itself.
char32_t PhonePunctuation(char32_t character) {
  switch (character) {
  case U'：':
  case U'；':
  case U'，':
  case U'·':
  case U'、':
    return U',';
  case U'。':
  case U'$':
    return U'.';
  case U'！':
    return U'!';
  case U'？':
    return U'?';
  case U'~':
  case U'～':
    return U'…';
  default:
    return character;
  }
}

// Gives a word-final 儿 the tone of the syllable before it.
void MergeErhua(const std::u32string &word, const std::string &part_of_speech,
                std::vector<std::string> &finals) {
  std::string &er = finals.back();
  if (er == "er1") {
    er = "er2";
  } else {
  }
  const bool is_merged =
      IsErhuaWord(word) || (!IsSeparateErWord(word) && part_of_speech != "a" &&
                            part_of_speech != "j" && part_of_speech != "nr");
  if (is_merged && word.size() > 1 && (er == "er2" || er == "er5") &&
      !IsSeparateErWord(std::u32string_view(word).substr(word.size() - 2))) {
    er.back() = finals[finals.size() - 2].back();
  } else {
  }
}

} // namespace

ChineseFrontend::ChineseFrontend(
    const std::filesystem::path &frontend_directory,
    std::shared_ptr<const ChineseSegmenter> segmenter,
    std::shared_ptr<const PinyinDictionary> dictionary,
    std::shared_ptr<const G2pwPredictor> g2pw)
    : segmenter_(std::move(segmenter)), dictionary_(std::move(dictionary)),
      g2pw_(std::move(g2pw)) {
  const nlohmann::json syllables = omni_common::ReadJson(
      frontend_directory / "chinese_pinyin_to_phones.json");
  for (const auto &[syllable, phones] : syllables.items()) {
    phones_by_syllable_[syllable] = {phones.at(0).get<std::string>(),
                                     phones.at(1).get<std::string>()};
  }
  const nlohmann::json words = omni_common::ReadJson(
      frontend_directory / "chinese_polyphonic_words.json");
  polyphonic_words_.reserve(words.size());
  for (const auto &[word, pinyins] : words.items()) {
    std::u32string characters = omni_common::FromUtf8(word);
    std::vector<std::string> syllables =
        pinyins.get<std::vector<std::string>>();
    if (syllables.size() != characters.size()) {
      throw std::runtime_error("chinese_polyphonic_words.json reads " + word +
                               " with " + std::to_string(syllables.size()) +
                               " syllables");
    } else {
      polyphonic_words_.emplace(std::move(characters), std::move(syllables));
    }
  }
}

std::u32string ChineseFrontend::Normalize(const std::u32string &text) const {
  std::u32string normalized;
  for (const std::u32string &sentence :
       NormalizeChineseSentences(text, *dictionary_)) {
    for (size_t i = 0; i < sentence.size(); ++i) {
      if (sentence.compare(i, 3, U"...") == 0) {
        normalized.push_back(U'…');
        i += 2;
        continue;
      } else {
      }
      // Two interjections whose pinyin has no vowel are read as characters
      // that sound alike.
      const char32_t character = sentence[i] == U'嗯' ? U'恩'
                                 : sentence[i] == U'呣'
                                     ? U'母'
                                     : PhonePunctuation(sentence[i]);
      if ((character >= U'一' && character <= U'龥') ||
          IsPhonePunctuation(character)) {
        normalized.push_back(character);
      } else {
      }
    }
  }
  // Note (XXXXRT666): repeated punctuation makes synthesis leak reference
  // audio into the output.
  return CollapsePunctuation(normalized);
}

std::future<std::vector<std::vector<std::string>>> ChineseFrontend::Phones(
    const std::vector<std::u32string> &normalized_texts) const {
  // Words and tone changes never cross a punctuation mark.
  std::vector<std::u32string> segments;
  std::vector<size_t> text_indices;
  for (size_t index = 0; index < normalized_texts.size(); ++index) {
    const std::u32string &text = normalized_texts[index];
    size_t begin = 0;
    for (size_t i = 0; i < text.size(); ++i) {
      if (IsPhonePunctuation(text[i]) || i + 1 == text.size()) {
        segments.push_back(text.substr(begin, i + 1 - begin));
        text_indices.push_back(index);
        begin = i + 1;
      } else {
      }
    }
  }
  auto prediction = g2pw_->Predict(segments);
  return std::async(
      std::launch::deferred, [this, segments = std::move(segments),
                              text_indices = std::move(text_indices),
                              prediction = std::move(prediction),
                              text_count = normalized_texts.size()]() mutable {
        const std::vector<std::vector<std::optional<std::string>>> pinyins =
            prediction.get();
        std::vector<std::vector<std::string>> phones(text_count);
        for (size_t i = 0; i < segments.size(); ++i) {
          AppendSegmentPhones(segments[i], pinyins[i], phones[text_indices[i]]);
        }
        return phones;
      });
}

void ChineseFrontend::AppendSegmentPhones(
    const std::u32string &segment,
    const std::vector<std::optional<std::string>> &predicted_pinyins,
    std::vector<std::string> &phones) const {
  auto predicted = predicted_pinyins.begin();
  for (const auto &[word, part_of_speech] :
       MergeForToneSandhi(segmenter_->CutTagged(segment), *dictionary_)) {
    std::vector<std::optional<std::string>> pinyins(predicted,
                                                    predicted + word.size());
    predicted += word.size();
    if (const auto reading = polyphonic_words_.find(word);
        reading != polyphonic_words_.end()) {
      pinyins.assign(reading->second.begin(), reading->second.end());
    } else {
      for (size_t i = 0; i < word.size(); ++i) {
        if (const auto character_reading =
                polyphonic_words_.find(word.substr(i, 1));
            character_reading != polyphonic_words_.end()) {
          pinyins[i] = character_reading->second[0];
        } else {
        }
      }
    }
    std::vector<std::string> initials;
    std::vector<std::string> finals;
    for (size_t i = 0; i < word.size(); ++i) {
      const std::string pinyin = pinyins[i].value_or("");
      const bool is_punctuation = IsPhonePunctuation(word[i]);
      initials.push_back(is_punctuation ? "" : SyllableInitial(pinyin));
      finals.push_back(is_punctuation ? pinyin : SyllableFinal(pinyin));
      if (finals.back().empty()) {
        std::string message = "no pinyin for the character ";
        omni_common::AppendUtf8(word[i], message);
        throw std::invalid_argument(message);
      } else {
      }
    }
    finals =
        ApplyToneSandhi(word, part_of_speech, std::move(finals), *segmenter_);
    if (word.back() == U'儿') {
      MergeErhua(word, part_of_speech, finals);
    } else {
    }
    for (size_t i = 0; i < word.size(); ++i) {
      if (IsPhonePunctuation(word[i])) {
        phones.push_back(finals[i]);
      } else {
        const auto [initial_phone, final_phone] =
            SyllablePhones(initials[i], finals[i]);
        phones.push_back(initial_phone);
        phones.push_back(final_phone);
      }
    }
  }
}

std::pair<std::string, std::string>
ChineseFrontend::SyllablePhones(const std::string &initial,
                                const std::string &final) const {
  // Final spellings after an initial, and whole syllables and leading vowels
  // without one.
  static const std::unordered_map<std::string_view, std::string_view>
      abbreviated_finals = {{"uei", "ui"}, {"iou", "iu"}, {"uen", "un"}};
  static const std::unordered_map<std::string_view, std::string_view>
      zero_initial_syllables = {
          {"ing", "ying"}, {"i", "yi"}, {"in", "yin"}, {"u", "wu"}};
  static const std::unordered_map<char, std::string_view>
      zero_initial_prefixes = {{'v', "yu"}, {'i', "y"}, {'u', "w"}};
  const char tone = final.back();
  std::string syllable = final.substr(0, final.size() - 1);
  if (!initial.empty()) {
    const auto abbreviated = abbreviated_finals.find(syllable);
    syllable = initial + (abbreviated != abbreviated_finals.end()
                              ? std::string(abbreviated->second)
                              : syllable);
  } else if (const auto whole = zero_initial_syllables.find(syllable);
             whole != zero_initial_syllables.end()) {
    syllable = whole->second;
  } else if (const auto prefix = zero_initial_prefixes.find(syllable[0]);
             prefix != zero_initial_prefixes.end()) {
    syllable = std::string(prefix->second) + syllable.substr(1);
  } else {
  }
  const auto phones = phones_by_syllable_.find(syllable);
  if (tone < '1' || tone > '5' || phones == phones_by_syllable_.end()) {
    throw std::invalid_argument("unsupported pinyin " + initial + final);
  } else {
    return {phones->second.first, phones->second.second + tone};
  }
}

} // namespace gpt_sovits
