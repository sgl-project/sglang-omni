// SPDX-License-Identifier: Apache-2.0
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "common/text.h"
#include "gpt_sovits/gpt_sovits_bert.h"
#include "gpt_sovits/gpt_sovits_symbols.h"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

// Characters of the two tables that the dictionary reads better: tone sandhi
// and fixed words decide them, not the sentence.
constexpr std::u32string_view kDictionaryPolyphonic =
    U"一不和咋嗲剖差攢倒難奔勁拗肖瘙誒泊听噢";
constexpr std::u32string_view kDictionaryMonophonic = U"似攢";

struct CharacterReading {
  char32_t character;
  // Bopomofo with a tone digit.
  std::string bopomofo;
};

// Lines of a character, a tab and one of its readings.
std::vector<CharacterReading>
ReadCharacterTable(const std::filesystem::path &path) {
  std::vector<CharacterReading> readings;
  std::istringstream lines(omni_common::ReadFile(path));
  std::string line;
  while (std::getline(lines, line)) {
    const size_t tab = line.find('\t');
    const std::vector<uint32_t> character =
        omni_common::CodePoints(line.substr(0, tab));
    if (tab == std::string::npos || character.size() != 1 ||
        line.size() < tab + 3 || line.back() < '1' || line.back() > '5') {
      throw std::runtime_error("unexpected line in " + path.string() + ": " +
                               line);
    } else {
      readings.push_back({character.front(), line.substr(tab + 1)});
    }
  }
  return readings;
}

std::optional<std::string> PinyinOf(const std::string &bopomofo,
                                    const nlohmann::json &syllables) {
  const auto found = syllables.find(bopomofo.substr(0, bopomofo.size() - 1));
  if (found == syllables.end() || found->get<std::string>().empty()) {
    return std::nullopt;
  } else {
    return found->get<std::string>() + bopomofo.back();
  }
}

} // namespace

// The character tables and the polyphone head on the encoder's states.
struct G2pwPredictor::Tables {
  // Rows of the head's character embeddings, for the characters left to it.
  std::unordered_map<char32_t, int> polyphonic_ids;
  std::unordered_map<char32_t, std::optional<std::string>> monophonic_pinyin;
  std::vector<std::optional<std::string>> label_pinyin;
  // [characters, labels], the labels each character can take.
  mx::array candidate_labels;
  omni_common::Checkpoint head;
  int part_of_speech_count = 0;

  // The label of each character from its hidden state [characters, width].
  mx::array Labels(const mx::array &states,
                   const mx::array &character_ids) const {
    const mx::array part_of_speech =
        mx::argmax(head.Linear(states, "pos_classifier"), -1);
    const mx::array affinity = mx::add(
        mx::add(head.Weight("descriptor_bias.weight"),
                head.Embed(character_ids, "char_descriptor")),
        head.Embed(
            mx::add(mx::multiply(character_ids,
                                 mx::array(part_of_speech_count, mx::int32)),
                    mx::astype(part_of_speech, mx::int32)),
            "second_order_descriptor"));
    // The classifier's softmax times the affinity's sigmoid, as logarithms in
    // float32, which keep unlikely candidates apart.
    const mx::array scores = mx::subtract(
        mx::astype(head.Linear(states, "classifier"), mx::float32),
        mx::logaddexp(mx::array(0.0f),
                      mx::negative(mx::astype(affinity, mx::float32))));
    return mx::argmax(
        mx::where(mx::take(candidate_labels, character_ids, 0), scores,
                  mx::array(-std::numeric_limits<float>::infinity())),
        -1);
  }
};

G2pwPredictor::G2pwPredictor(const std::filesystem::path &directory,
                             std::shared_ptr<const PinyinDictionary> dictionary,
                             mx::Dtype dtype)
    : dictionary_(std::move(dictionary)), vocabulary_(directory) {
  const omni_common::WeightMap weights =
      omni_common::LoadSafetensors(directory);
  const nlohmann::json config =
      omni_common::ReadJson(directory / "config.json");
  encoder_ =
      std::make_unique<const BertEncoder>(weights, config, "bert.", dtype);
  omni_common::WeightMap head_weights;
  for (const auto &[name, array] : weights) {
    if (!name.starts_with("bert.")) {
      head_weights.emplace(name, mx::astype(array, dtype));
    } else {
    }
  }

  const std::vector<CharacterReading> polyphonic =
      ReadCharacterTable(directory / "POLYPHONIC_CHARS.txt");
  // Characters and labels are numbered in code point order.
  std::map<char32_t, int> character_ids;
  std::map<std::string, int> label_ids;
  for (const CharacterReading &reading : polyphonic) {
    character_ids.emplace(reading.character, 0);
    label_ids.emplace(reading.bopomofo, 0);
  }
  const int character_count = config.at("num_characters").get<int>();
  const int label_count = config.at("num_pronunciation_labels").get<int>();
  if (static_cast<int>(character_ids.size()) != character_count ||
      static_cast<int>(label_ids.size()) != label_count) {
    throw std::runtime_error(
        "POLYPHONIC_CHARS.txt does not match the G2PW model's config.json");
  } else {
  }
  const nlohmann::json syllables =
      omni_common::ReadJson(directory / "bopomofo_to_pinyin_wo_tune_dict.json");
  std::unordered_map<char32_t, int> polyphonic_ids;
  for (int id = 0; auto &[character, character_id] : character_ids) {
    character_id = id++;
    if (kDictionaryPolyphonic.find(character) == std::u32string_view::npos) {
      polyphonic_ids.emplace(character, character_id);
    } else {
    }
  }
  std::vector<std::optional<std::string>> label_pinyin;
  for (auto &[label, label_id] : label_ids) {
    label_id = static_cast<int>(label_pinyin.size());
    label_pinyin.push_back(PinyinOf(label, syllables));
  }
  std::vector<uint8_t> candidates(
      static_cast<size_t>(character_count) * label_count, 0);
  for (const CharacterReading &reading : polyphonic) {
    candidates[static_cast<size_t>(character_ids.at(reading.character)) *
                   label_count +
               label_ids.at(reading.bopomofo)] = 1;
  }
  std::unordered_map<char32_t, std::optional<std::string>> monophonic_pinyin;
  for (const CharacterReading &reading :
       ReadCharacterTable(directory / "MONOPHONIC_CHARS.txt")) {
    if (kDictionaryMonophonic.find(reading.character) ==
        std::u32string_view::npos) {
      monophonic_pinyin.insert_or_assign(reading.character,
                                         PinyinOf(reading.bopomofo, syllables));
    } else {
    }
  }
  tables_ = std::make_unique<const Tables>(Tables{
      .polyphonic_ids = std::move(polyphonic_ids),
      .monophonic_pinyin = std::move(monophonic_pinyin),
      .label_pinyin = std::move(label_pinyin),
      .candidate_labels = mx::array(candidates.data(),
                                    {character_count, label_count}, mx::bool_),
      .head = omni_common::Checkpoint(std::move(head_weights), config),
      .part_of_speech_count = config.at("num_part_of_speech_tags").get<int>()});
}

G2pwPredictor::~G2pwPredictor() = default;

std::future<std::vector<std::vector<std::optional<std::string>>>>
G2pwPredictor::Predict(const std::vector<std::u32string> &sentences) const {
  std::vector<std::vector<std::optional<std::string>>> pinyin;
  pinyin.reserve(sentences.size());
  // The characters left to the model: where their pinyin goes, their position
  // among the tokens of every row, and their row of the head's embeddings.
  std::vector<std::optional<std::string> *> undecided;
  std::vector<int> token_positions, character_ids;
  std::vector<std::vector<int>> rows;
  int token_count = 0;
  for (const std::u32string &sentence : sentences) {
    const std::u32string traditional = dictionary_->Traditional(sentence);
    if (traditional.size() != sentence.size()) {
      throw std::runtime_error(
          "the traditional form of a sentence has another length");
    } else {
    }
    std::vector<std::optional<std::string>> &sentence_pinyin =
        pinyin.emplace_back(sentence.size());
    std::vector<std::u32string> syllables;
    const size_t earlier_undecided = undecided.size();
    for (size_t index = 0; index < traditional.size(); ++index) {
      const char32_t character = traditional[index];
      const auto polyphonic = tables_->polyphonic_ids.find(character);
      const auto monophonic = tables_->monophonic_pinyin.find(character);
      if (polyphonic != tables_->polyphonic_ids.end()) {
        undecided.push_back(&sentence_pinyin[index]);
        // Position 0 is [CLS].
        token_positions.push_back(token_count + static_cast<int>(index) + 1);
        character_ids.push_back(polyphonic->second);
      } else if (monophonic != tables_->monophonic_pinyin.end()) {
        sentence_pinyin[index] = monophonic->second;
      } else if (IsPhonePunctuation(character)) {
        omni_common::AppendUtf8(character, sentence_pinyin[index].emplace());
      } else {
        if (syllables.empty()) {
          syllables = dictionary_->CharacterSyllables(sentence);
        } else {
        }
        sentence_pinyin[index] = omni_common::ToUtf8(syllables.at(index));
      }
    }
    if (undecided.size() > earlier_undecided) {
      rows.push_back(vocabulary_.Encode(traditional));
      token_count += static_cast<int>(rows.back().size());
    } else {
    }
  }

  std::optional<mx::array> labels;
  if (!undecided.empty()) {
    const int count = static_cast<int>(undecided.size());
    labels = mx::astype(
        tables_->Labels(mx::take(mx::concatenate(encoder_->Encode(rows), 0),
                                 mx::array(token_positions.data(), {count}), 0),
                        mx::array(character_ids.data(), {count})),
        mx::int32);
    mx::async_eval(labels.value());
  } else {
  }
  // The pointers into pinyin stay valid when it moves.
  return std::async(
      std::launch::deferred, [this, labels, pinyin = std::move(pinyin),
                              undecided = std::move(undecided)]() mutable {
        if (labels.has_value()) {
          labels->eval();
          for (size_t index = 0; index < undecided.size(); ++index) {
            *undecided[index] =
                tables_->label_pinyin[labels->data<int>()[index]];
          }
        } else {
        }
        return std::move(pinyin);
      });
}

} // namespace gpt_sovits
