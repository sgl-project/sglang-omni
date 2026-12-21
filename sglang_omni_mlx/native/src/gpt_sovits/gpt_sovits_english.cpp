// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2013 Matthew Honnibal (averaged perceptron tagger).
// Copyright (c) 2016 Grant Jenks (word segmentation).
// Copyright (c) 2019 Kyubyong Park and Jongseok Kim (phoneme network).
#include "gpt_sovits/gpt_sovits_english.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <future>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "common/layers.h"
#include "common/text.h"
#include "gpt_sovits/gpt_sovits_symbols.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

using Json = nlohmann::json;

// A phone's position in kPhones.
using PhoneId = uint8_t;

// The phoneme network's output classes in order, then the marks words are
// split at.
constexpr std::string_view kPhones[] = {
    "<pad>", "<unk>", "<s>", "</s>", "AA0", "AA1", "AA2", "AE0", "AE1", "AE2",
    "AH0",   "AH1",   "AH2", "AO0",  "AO1", "AO2", "AW0", "AW1", "AW2", "AY0",
    "AY1",   "AY2",   "B",   "CH",   "D",   "DH",  "EH0", "EH1", "EH2", "ER0",
    "ER1",   "ER2",   "EY0", "EY1",  "EY2", "F",   "G",   "HH",  "IH0", "IH1",
    "IH2",   "IY0",   "IY1", "IY2",  "JH",  "K",   "L",   "M",   "N",   "NG",
    "OW0",   "OW1",   "OW2", "OY0",  "OY1", "OY2", "P",   "R",   "S",   "SH",
    "T",     "TH",    "UH0", "UH1",  "UH2", "UW",  "UW0", "UW1", "UW2", "V",
    "W",     "Y",     "Z",   "ZH",   "!",   "?",   ",",   ".",   "-",   "'"};
constexpr PhoneId kSentenceBeginPhone = 2;
constexpr PhoneId kSentenceEndPhone = 3;
// Anything else, such as a comment in a dictionary entry: not spoken.
constexpr PhoneId kUnspokenPhone = std::size(kPhones);

constexpr int kHiddenSize = 256;
constexpr int kGateSize = 3 * kHiddenSize;
constexpr int kMaxPredictedPhones = 20;
constexpr int kUnknownGrapheme = 1;
constexpr int kWordEndGrapheme = 2;
constexpr int kFirstLetterGrapheme = 3;

// Words of the corpus the unigram and bigram counts come from.
constexpr double kCorpusWords = 1024908267229.0;
// An unknown word of n letters gets this count over 10 to the n.
constexpr double kUnknownWordCount = 10.0;
constexpr size_t kMaxSegmentLetters = 24;
constexpr size_t kSegmentationChunkLetters = 250;
// The last words of a chunk are segmented again with the next one.
constexpr size_t kCarriedWords = 5;

// Words this short outside the dictionary are spelled out.
constexpr size_t kMaxSpelledWordLetters = 3;
constexpr size_t kMaxRepeatedMarks = 3;

PhoneId FindPhone(std::string_view name) {
  static const std::unordered_map<std::string_view, PhoneId> phones = [] {
    std::unordered_map<std::string_view, PhoneId> table;
    for (size_t phone = 0; phone < std::size(kPhones); ++phone) {
      table.emplace(kPhones[phone], static_cast<PhoneId>(phone));
    }
    return table;
  }();
  const auto found = phones.find(name);
  return found != phones.end() ? found->second : kUnspokenPhone;
}

bool IsLetter(char character) {
  return (character >= 'a' && character <= 'z') ||
         (character >= 'A' && character <= 'Z');
}

// Strings numbered in the order they are added, end to end in one buffer.
class StringIndex {
public:
  void Add(std::string_view text) {
    characters_.append(text);
    ends_.push_back(static_cast<uint32_t>(characters_.size()));
  }

  // Makes the added strings findable; of equal strings the last is found.
  void Build() {
    slots_.assign(std::bit_ceil(2 * ends_.size() + 1), 0);
    const size_t mask = slots_.size() - 1;
    for (uint32_t number = size(); number > 0; --number) {
      size_t slot = std::hash<std::string_view>()(Text(number - 1)) & mask;
      while (slots_[slot] != 0)
        slot = (slot + 1) & mask;
      slots_[slot] = number;
    }
  }

  std::optional<uint32_t> Find(std::string_view text) const {
    const size_t mask = slots_.size() - 1;
    for (size_t slot = std::hash<std::string_view>()(text) & mask;
         slots_[slot] != 0; slot = (slot + 1) & mask) {
      if (Text(slots_[slot] - 1) == text) {
        return slots_[slot] - 1;
      } else {
      }
    }
    return std::nullopt;
  }

  uint32_t size() const { return static_cast<uint32_t>(ends_.size()); }

private:
  std::string_view Text(uint32_t number) const {
    const uint32_t begin = number == 0 ? 0 : ends_[number - 1];
    return std::string_view(characters_).substr(begin, ends_[number] - begin);
  }

  std::string characters_;
  std::vector<uint32_t> ends_;
  // A string's number plus one, 0 for an empty slot.
  std::vector<uint32_t> slots_;
};

// Receives a JSON table's keys, strings and numbers; any other value is an
// error.
class TableReader : public nlohmann::json_sax<Json> {
public:
  void Read(const std::filesystem::path &path) {
    if (!Json::sax_parse(omni_common::ReadFile(path), this)) {
      throw std::runtime_error("cannot read the table " + path.string());
    } else {
    }
  }

  bool null() override { return false; }
  bool boolean(bool) override { return false; }
  bool number_integer(number_integer_t value) override {
    return number_float(static_cast<double>(value), "");
  }
  bool number_unsigned(number_unsigned_t value) override {
    return number_float(static_cast<double>(value), "");
  }
  bool number_float(number_float_t, const string_t &) override { return false; }
  bool binary(binary_t &) override { return false; }
  bool start_object(std::size_t) override { return true; }
  bool end_object() override { return true; }
  bool start_array(std::size_t) override { return true; }
  bool end_array() override { return true; }
  bool parse_error(std::size_t, const std::string &,
                   const nlohmann::detail::exception &) override {
    return false;
  }
};

// A dictionary of words and their phones.
class PronunciationTable : private TableReader {
public:
  explicit PronunciationTable(const std::filesystem::path &path) {
    Read(path);
    words_.Build();
  }

  std::optional<std::span<const PhoneId>> Find(std::string_view word) const {
    const std::optional<uint32_t> number = words_.Find(word);
    if (number.has_value()) {
      const uint32_t begin = *number == 0 ? 0 : phone_ends_[*number - 1];
      return std::span(phones_).subspan(begin, phone_ends_[*number] - begin);
    } else {
      return std::nullopt;
    }
  }

private:
  bool key(string_t &word) override {
    words_.Add(word);
    return true;
  }
  bool string(string_t &phone) override {
    phones_.push_back(FindPhone(phone));
    return true;
  }
  bool end_array() override {
    phone_ends_.push_back(static_cast<uint32_t>(phones_.size()));
    return true;
  }

  StringIndex words_;
  std::vector<uint32_t> phone_ends_;
  std::vector<PhoneId> phones_;
};

// Two readings of a word; the tagged one applies when the word's tag and
// part_of_speech agree as far as the shorter of them goes.
struct Homograph {
  std::vector<PhoneId> tagged_pronunciation;
  std::vector<PhoneId> other_pronunciation;
  std::string part_of_speech;
};

std::unordered_map<std::string, Homograph>
ReadHomographs(const std::filesystem::path &path) {
  const auto read_phones = [](const Json &names) {
    std::vector<PhoneId> phones;
    for (const Json &name : names) {
      phones.push_back(FindPhone(name.get_ref<const std::string &>()));
    }
    return phones;
  };
  const Json entries = omni_common::ReadJson(path);
  std::unordered_map<std::string, Homograph> homographs;
  for (const auto &[word, fields] : entries.items()) {
    homographs.emplace(
        word, Homograph{read_phones(fields.at("tagged_pronunciation")),
                        read_phones(fields.at("other_pronunciation")),
                        fields.at("part_of_speech").get<std::string>()});
  }
  return homographs;
}

// Greedy averaged-perceptron tagger producing Penn Treebank tags.
class PartOfSpeechTagger : private TableReader {
public:
  explicit PartOfSpeechTagger(const std::filesystem::path &path) {
    Read(path);
    features_.Build();
    words_.Build();
  }

  std::vector<std::string_view>
  Tag(const std::vector<std::string_view> &words) const {
    // Each word as its neighbours' features name it.
    std::vector<std::string> context = {"-START-", "-START2-"};
    for (const std::string_view word : words) {
      context.push_back(word.find('-') != std::string_view::npos &&
                                word[0] != '-'
                            ? "!HYPHEN"
                            : omni_common::AsciiLowercase(std::string(word)));
    }
    context.insert(context.end(), {"-END-", "-END2-"});
    const auto suffix = [](std::string_view word) {
      return word.substr(word.size() - std::min<size_t>(word.size(), 3));
    };

    std::vector<std::string_view> tags;
    std::string_view previous_tag = context[0];
    std::string_view second_previous_tag = context[1];
    for (size_t i = 0; i < words.size(); ++i) {
      const std::string_view word = words[i];
      const std::optional<uint32_t> known_word = words_.Find(word);
      if (known_word.has_value()) {
        tags.push_back(tags_[word_tags_[*known_word]]);
      } else {
        const std::string *const position = &context[i + 2];
        std::vector<double> scores(tags_.size());
        AddWeights({"bias"}, scores);
        AddWeights({"i suffix ", suffix(word)}, scores);
        AddWeights({"i pref1 ", word.substr(0, 1)}, scores);
        AddWeights({"i-1 tag ", previous_tag}, scores);
        AddWeights({"i-2 tag ", second_previous_tag}, scores);
        AddWeights({"i tag+i-2 tag ", previous_tag, " ", second_previous_tag},
                   scores);
        AddWeights({"i word ", position[0]}, scores);
        AddWeights({"i-1 tag+i word ", previous_tag, " ", position[0]}, scores);
        AddWeights({"i-1 word ", position[-1]}, scores);
        AddWeights({"i-1 suffix ", suffix(position[-1])}, scores);
        AddWeights({"i-2 word ", position[-2]}, scores);
        AddWeights({"i+1 word ", position[1]}, scores);
        AddWeights({"i+1 suffix ", suffix(position[1])}, scores);
        AddWeights({"i+2 word ", position[2]}, scores);
        // Of equal scores the tag last in alphabetical order wins.
        size_t best = 0;
        for (size_t tag = 1; tag < tags_.size(); ++tag) {
          if (std::pair(scores[tag], std::string_view(tags_[tag])) >
              std::pair(scores[best], std::string_view(tags_[best]))) {
            best = tag;
          } else {
          }
        }
        tags.push_back(tags_[best]);
      }
      second_previous_tag = std::exchange(previous_tag, tags.back());
    }
    return tags;
  }

private:
  struct TagWeight {
    uint8_t tag;
    double weight;
  };

  void AddWeights(std::initializer_list<std::string_view> feature_parts,
                  std::vector<double> &scores) const {
    std::string feature;
    for (const std::string_view part : feature_parts) {
      feature += part;
    }
    const std::optional<uint32_t> number = features_.Find(feature);
    if (number.has_value()) {
      const uint32_t begin = *number == 0 ? 0 : weight_ends_[*number - 1];
      for (uint32_t i = begin; i < weight_ends_[*number]; ++i) {
        scores[weights_[i].tag] += weights_[i].weight;
      }
    } else {
    }
  }

  uint8_t TagNumber(const std::string &name) {
    const auto [entry, is_new] =
        tag_numbers_.emplace(name, static_cast<uint8_t>(tags_.size()));
    if (is_new) {
      tags_.push_back(name);
    } else {
    }
    return entry->second;
  }

  // The file's object is {"feature_weights": {feature: {tag: weight}},
  // "tag_dictionary": {word: tag}, "tags": [tag]}.
  bool start_object(std::size_t) override {
    ++depth_;
    return true;
  }
  bool end_object() override {
    if (depth_ == 3) {
      weight_ends_.push_back(static_cast<uint32_t>(weights_.size()));
    } else {
    }
    --depth_;
    return true;
  }
  bool key(string_t &name) override {
    if (depth_ == 1) {
      is_in_feature_weights_ = name == "feature_weights";
    } else if (depth_ == 3) {
      weight_tag_ = TagNumber(name);
    } else if (is_in_feature_weights_) {
      features_.Add(name);
    } else {
      words_.Add(name);
    }
    return true;
  }
  bool string(string_t &tag) override {
    const uint8_t number = TagNumber(tag);
    if (depth_ == 2) {
      word_tags_.push_back(number);
    } else {
    }
    return true;
  }
  bool number_float(number_float_t weight, const string_t &) override {
    weights_.push_back({weight_tag_, weight});
    return true;
  }

  int depth_ = 0;
  bool is_in_feature_weights_ = false;
  uint8_t weight_tag_ = 0;
  std::vector<std::string> tags_;
  std::unordered_map<std::string, uint8_t> tag_numbers_;
  StringIndex features_;
  std::vector<uint32_t> weight_ends_;
  std::vector<TagWeight> weights_;
  // Words that always have the same tag.
  StringIndex words_;
  std::vector<uint8_t> word_tags_;
};

// How often each word or pair of words occurs in the corpus.
class WordCounts {
public:
  explicit WordCounts(const std::filesystem::path &path) {
    const std::string lines = omni_common::ReadFile(path);
    for (size_t begin = 0; begin < lines.size();) {
      const size_t tab = lines.find('\t', begin);
      const size_t end = std::min(lines.find('\n', begin), lines.size());
      uint64_t count = 0;
      if (tab >= end ||
          std::from_chars(&lines[tab + 1], lines.data() + end, count).ptr !=
              lines.data() + end) {
        throw std::runtime_error("cannot read the word counts " +
                                 path.string());
      } else {
      }
      words_.Add(std::string_view(lines).substr(begin, tab - begin));
      counts_.push_back(static_cast<double>(count));
      begin = end + 1;
    }
    words_.Build();
  }

  std::optional<double> Find(std::string_view words) const {
    const std::optional<uint32_t> number = words_.Find(words);
    return number.has_value() ? std::optional(counts_[*number]) : std::nullopt;
  }

private:
  StringIndex words_;
  std::vector<double> counts_;
};

// Splits run-together English words by unigram and bigram likelihood.
class WordSegmenter {
public:
  WordSegmenter(WordCounts unigram_counts, WordCounts bigram_counts)
      : unigram_counts_(std::move(unigram_counts)),
        bigram_counts_(std::move(bigram_counts)) {}

  // The most likely words the letters of a lowercase word spell.
  std::vector<std::string> Segment(std::string_view word) const {
    std::string letters;
    std::copy_if(word.begin(), word.end(), std::back_inserter(letters),
                 IsLetter);
    std::vector<std::string> words;
    std::string carried_letters;
    for (size_t begin = 0; begin < letters.size();
         begin += kSegmentationChunkLetters) {
      const std::vector<std::string> chunk_words = MostLikelyWords(
          carried_letters + letters.substr(begin, kSegmentationChunkLetters));
      const auto carried_begin =
          chunk_words.end() - std::min(chunk_words.size(), kCarriedWords);
      words.insert(words.end(), chunk_words.begin(), carried_begin);
      carried_letters =
          std::accumulate(carried_begin, chunk_words.end(), std::string());
    }
    const std::vector<std::string> last_words =
        MostLikelyWords(carried_letters);
    words.insert(words.end(), last_words.begin(), last_words.end());
    return words;
  }

private:
  // The best way to split the letters from some position on: the log
  // likelihood of its words and the length of its first.
  struct Split {
    double score = 0.0;
    size_t first_length = 0;
  };

  double LogLikelihood(std::string_view word, std::optional<double> word_count,
                       std::string_view previous_word,
                       std::optional<double> previous_count) const {
    if (previous_count.has_value()) {
      const std::optional<double> pair_count = bigram_counts_.Find(
          std::string(previous_word).append(" ").append(word));
      if (pair_count.has_value()) {
        return std::log10(*pair_count / kCorpusWords /
                          (*previous_count / kCorpusWords));
      } else {
      }
    } else {
    }
    return std::log10(word_count.has_value()
                          ? *word_count / kCorpusWords
                          : kUnknownWordCount /
                                (kCorpusWords * std::pow(10.0, word.size())));
  }

  std::vector<std::string> MostLikelyWords(std::string_view letters) const {
    constexpr size_t kLengths = kMaxSegmentLetters + 1;
    const size_t size = letters.size();
    // By position and length of the word that starts there; none for the
    // empty word before the first.
    std::vector<std::optional<double>> counts(size * kLengths);
    for (size_t begin = 0; begin < size; ++begin) {
      for (size_t length = 1;
           length <= std::min(size - begin, kMaxSegmentLetters); ++length) {
        counts[begin * kLengths + length] =
            unigram_counts_.Find(letters.substr(begin, length));
      }
    }
    // By position and length of the word before it, 0 at the start.
    std::vector<Split> splits((size + 1) * kLengths);
    for (size_t begin = size; begin-- > 0;) {
      const size_t min_previous_length = begin == 0 ? 0 : 1;
      for (size_t previous_length = min_previous_length;
           previous_length <= std::min(begin, kMaxSegmentLetters);
           ++previous_length) {
        const size_t previous_begin = begin - previous_length;
        const std::string_view previous_word =
            letters.substr(previous_begin, previous_length);
        const std::optional<double> previous_count =
            counts[previous_begin * kLengths + previous_length];
        Split best;
        for (size_t length = 1;
             length <= std::min(size - begin, kMaxSegmentLetters); ++length) {
          const double score =
              LogLikelihood(letters.substr(begin, length),
                            counts[begin * kLengths + length], previous_word,
                            previous_count) +
              splits[(begin + length) * kLengths + length].score;
          // Of equally likely splits the longest first word wins.
          if (length == 1 || score >= best.score) {
            best = {score, length};
          } else {
          }
        }
        splits[begin * kLengths + previous_length] = best;
      }
    }
    std::vector<std::string> words;
    size_t previous_length = 0;
    for (size_t begin = 0; begin < size; begin += previous_length) {
      previous_length = splits[begin * kLengths + previous_length].first_length;
      words.emplace_back(letters.substr(begin, previous_length));
    }
    return words;
  }

  WordCounts unigram_counts_;
  WordCounts bigram_counts_;
};

// GRU encoder-decoder that spells an unknown word as phones.
class PhonemePredictor {
public:
  explicit PhonemePredictor(const std::filesystem::path &path) {
    auto weights = mx::load_safetensors(path.string()).first;
    const auto values = [&weights](const std::string &name) {
      mx::array weight =
          mx::contiguous(weights.at(name), false, mx::Device::cpu);
      weight.eval();
      return std::vector<float>(weight.data<float>(),
                                weight.data<float>() + weight.size());
    };
    const auto columns = [&weights, &values](const std::string &name) {
      weights.insert_or_assign(
          name, mx::transpose(weights.at(name), mx::Device::cpu));
      return values(name);
    };
    encoder_ =
        Gru(values("grapheme_embedding.weight"),
            columns("encoder.weight_ih_l0"), values("encoder.bias_ih_l0"),
            columns("encoder.weight_hh_l0"), values("encoder.bias_hh_l0"));
    decoder_ = Gru(values("phoneme_embedding.weight"),
                   columns("decoder.weight_ih"), values("decoder.bias_ih"),
                   columns("decoder.weight_hh"), values("decoder.bias_hh"));
    classifier_columns_ = columns("classifier.weight");
    classifier_bias_ = values("classifier.bias");
  }

  std::vector<PhoneId> Predict(std::string_view lowercase_word) const {
    std::vector<float> hidden_state(kHiddenSize, 0.0f);
    for (const char character : lowercase_word) {
      encoder_.Step(IsLetter(character)
                        ? kFirstLetterGrapheme + (character - 'a')
                        : kUnknownGrapheme,
                    hidden_state);
    }
    encoder_.Step(kWordEndGrapheme, hidden_state);
    std::vector<PhoneId> phones;
    PhoneId phone = kSentenceBeginPhone;
    for (int step = 0; step < kMaxPredictedPhones; ++step) {
      decoder_.Step(phone, hidden_state);
      std::vector<float> logits = classifier_bias_;
      AddProduct(classifier_columns_, hidden_state, logits);
      phone = static_cast<PhoneId>(
          std::max_element(logits.begin(), logits.end()) - logits.begin());
      if (phone == kSentenceEndPhone) {
        break;
      } else {
        phones.push_back(phone);
      }
    }
    return phones;
  }

private:
  // Adds columns * factors to sums; columns hold one after another.
  static void AddProduct(std::span<const float> columns,
                         std::span<const float> factors,
                         std::span<float> sums) {
    for (size_t column = 0; column < factors.size(); ++column) {
      const float *const values = &columns[column * sums.size()];
      const float factor = factors[column];
      for (size_t row = 0; row < sums.size(); ++row) {
        sums[row] += factor * values[row];
      }
    }
  }

  class Gru {
  public:
    Gru() = default;
    Gru(std::span<const float> embeddings, std::span<const float> input_columns,
        std::span<const float> input_bias, std::vector<float> state_columns,
        std::vector<float> state_bias)
        : state_columns_(std::move(state_columns)),
          state_bias_(std::move(state_bias)) {
      const size_t token_count = embeddings.size() / kHiddenSize;
      for (size_t token = 0; token < token_count; ++token) {
        input_gates_.insert(input_gates_.end(), input_bias.begin(),
                            input_bias.end());
        AddProduct(input_columns,
                   embeddings.subspan(token * kHiddenSize, kHiddenSize),
                   std::span(input_gates_).last(kGateSize));
      }
    }

    void Step(int token, std::vector<float> &hidden_state) const {
      const float *const input = &input_gates_[token * kGateSize];
      std::vector<float> gates = state_bias_;
      AddProduct(state_columns_, hidden_state, gates);
      const auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
      for (int i = 0; i < kHiddenSize; ++i) {
        const float reset = sigmoid(input[i] + gates[i]);
        const int update_index = kHiddenSize + i;
        const float update = sigmoid(input[update_index] + gates[update_index]);
        const int candidate_index = 2 * kHiddenSize + i;
        const float candidate =
            std::tanh(input[candidate_index] + reset * gates[candidate_index]);
        hidden_state[i] =
            (1.0f - update) * candidate + update * hidden_state[i];
      }
    }

  private:
    // Each token's share of the reset, update and candidate gates,
    // [tokens, kGateSize].
    std::vector<float> input_gates_;
    std::vector<float> state_columns_;
    std::vector<float> state_bias_;
  };

  Gru encoder_;
  Gru decoder_;
  std::vector<float> classifier_columns_;
  std::vector<float> classifier_bias_;
};

size_t LettersEnd(std::string_view text, size_t begin) {
  while (begin < text.size() && IsLetter(text[begin]))
    ++begin;
  return begin;
}

// Where the word that starts with the letter at begin ends: a dotted name
// such as file.txt, else letters with apostrophes and dashes among them.
size_t WordEnd(std::string_view text, size_t begin) {
  const size_t letters_end = LettersEnd(text, begin);
  size_t name_end = begin;
  size_t part_end = letters_end;
  while (part_end + 1 < text.size() &&
         (text[part_end] == '.' || text[part_end] == '-') &&
         IsLetter(text[part_end + 1])) {
    const size_t next_end = LettersEnd(text, part_end + 1);
    const size_t part_length = next_end - part_end - 1;
    if (text[part_end] == '.' && part_length >= 2 && part_length <= 13) {
      name_end = next_end;
    } else {
    }
    part_end = next_end;
  }
  if (name_end > begin) {
    return name_end;
  } else {
  }
  size_t joined_end = letters_end;
  for (size_t i = letters_end;
       i < text.size() &&
       (IsLetter(text[i]) || text[i] == '\'' || text[i] == '-');
       ++i) {
    joined_end = IsLetter(text[i]) ? i + 1 : joined_end;
  }
  return joined_end;
}

// The words and punctuation marks of normalized text; dots with nothing but
// spaces between them are one mark.
std::vector<std::string_view> SplitWords(std::string_view text) {
  std::vector<std::string_view> words;
  for (size_t begin = text.find_first_not_of(' ');
       begin != std::string_view::npos;) {
    size_t end = begin + 1;
    if (IsLetter(text[begin])) {
      end = WordEnd(text, begin);
    } else if (text[begin] == '.') {
      for (size_t next = begin; next < text.size() && text[next] == '.';
           next = text.find_first_not_of(' ', end)) {
        end = next + 1;
      }
    } else {
    }
    words.push_back(text.substr(begin, end - begin));
    begin = text.find_first_not_of(' ', end);
  }
  return words;
}

// Whether every run of letters is a capital followed by lowercase letters.
bool IsTitleCase(std::string_view word) {
  bool is_after_letter = false;
  for (const char character : word) {
    const bool is_capital = character >= 'A' && character <= 'Z';
    if (IsLetter(character) && is_capital == is_after_letter) {
      return false;
    } else {
    }
    is_after_letter = IsLetter(character);
  }
  return true;
}

} // namespace

struct EnglishFrontend::Tables {
  PronunciationTable pronunciations;
  PronunciationTable name_pronunciations;
  std::unordered_map<std::string, Homograph> homographs;
  PartOfSpeechTagger tagger;
  WordSegmenter segmenter;
  PhonemePredictor predictor;

  // Appends a word's phones from the dictionaries, by spelling, by parts, or
  // predicted.
  void AppendPhones(std::string_view word, std::vector<PhoneId> &phones) const {
    const std::string lowercase_word =
        omni_common::AsciiLowercase(std::string(word));
    auto known_phones = pronunciations.Find(lowercase_word);
    if (!known_phones.has_value() && IsTitleCase(word)) {
      known_phones = name_pronunciations.Find(lowercase_word);
    } else {
    }
    if (known_phones.has_value() && word.size() > 1) {
      phones.insert(phones.end(), known_phones->begin(), known_phones->end());
    } else if (word.size() <= kMaxSpelledWordLetters) {
      for (const char character : lowercase_word) {
        AppendLetter(character, phones);
      }
    } else if (lowercase_word.ends_with("'s") &&
               std::all_of(lowercase_word.begin(), lowercase_word.end() - 2,
                           IsLetter)) {
      AppendPhones(lowercase_word.substr(0, word.size() - 2), phones);
      const std::string_view last_phone =
          phones.empty() || phones.back() == kUnspokenPhone
              ? std::string_view()
              : kPhones[phones.back()];
      const auto is_one_of =
          [&](std::initializer_list<std::string_view> names) {
            return std::find(names.begin(), names.end(), last_phone) !=
                   names.end();
          };
      if (is_one_of({"P", "T", "K", "F", "TH", "HH"})) {
        phones.push_back(FindPhone("S"));
      } else if (is_one_of({"S", "Z", "SH", "ZH", "CH", "JH"})) {
        phones.insert(phones.end(), {FindPhone("AH0"), FindPhone("Z")});
      } else {
        phones.push_back(FindPhone("Z"));
      }
    } else {
      const std::vector<std::string> parts = segmenter.Segment(lowercase_word);
      if (parts.size() == 1) {
        const std::vector<PhoneId> predicted =
            predictor.Predict(lowercase_word);
        phones.insert(phones.end(), predicted.begin(), predicted.end());
      } else {
        for (const std::string &part : parts) {
          AppendPhones(part, phones);
        }
      }
    }
  }

  // Appends the name of a lowercase letter, or a mark itself.
  void AppendLetter(char character, std::vector<PhoneId> &phones) const {
    const std::string_view letter(&character, 1);
    if (character == 'a') {
      phones.push_back(FindPhone("EY1"));
    } else if (IsLetter(character)) {
      const auto name = pronunciations.Find(letter).value();
      phones.insert(phones.end(), name.begin(), name.end());
    } else {
      phones.push_back(FindPhone(letter));
    }
  }
};

EnglishFrontend::EnglishFrontend(
    const std::filesystem::path &frontend_directory) {
  // The large files are parsed side by side.
  const auto read_counts = [&](const char *name) {
    return std::async(std::launch::async, [path = frontend_directory / name] {
      return WordCounts(path);
    });
  };
  auto unigram_counts = read_counts("english_word_unigrams.txt");
  auto bigram_counts = read_counts("english_word_bigrams.txt");
  auto tagger = std::async(std::launch::async, [&] {
    return PartOfSpeechTagger(frontend_directory /
                              "english_part_of_speech_tagger.json");
  });
  auto pronunciations = std::async(std::launch::async, [&] {
    return PronunciationTable(frontend_directory / "english_cmudict.json");
  });
  PronunciationTable name_pronunciations(frontend_directory /
                                         "english_names.json");
  auto homographs =
      ReadHomographs(frontend_directory / "english_homographs.json");
  PhonemePredictor predictor(frontend_directory /
                             "english_phoneme_predictor.safetensors");
  tables_ = std::unique_ptr<const Tables>(new Tables{
      .pronunciations = pronunciations.get(),
      .name_pronunciations = std::move(name_pronunciations),
      .homographs = std::move(homographs),
      .tagger = tagger.get(),
      .segmenter = WordSegmenter(unigram_counts.get(), bigram_counts.get()),
      .predictor = std::move(predictor)});
}

EnglishFrontend::~EnglishFrontend() = default;

std::vector<std::string>
EnglishFrontend::Phones(const std::string &normalized_text) const {
  // A mark repeated more than three times counts as three.
  std::string text;
  for (const char character : normalized_text) {
    if (IsLetter(character) ||
        !text.ends_with(std::string(kMaxRepeatedMarks, character))) {
      text.push_back(character);
    } else {
    }
  }
  const std::vector<std::string_view> words = SplitWords(text);
  std::vector<const Homograph *> word_homographs;
  for (const std::string_view word : words) {
    const auto found = tables_->homographs.find(
        omni_common::AsciiLowercase(std::string(word)));
    word_homographs.push_back(
        found != tables_->homographs.end() ? &found->second : nullptr);
  }
  // Only homographs need tags.
  const bool has_homograph =
      std::any_of(word_homographs.begin(), word_homographs.end(),
                  [](const Homograph *homograph) { return homograph; });
  const std::vector<std::string_view> tags =
      has_homograph ? tables_->tagger.Tag(words)
                    : std::vector<std::string_view>(words.size());

  std::vector<PhoneId> phones;
  for (size_t i = 0; i < words.size(); ++i) {
    const std::string_view word = words[i];
    if (!IsLetter(word[0])) {
      phones.push_back(FindPhone(word));
    } else if (word == "a") {
      const auto article = tables_->pronunciations.Find(word).value();
      phones.insert(phones.end(), article.begin(), article.end());
    } else if (word.size() == 1) {
      tables_->AppendLetter(word[0] | 0x20, phones);
    } else if (word_homographs[i] != nullptr) {
      const Homograph &homograph = *word_homographs[i];
      const size_t shared_length =
          std::min(tags[i].size(), homograph.part_of_speech.size());
      const std::vector<PhoneId> &pronunciation =
          tags[i].substr(0, shared_length) ==
                  std::string_view(homograph.part_of_speech)
                      .substr(0, shared_length)
              ? homograph.tagged_pronunciation
              : homograph.other_pronunciation;
      phones.insert(phones.end(), pronunciation.begin(), pronunciation.end());
    } else {
      tables_->AppendPhones(word, phones);
    }
  }

  // The symbols the models know, apostrophes read as pauses.
  static const std::vector<std::string> symbols = [] {
    std::vector<std::string> names(std::begin(kPhones), std::end(kPhones));
    for (std::string &name : names) {
      if (name == "<unk>") {
        name = "UNK";
      } else if (name == "'") {
        name = "-";
      } else if (SymbolId(name) == SymbolId("UNK")) {
        name.clear();
      } else {
      }
    }
    names.emplace_back();
    return names;
  }();
  std::vector<std::string> phone_symbols;
  for (const PhoneId phone : phones) {
    if (!symbols[phone].empty()) {
      phone_symbols.push_back(symbols[phone]);
    } else {
    }
  }
  return phone_symbols;
}

} // namespace gpt_sovits
