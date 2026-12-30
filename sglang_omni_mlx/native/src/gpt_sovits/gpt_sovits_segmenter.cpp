// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_segmenter.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "gpt_sovits/gpt_sovits_text_data.h"

namespace gpt_sovits {

namespace {

// What jieba takes for the log probability of a character its models have not
// seen in a state.
constexpr double kUnseenLogProbability = -3.14e100;
constexpr double kUnreachable = -std::numeric_limits<double>::infinity();
constexpr const char *kUnknownTag = "x";

// The characters the hidden Markov models read.
bool IsModelCharacter(char32_t character) {
  return character >= 0x4E00 && character <= 0x9FD5;
}

// Characters the dictionary is searched for; any other stands alone.
// Note (XXXXRT666): jieba counts the full stop among them, so single
// characters before one are cut and tagged by the models.
bool IsDictionaryCharacter(char32_t character) {
  return IsModelCharacter(character) || character == U'.';
}

struct WordSpan {
  size_t begin;
  size_t length;
};

// The words of characters labelled B, M, E or S: the beginning, middle or end
// of a word, or a word of one character.
std::vector<WordSpan> WordSpans(std::string_view positions) {
  std::vector<WordSpan> spans;
  size_t begin = 0;
  size_t next = 0;
  for (size_t i = 0; i < positions.size(); ++i) {
    if (positions[i] == 'B') {
      begin = i;
    } else if (positions[i] == 'E') {
      spans.push_back({begin, i + 1 - begin});
      next = i + 1;
    } else if (positions[i] == 'S') {
      spans.push_back({i, 1});
      next = i + 1;
    } else {
    }
  }
  if (next < positions.size()) {
    spans.push_back({next, positions.size() - next});
  } else {
  }
  return spans;
}

// The model that cuts unknown characters into words without tags. States are
// in the order of kPositions.
class WordModel {
public:
  explicit WordModel(FieldReader reader) {
    starts_ = ReadProbabilities(reader);
    for (Probabilities &targets : transitions_) {
      targets = ReadProbabilities(reader);
    }
    while (!reader.AtEnd()) {
      const char32_t character = reader.Word().at(0);
      emissions_.emplace(character, ReadProbabilities(reader));
    }
  }

  void Cut(std::u32string_view text, std::vector<std::u32string> &words) const {
    Probabilities scores = Emissions(text[0]);
    for (size_t state = 0; state < kStateCount; ++state) {
      scores[state] += starts_[state];
    }
    std::vector<std::array<uint8_t, kStateCount>> sources(text.size());
    for (size_t i = 1; i < text.size(); ++i) {
      const Probabilities &emissions = Emissions(text[i]);
      Probabilities next_scores;
      for (size_t state = 0; state < kStateCount; ++state) {
        // A score that falls to the floor keeps the state's fallback source.
        next_scores[state] = kUnseenLogProbability;
        sources[i][state] = kFallbackSources[state];
        for (const uint8_t source : kSources[state]) {
          const double score =
              emissions[state] + scores[source] + transitions_[source][state];
          if (score > next_scores[state]) {
            next_scores[state] = score;
            sources[i][state] = source;
          } else {
          }
        }
      }
      scores = next_scores;
    }
    uint8_t state = scores[kSingle] > scores[kEnd] ? kSingle : kEnd;
    std::string positions(text.size(), ' ');
    for (size_t i = text.size(); i-- > 0;) {
      positions[i] = kPositions[state];
      state = sources[i][state];
    }
    for (const WordSpan &span : WordSpans(positions)) {
      words.emplace_back(text.substr(span.begin, span.length));
    }
  }

private:
  static constexpr size_t kStateCount = 4;
  static constexpr std::string_view kPositions = "BEMS";
  static constexpr uint8_t kBeginning = 0;
  static constexpr uint8_t kEnd = 1;
  static constexpr uint8_t kMiddle = 2;
  static constexpr uint8_t kSingle = 3;
  // The states before each state; the first wins a tie.
  static constexpr uint8_t kSources[kStateCount][2] = {{kEnd, kSingle},
                                                       {kBeginning, kMiddle},
                                                       {kMiddle, kBeginning},
                                                       {kSingle, kEnd}};
  static constexpr uint8_t kFallbackSources[kStateCount] = {kSingle, kMiddle,
                                                            kMiddle, kSingle};

  using Probabilities = std::array<double, kStateCount>;

  static Probabilities ReadProbabilities(FieldReader &reader) {
    Probabilities probabilities;
    for (double &probability : probabilities) {
      probability = reader.Number();
    }
    return probabilities;
  }

  const Probabilities &Emissions(char32_t character) const {
    static constexpr Probabilities kUnseen = {
        kUnseenLogProbability, kUnseenLogProbability, kUnseenLogProbability,
        kUnseenLogProbability};
    const auto found = emissions_.find(character);
    return found == emissions_.end() ? kUnseen : found->second;
  }

  Probabilities starts_;
  std::array<Probabilities, kStateCount> transitions_;
  std::unordered_map<char32_t, Probabilities> emissions_;
};

// The model that cuts unknown characters into tagged words. A state is a
// position in a word and the word's tag; the file lists them in descending
// order, so the first of equal scores is the one jieba takes.
class TagModel {
public:
  explicit TagModel(FieldReader reader) {
    states_.resize(reader.Count());
    for (State &state : states_) {
      state.position = reader.Text().at(0);
      state.part_of_speech = reader.Text();
      state.start = reader.Number();
      state.sources.resize(reader.Count());
      for (StateProbability &source : state.sources) {
        source = ReadStateProbability(reader);
      }
      all_states_.push_back(static_cast<uint8_t>(all_states_.size()));
    }
    while (!reader.AtEnd()) {
      CharacterStates &character = characters_[reader.Word().at(0)];
      character.states.resize(reader.Count());
      character.emissions.resize(character.states.size() + reader.Count());
      for (StateProbability &emission : character.emissions) {
        emission = ReadStateProbability(reader);
      }
      for (size_t i = 0; i < character.states.size(); ++i) {
        character.states[i] = character.emissions[i].state;
      }
    }
  }

  void Cut(std::u32string_view text, std::vector<TaggedWord> &words) const {
    const size_t state_count = states_.size();
    std::vector<double> emissions(state_count);
    std::vector<double> scores(state_count, kUnreachable);
    std::vector<double> next_scores(state_count);
    std::vector<uint8_t> sources(text.size() * state_count);
    for (const uint8_t state : ReadEmissions(text[0], emissions)) {
      scores[state] = states_[state].start + emissions[state];
    }
    for (size_t i = 1; i < text.size(); ++i) {
      const std::vector<uint8_t> &states = ReadEmissions(text[i], emissions);
      std::fill(next_scores.begin(), next_scores.end(), kUnreachable);
      uint8_t *step_sources = sources.data() + i * state_count;
      if (!Advance(states, emissions, scores, next_scores, step_sources)) {
        Advance(all_states_, emissions, scores, next_scores, step_sources);
      } else {
      }
      scores.swap(next_scores);
    }

    size_t state = static_cast<size_t>(
        std::max_element(scores.begin(), scores.end()) - scores.begin());
    std::vector<size_t> path(text.size());
    std::string positions(text.size(), ' ');
    for (size_t i = text.size(); i-- > 0;) {
      path[i] = state;
      positions[i] = states_[state].position;
      state = sources[i * state_count + state];
    }
    for (const WordSpan &span : WordSpans(positions)) {
      // A finished word has its last character's tag, an unfinished one its
      // first's.
      const size_t last = span.begin + span.length - 1;
      const bool is_finished = positions[last] == 'E' || positions[last] == 'S';
      words.push_back(
          {std::u32string(text.substr(span.begin, span.length)),
           states_[path[is_finished ? last : span.begin]].part_of_speech});
    }
  }

private:
  struct StateProbability {
    uint8_t state;
    double probability;
  };

  struct State {
    char position;
    std::string part_of_speech;
    double start;
    std::vector<StateProbability> sources;
  };

  struct CharacterStates {
    // The states the character may take, none for any.
    std::vector<uint8_t> states;
    std::vector<StateProbability> emissions;
  };

  static StateProbability ReadStateProbability(FieldReader &reader) {
    const auto state = static_cast<uint8_t>(reader.Count());
    return {state, reader.Number()};
  }

  // Fills emissions for character and returns the states it may take.
  const std::vector<uint8_t> &
  ReadEmissions(char32_t character, std::vector<double> &emissions) const {
    std::fill(emissions.begin(), emissions.end(), kUnseenLogProbability);
    const auto found = characters_.find(character);
    if (found == characters_.end()) {
      return all_states_;
    } else {
      for (const StateProbability &emission : found->second.emissions) {
        emissions[emission.state] = emission.probability;
      }
      return found->second.states.empty() ? all_states_ : found->second.states;
    }
  }

  // Scores states after the states scored so far; false when none can follow.
  bool Advance(const std::vector<uint8_t> &states,
               const std::vector<double> &emissions,
               const std::vector<double> &scores,
               std::vector<double> &next_scores, uint8_t *sources) const {
    bool is_any_reachable = false;
    for (const uint8_t state : states) {
      for (const StateProbability &source : states_[state].sources) {
        const double score =
            scores[source.state] + source.probability + emissions[state];
        if (score > next_scores[state]) {
          next_scores[state] = score;
          sources[state] = source.state;
          is_any_reachable = true;
        } else {
        }
      }
    }
    return is_any_reachable;
  }

  std::vector<State> states_;
  std::vector<uint8_t> all_states_;
  std::unordered_map<char32_t, CharacterStates> characters_;
};

} // namespace

struct ChineseSegmenter::Tables {
  explicit Tables(const std::filesystem::path &directory)
      : word_model(FieldReader(directory / "word_model.txt")),
        tag_model(FieldReader(directory / "tag_model.txt")) {
    FieldReader reader(directory / "words.txt");
    const double log_total = std::log(reader.Number());
    unknown_log_probability = -log_total;
    std::unordered_map<std::string, uint8_t> tag_indices;
    std::vector<std::u32string> sorted_words;
    while (!reader.AtEnd()) {
      sorted_words.push_back(reader.Word());
      log_probabilities.push_back(std::log(reader.Number()) - log_total);
      const std::string tag = reader.Text();
      const auto [found, is_new] =
          tag_indices.emplace(tag, static_cast<uint8_t>(tags.size()));
      if (is_new) {
        tags.push_back(tag);
      } else {
      }
      word_tags.push_back(found->second);
    }
    words = WordTrie(sorted_words);
    log_probabilities.shrink_to_fit();
    word_tags.shrink_to_fit();
  }

  const std::string &Tag(std::u32string_view word) const {
    static const std::string unknown_tag = kUnknownTag;
    const int index = words.Find(word);
    return index == WordTrie::kNoWord ? unknown_tag : tags[word_tags[index]];
  }

  // Cuts text along its most probable path through the dictionary. Calls
  // emit_word for each word, and cut_unknown for two or more neighbouring
  // characters the path leaves single that are no word together.
  template <typename EmitWord, typename CutUnknown>
  void CutDictionaryWords(std::u32string_view text, EmitWord emit_word,
                          CutUnknown cut_unknown) const {
    std::vector<double> scores(text.size() + 1, 0.0);
    std::vector<size_t> lengths(text.size());
    for (size_t begin = text.size(); begin-- > 0;) {
      double best_score = kUnreachable;
      words.VisitPrefixes(text.substr(begin), [&](const auto &match) {
        const double score =
            log_probabilities[match.word] + scores[begin + match.length];
        if (score > best_score) {
          best_score = score;
          lengths[begin] = match.length;
        } else {
        }
      });
      if (best_score == kUnreachable) {
        best_score = unknown_log_probability + scores[begin + 1];
        lengths[begin] = 1;
      } else {
      }
      scores[begin] = best_score;
    }

    size_t single_begin = 0;
    const auto flush_singles = [&](size_t end) {
      const std::u32string_view singles =
          text.substr(single_begin, end - single_begin);
      if (singles.size() > 1 && words.Find(singles) == WordTrie::kNoWord) {
        cut_unknown(singles);
      } else {
        for (size_t i = 0; i < singles.size(); ++i) {
          emit_word(singles.substr(i, 1));
        }
      }
    };
    size_t begin = 0;
    while (begin < text.size()) {
      const size_t length = lengths[begin];
      if (length > 1) {
        flush_singles(begin);
        emit_word(text.substr(begin, length));
        single_begin = begin + length;
      } else {
      }
      begin += length;
    }
    flush_singles(text.size());
  }

  WordTrie words;
  std::vector<double> log_probabilities;
  std::vector<uint8_t> word_tags;
  std::vector<std::string> tags;
  double unknown_log_probability = 0.0;
  WordModel word_model;
  TagModel tag_model;
};

ChineseSegmenter::ChineseSegmenter(
    const std::filesystem::path &text_data_directory)
    : tables_(std::make_unique<const Tables>(text_data_directory)) {}

ChineseSegmenter::~ChineseSegmenter() = default;

std::vector<TaggedWord>
ChineseSegmenter::CutTagged(const std::u32string &text) const {
  std::vector<TaggedWord> words;
  const auto emit_word = [&](std::u32string_view word) {
    words.push_back({std::u32string(word), tables_->Tag(word)});
  };
  const auto emit_symbol = [&](std::u32string_view symbol) {
    words.push_back({std::u32string(symbol), kUnknownTag});
  };
  const auto cut_unknown = [&](std::u32string_view unknown) {
    VisitRuns(
        unknown, IsModelCharacter,
        [&](std::u32string_view run) { tables_->tag_model.Cut(run, words); },
        emit_symbol);
  };
  VisitRuns(
      text, IsDictionaryCharacter,
      [&](std::u32string_view run) {
        tables_->CutDictionaryWords(run, emit_word, cut_unknown);
      },
      emit_symbol);
  return words;
}

std::vector<std::u32string>
ChineseSegmenter::CutForSearch(const std::u32string &text) const {
  std::vector<std::u32string> words;
  const auto emit_word = [&](std::u32string_view word) {
    words.emplace_back(word);
  };
  const auto cut_unknown = [&](std::u32string_view unknown) {
    VisitRuns(
        unknown, IsModelCharacter,
        [&](std::u32string_view run) { tables_->word_model.Cut(run, words); },
        emit_word);
  };
  VisitRuns(
      text, IsDictionaryCharacter,
      [&](std::u32string_view run) {
        tables_->CutDictionaryWords(run, emit_word, cut_unknown);
      },
      emit_word);

  std::vector<std::u32string> search_words;
  for (std::u32string &word : words) {
    for (const size_t length : {size_t{2}, size_t{3}}) {
      for (size_t i = 0; length < word.size() && i + length <= word.size();
           ++i) {
        const std::u32string_view part =
            std::u32string_view(word).substr(i, length);
        if (tables_->words.Find(part) != WordTrie::kNoWord) {
          search_words.emplace_back(part);
        } else {
        }
      }
    }
    search_words.push_back(std::move(word));
  }
  return search_words;
}

} // namespace gpt_sovits
