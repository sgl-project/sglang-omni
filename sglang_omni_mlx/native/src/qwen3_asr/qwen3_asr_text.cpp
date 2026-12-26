// SPDX-License-Identifier: Apache-2.0
#include "qwen3_asr/qwen3_asr_text.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <utility>

#include "common/audio_chunks.h"
#include "common/text.h"
#include "common/wav.h"

namespace qwen3_asr {

using omni_common::CollapseTokenLoop;
using omni_common::DraftStatistics;
using omni_common::FinishReason;
using omni_common::IsTokenLoop;
using omni_common::TranscriptionResult;

namespace {

constexpr const char *kAsrTextMarker = "<asr_text>";
constexpr const char *kAudioPad = "<|audio_pad|>";
constexpr int kOutputTokensPerAudioSecond = 10;
constexpr int kMinDefaultOutputTokens = 128;
constexpr size_t kChunkSearchSamples = 5 * omni_common::kSampleRate;
constexpr size_t kChunkEnergyWindowSamples = omni_common::kSampleRate / 10;
constexpr size_t kMinTailSamples = 5 * omni_common::kSampleRate;

const std::map<std::string, std::string> &LanguageCodeToName() {
  static const std::map<std::string, std::string> table = {
      {"ar", "Arabic"},     {"yue", "Cantonese"}, {"zh", "Chinese"},
      {"cs", "Czech"},      {"da", "Danish"},     {"nl", "Dutch"},
      {"en", "English"},    {"fil", "Filipino"},  {"fi", "Finnish"},
      {"fr", "French"},     {"de", "German"},     {"el", "Greek"},
      {"hi", "Hindi"},      {"hu", "Hungarian"},  {"id", "Indonesian"},
      {"it", "Italian"},    {"ja", "Japanese"},   {"ko", "Korean"},
      {"mk", "Macedonian"}, {"ms", "Malay"},      {"fa", "Persian"},
      {"pl", "Polish"},     {"pt", "Portuguese"}, {"ro", "Romanian"},
      {"ru", "Russian"},    {"es", "Spanish"},    {"sv", "Swedish"},
      {"th", "Thai"},       {"tr", "Turkish"},    {"vi", "Vietnamese"},
  };
  return table;
}

std::string Strip(const std::string &text) {
  const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  size_t begin = 0;
  size_t end = text.size();
  while (begin < end && is_space(text[begin]))
    ++begin;
  while (end > begin && is_space(text[end - 1]))
    --end;
  return text.substr(begin, end - begin);
}

std::optional<size_t> FindSubsequence(const std::vector<int> &values,
                                      const std::vector<int> &pattern) {
  if (pattern.size() > values.size()) {
    return std::nullopt;
  } else {
  }
  for (size_t start = 0; start + pattern.size() <= values.size(); ++start) {
    if (std::equal(pattern.begin(), pattern.end(), values.begin() + start)) {
      return start;
    } else {
    }
  }
  return std::nullopt;
}

} // namespace

std::optional<std::string> NormalizeLanguage(const std::string &language) {
  const std::string stripped = Strip(language);
  const std::string normalized = omni_common::AsciiLowercase(stripped);
  if (stripped.empty()) {
    return std::nullopt;
  } else if (normalized == "cn" || normalized.rfind("zh-", 0) == 0 ||
             normalized.rfind("zh_", 0) == 0) {
    return std::string("Chinese");
  } else {
  }
  const auto code = LanguageCodeToName().find(normalized);
  if (code != LanguageCodeToName().end()) {
    return code->second;
  } else {
  }
  for (const auto &[unused_code, name] : LanguageCodeToName()) {
    if (omni_common::AsciiLowercase(name) == normalized) {
      return name;
    } else {
    }
  }
  return stripped;
}

Qwen3ASRText::Qwen3ASRText(const std::filesystem::path &model_directory)
    : tokenizer_(model_directory),
      audio_pad_id_(tokenizer_.AddedTokenId(kAudioPad)),
      end_of_text_id_(tokenizer_.AddedTokenId("<|endoftext|>")),
      im_end_id_(tokenizer_.AddedTokenId("<|im_end|>")),
      asr_text_ids_(tokenizer_.Encode(kAsrTextMarker)) {}

std::vector<int>
Qwen3ASRText::PromptIds(int audio_token_count,
                        const TranscriptionOptions &options) const {
  std::string prompt = "<|im_start|>system\n" +
                       Strip(options.context.value_or("")) +
                       "<|im_end|>\n<|im_start|>user\n<|audio_start|>";
  for (int i = 0; i < audio_token_count; ++i)
    prompt += kAudioPad;
  prompt += "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
  const std::optional<std::string> language =
      NormalizeLanguage(options.language.value_or(""));
  if (language.has_value()) {
    prompt += "language " + *language + kAsrTextMarker;
  } else {
  }
  std::vector<int> ids = tokenizer_.Encode(prompt);
  ids.insert(ids.end(), options.prefix_token_ids.begin(),
             options.prefix_token_ids.end());
  return ids;
}

std::vector<int>
Qwen3ASRText::HeadIds(const TranscriptionOptions &options) const {
  std::vector<int> ids = PromptIds(1, options);
  ids.erase(std::find(ids.begin(), ids.end(), audio_pad_id_), ids.end());
  return ids;
}

RetainedText Qwen3ASRText::RetainedPrefix(const std::string &text,
                                          int rollback_token_count) const {
  const std::vector<int> token_ids = tokenizer_.Encode(text);
  const size_t keep =
      token_ids.size() > static_cast<size_t>(rollback_token_count)
          ? token_ids.size() - rollback_token_count
          : 0;
  std::vector<int> retained(token_ids.begin(), token_ids.begin() + keep);
  static const std::string replacement = "\xEF\xBF\xBD";
  while (!retained.empty()) {
    const std::string decoded = tokenizer_.Decode(retained, false);
    if (decoded.size() >= replacement.size() &&
        decoded.compare(decoded.size() - replacement.size(), replacement.size(),
                        replacement) == 0) {
      retained.pop_back();
    } else {
      return {retained, decoded,
              std::vector<int>(token_ids.begin() + retained.size(),
                               token_ids.end())};
    }
  }
  return {{}, "", token_ids};
}

std::vector<int>
Qwen3ASRText::AutoLanguageGuesses(const std::string &language,
                                  const std::string &text) const {
  const auto normalized = NormalizeLanguage(language);
  if (!normalized.has_value() || text.empty()) {
    return {};
  }
  return RetainedPrefix("language " + *normalized + kAsrTextMarker + text, 0)
      .prefix_ids;
}

int Qwen3ASRText::MaxNewTokens(size_t sample_count,
                               const TranscriptionOptions &options) {
  // Note (Jiaxin Deng): an unset or zero budget means the default.
  return options.max_new_tokens.value_or(0) != 0
             ? *options.max_new_tokens
             : std::max(kMinDefaultOutputTokens,
                        static_cast<int>(
                            std::ceil(static_cast<double>(sample_count) /
                                      omni_common::kSampleRate *
                                      kOutputTokensPerAudioSecond)));
}

bool Qwen3ASRText::IsStopToken(int token_id,
                               const TranscriptionOptions &options) const {
  return token_id == im_end_id_ ||
         (options.stop_at_end_of_text && token_id == end_of_text_id_);
}

bool Qwen3ASRText::Commit(DecodedOutput &output, int token_id,
                          const TranscriptionOptions &options,
                          int max_new_tokens) const {
  output.token_ids.push_back(token_id);
  if (IsStopToken(token_id, options)) {
    output.finish_reason = FinishReason::kStop;
    return true;
  } else if (options.stop_on_token_loop && IsTokenLoop(output.token_ids)) {
    output.finish_reason = FinishReason::kStop;
    output.stopped_on_token_loop = true;
    return true;
  } else {
    return static_cast<int>(output.token_ids.size()) >= max_new_tokens;
  }
}

TranscriptionResult
Qwen3ASRText::FinishedResult(const DecodedOutput &output,
                             const TranscriptionOptions &options,
                             const DraftStatistics &draft_statistics) const {
  const std::vector<int> &output_ids = output.token_ids;
  const bool ended_on_stop =
      !output_ids.empty() && IsStopToken(output_ids.back(), options);
  // Note (Minyi Tang): the repeats are the model feeding on its own output,
  // not speech, so the transcript keeps one copy of the looping unit.
  auto [text, language] = SplitOutput(
      output.stopped_on_token_loop ? CollapseTokenLoop(output_ids) : output_ids,
      options);
  return {options.prefix_text + text,
          language,
          static_cast<int>(output_ids.size()) - (ended_on_stop ? 1 : 0),
          output.finish_reason,
          {},
          draft_statistics};
}

std::pair<std::string, std::optional<std::string>>
Qwen3ASRText::SplitOutput(const std::vector<int> &output_ids,
                          const TranscriptionOptions &options) const {
  const std::optional<size_t> marker =
      FindSubsequence(output_ids, asr_text_ids_);
  std::optional<std::string> detected;
  if (!options.language.has_value() && marker.has_value()) {
    const std::string prefix = Strip(tokenizer_.Decode(
        std::vector<int>(output_ids.begin(), output_ids.begin() + *marker),
        true));
    const size_t separator = prefix.find(' ');
    if (separator != std::string::npos &&
        omni_common::AsciiLowercase(prefix.substr(0, separator)) ==
            "language") {
      const std::string value = Strip(prefix.substr(separator + 1));
      if (!value.empty() && omni_common::AsciiLowercase(value) != "none") {
        detected = value;
      } else {
      }
    } else if (!prefix.empty()) {
      detected = prefix;
    } else {
    }
  } else {
  }
  const std::vector<int> transcript_ids =
      marker.has_value() ? std::vector<int>(output_ids.begin() + *marker +
                                                asr_text_ids_.size(),
                                            output_ids.end())
                         : output_ids;
  const std::string text = tokenizer_.Decode(transcript_ids, true);
  std::optional<std::string> language =
      NormalizeLanguage(options.language.value_or(""));
  if (!language.has_value() && detected.has_value()) {
    language = NormalizeLanguage(*detected);
  } else {
  }
  return {text, language};
}

TranscriptionResult TranscribeInChunks(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    const std::function<TranscriptionResult(const std::vector<float> &,
                                            const TranscriptionOptions &)>
        &transcribe_chunk) {
  TranscriptionResult merged;
  merged.language = NormalizeLanguage(options.language.value_or(""));
  merged.finish_reason = FinishReason::kStop;
  const int max_new_tokens = options.max_new_tokens.value_or(0);
  TranscriptionOptions chunk_options = options;
  // The guesses are the whole recording's text, which no chunk is.
  chunk_options.guessed_token_ids.clear();
  std::vector<std::string> texts;
  for (const auto &[start_sample, end_sample] :
       omni_common::BoundedEnergyCutChunks(
           samples, kMaxChunkSamples, kChunkSearchSamples,
           kChunkEnergyWindowSamples, kMinTailSamples)) {
    if (omni_common::PeakIsSilent(samples.data() + start_sample,
                                  end_sample - start_sample, kSilentPeak)) {
      continue;
    } else if (max_new_tokens != 0 &&
               merged.generated_token_count >= max_new_tokens) {
      merged.finish_reason = FinishReason::kLength;
      break;
    } else if (max_new_tokens != 0) {
      chunk_options.max_new_tokens =
          max_new_tokens - merged.generated_token_count;
    } else {
    }
    const TranscriptionResult chunk = transcribe_chunk(
        {samples.begin() + start_sample, samples.begin() + end_sample},
        chunk_options);
    texts.push_back(chunk.text);
    if (!merged.language.has_value()) {
      merged.language = chunk.language;
    } else {
    }
    merged.generated_token_count += chunk.generated_token_count;
    merged.draft_statistics += chunk.draft_statistics;
    // One truncated chunk cuts the whole transcript short.
    if (chunk.finish_reason == FinishReason::kLength) {
      merged.finish_reason = FinishReason::kLength;
    } else {
    }
  }
  merged.text = omni_common::JoinTranscriptParts(texts);
  return merged;
}

} // namespace qwen3_asr
