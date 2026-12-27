// SPDX-License-Identifier: Apache-2.0
#include "whisper/whisper_transcriber.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>

#include "common/files.h"
#include "common/generation.h"
#include "common/swift_port.h"
#include "common/text.h"
#include "common/transcription.h"
#include "nlohmann/json.hpp"

namespace whisper {

namespace {

// Note (khazic): the English names Swift's WhisperTokenizer maps to codes, as
// it lists them.
const std::map<std::string, std::string> &LanguageNameToCode() {
  static const std::map<std::string, std::string> table = {
      {"english", "en"},    {"chinese", "zh"},    {"mandarin", "zh"},
      {"cantonese", "yue"}, {"japanese", "ja"},   {"korean", "ko"},
      {"french", "fr"},     {"german", "de"},     {"spanish", "es"},
      {"italian", "it"},    {"portuguese", "pt"}, {"russian", "ru"},
      {"polish", "pl"},     {"turkish", "tr"},    {"dutch", "nl"},
      {"arabic", "ar"},     {"hindi", "hi"},      {"indonesian", "id"},
      {"vietnamese", "vi"}, {"thai", "th"},       {"ukrainian", "uk"},
      {"swedish", "sv"},    {"czech", "cs"},      {"romanian", "ro"},
      {"hungarian", "hu"},  {"danish", "da"},     {"finnish", "fi"},
      {"norwegian", "no"},  {"hebrew", "he"},     {"greek", "el"},
      {"tagalog", "tl"},    {"filipino", "tl"},   {"malay", "ms"},
      {"tamil", "ta"},      {"telugu", "te"},     {"bengali", "bn"},
      {"urdu", "ur"},
  };
  return table;
}

// "<|en|>" or "EN" to "en".
std::string LanguageKey(const std::string &text) {
  std::string key = omni_common::AsciiLowercase(text);
  if (key.size() >= 4 && key.compare(0, 2, "<|") == 0 &&
      key.compare(key.size() - 2, 2, "|>") == 0) {
    return key.substr(2, key.size() - 4);
  } else {
    return key;
  }
}

// The language code of an added token such as <|haw|>: one to three
// lowercase letters between <| and |>.
std::optional<std::string> AddedTokenLanguage(const std::string &content) {
  if (content.size() < 5 || content.size() > 7 ||
      content.compare(0, 2, "<|") != 0 ||
      content.compare(content.size() - 2, 2, "|>") != 0) {
    return std::nullopt;
  } else {
  }
  const std::string body = content.substr(2, content.size() - 4);
  if (std::all_of(body.begin(), body.end(),
                  [](char c) { return c >= 'a' && c <= 'z'; })) {
    return body;
  } else {
    return std::nullopt;
  }
}

// Note (khazic): the Swift tokenizer's cleanup of English tokenization spaces,
// in its order.
std::string CleanUpTokenizationSpaces(std::string text) {
  static const std::pair<std::string, std::string> kReplacements[] = {
      {" .", "."},     {" ?", "?"},     {" !", "!"},   {" ,", ","},
      {" ' ", "'"},    {" n't", "n't"}, {" 'm", "'m"}, {" 's", "'s"},
      {" 've", "'ve"}, {" 're", "'re"},
  };
  for (const auto &[from, to] : kReplacements) {
    std::string replaced;
    size_t start = 0;
    for (size_t found = text.find(from); found != std::string::npos;
         found = text.find(from, start)) {
      replaced.append(text, start, found - start);
      replaced += to;
      start = found + from.size();
    }
    replaced.append(text, start, std::string::npos);
    text = std::move(replaced);
  }
  return text;
}

} // namespace

WhisperTranscriber::WhisperTranscriber(
    const std::filesystem::path &model_directory,
    const std::filesystem::path &draft_directory, int draft_steps)
    : decoder_(model_directory, draft_directory, draft_steps),
      tokenizer_(model_directory) {
  const nlohmann::json tokenizer_config =
      omni_common::ReadJson(model_directory / "tokenizer_config.json");
  clean_up_tokenization_spaces_ =
      tokenizer_config.value("clean_up_tokenization_spaces", true);
  std::map<std::string, int> added_token_ids;
  for (const auto &[id_text, token] :
       tokenizer_config.at("added_tokens_decoder").items()) {
    const int id = std::stoi(id_text);
    const std::string content = token.at("content").get<std::string>();
    added_token_ids.emplace(content, id);
    special_token_ids_.insert(id);
  }
  const nlohmann::json generation =
      omni_common::ReadJson(model_directory / "generation_config.json");
  const auto token_id = [&](const char *generation_key,
                            const std::string &content) -> std::optional<int> {
    if (generation.contains(generation_key)) {
      return generation.at(generation_key).get<int>();
    } else if (added_token_ids.count(content) > 0) {
      return added_token_ids.at(content);
    } else {
      return std::nullopt;
    }
  };
  start_of_transcript_id_ =
      token_id("decoder_start_token_id", "<|startoftranscript|>").value();
  end_of_text_id_ = token_id("eos_token_id", "<|endoftext|>").value();
  no_timestamps_id_ =
      token_id("no_timestamps_token_id", "<|notimestamps|>").value();
  timestamp_begin_id_ = no_timestamps_id_ + 1;
  if (generation.contains("task_to_id")) {
    transcribe_id_ = generation.at("task_to_id").at("transcribe").get<int>();
  } else if (added_token_ids.count("<|transcribe|>") > 0) {
    transcribe_id_ = added_token_ids.at("<|transcribe|>");
  } else {
  }
  if (generation.contains("lang_to_id")) {
    for (const auto &[key, id] : generation.at("lang_to_id").items()) {
      language_ids_[LanguageKey(key)] = id.get<int>();
    }
  } else {
  }
  for (const auto &[content, id] : added_token_ids) {
    const std::optional<std::string> code = AddedTokenLanguage(content);
    if (code.has_value()) {
      language_ids_[*code] = id;
    } else {
    }
  }
  is_multilingual_ =
      generation.value("is_multilingual", !language_ids_.empty());
  for (const int id :
       {start_of_transcript_id_, end_of_text_id_, no_timestamps_id_}) {
    special_token_ids_.insert(id);
  }
  if (transcribe_id_.has_value()) {
    special_token_ids_.insert(*transcribe_id_);
  } else {
  }
  for (const auto &[code, id] : language_ids_) {
    special_token_ids_.insert(id);
  }

  decoder_.Suppress(generation.value("begin_suppress_tokens",
                                     std::vector<int>{end_of_text_id_}),
                    generation.value("suppress_tokens", std::vector<int>{}),
                    timestamp_begin_id_);
}

std::optional<std::string>
WhisperTranscriber::LanguageCode(const std::string &language) const {
  const std::string key =
      LanguageKey(swift_port::TrimWhitespace(language, true));
  const auto name = LanguageNameToCode().find(key);
  if (key.empty()) {
    return std::nullopt;
  } else if (language_ids_.count(key) > 0) {
    return key;
  } else if (name != LanguageNameToCode().end() &&
             language_ids_.count(name->second) > 0) {
    return name->second;
  } else {
    return std::nullopt;
  }
}

std::string
WhisperTranscriber::DecodeText(const std::vector<int> &token_ids) const {
  std::vector<int> text_ids;
  for (const int id : token_ids) {
    if (id >= 0 && id < timestamp_begin_id_ &&
        special_token_ids_.count(id) == 0) {
      text_ids.push_back(id);
    } else {
    }
  }
  const std::string text = tokenizer_.Decode(text_ids, true);
  return clean_up_tokenization_spaces_ ? CleanUpTokenizationSpaces(text) : text;
}

omni_common::TranscriptionResult
WhisperTranscriber::Transcribe(const std::vector<float> &samples,
                               const WhisperOptions &options,
                               const std::atomic<bool> &cancel) const {
  omni_common::TranscriptionResult result;
  result.finish_reason = omni_common::FinishReason::kStop;
  // Note (khazic): start of transcript, then for multilingual checkpoints the
  // language (when it resolves) and the transcribe task, then no timestamps.
  std::vector<int> prompt_ids = {start_of_transcript_id_};
  if (is_multilingual_) {
    result.language = LanguageCode(options.language);
    if (result.language.has_value()) {
      prompt_ids.push_back(language_ids_.at(*result.language));
    } else {
    }
    if (transcribe_id_.has_value()) {
      prompt_ids.push_back(*transcribe_id_);
    } else {
    }
  } else {
  }
  prompt_ids.push_back(no_timestamps_id_);
  const int context_length = decoder_.text_context_length();
  // Note (khazic): the Swift port's default budget leaves 16 positions of the
  // text context unused.
  const int requested_tokens = options.max_new_tokens != 0
                                   ? options.max_new_tokens
                                   : context_length - 16;
  const int max_new_tokens = std::max(
      1, std::min(requested_tokens,
                  context_length - static_cast<int>(prompt_ids.size()) - 1));

  const std::vector<WindowTokens> windows =
      decoder_.Decode(samples, prompt_ids, end_of_text_id_, max_new_tokens,
                      options.temperature, cancel);
  for (const WindowTokens &window : windows) {
    const std::string text =
        swift_port::TrimWhitespace(DecodeText(window.token_ids), true);
    if (!text.empty()) {
      result.text += (result.text.empty() ? "" : " ") + text;
    } else {
    }
    if (windows.size() > 1) {
      result.window_texts.push_back(text);
    } else {
    }
    result.generated_token_count += static_cast<int>(window.token_ids.size());
    result.draft_statistics += window.draft_statistics;
    if (window.reached_token_limit) {
      result.finish_reason = omni_common::FinishReason::kLength;
    } else {
    }
  }
  return result;
}

} // namespace whisper
