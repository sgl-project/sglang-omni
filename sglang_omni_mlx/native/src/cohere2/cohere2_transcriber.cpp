// SPDX-License-Identifier: Apache-2.0
#include "cohere2/cohere2_transcriber.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

#include "common/audio.h"
#include "common/audio_chunks.h"
#include "common/chunk_decoder.h"
#include "common/cohere_language.h"
#include "common/generation.h"
#include "common/layers.h"
#include "common/text.h"
#include "nlohmann/json.hpp"

namespace cohere2_transcribe {

namespace mx = mlx::core;

namespace {

// The quiet-cut search before a chunk's limit and its window.
constexpr size_t kChunkSearchSamples = 5 * omni_common::kSampleRate;
constexpr size_t kChunkEnergyWindowSamples = omni_common::kSampleRate / 10;
// The model card reports worse language detection on shorter clips.
constexpr size_t kMinTailSamples = 4 * omni_common::kSampleRate;
// SentencePiece's word boundary, U+2581.
constexpr std::string_view kWordBoundary = "\xE2\x96\x81";
} // namespace

Cohere2Transcriber::Cohere2Transcriber(
    const std::filesystem::path &model_directory, mx::Dtype dtype,
    int encoder_bits)
    : model_(model_directory, dtype, encoder_bits) {
  const nlohmann::json tokenizer =
      omni_common::ReadJson(model_directory / "tokenizer.json");
  const nlohmann::json &vocabulary = tokenizer.at("model").at("vocab");
  pieces_.resize(vocabulary.size());
  for (const auto &[piece, id] : vocabulary.items()) {
    const int index = id.get<int>();
    if (index < 0 || index >= static_cast<int>(pieces_.size())) {
      throw std::runtime_error("tokenizer.json has an id out of range");
    } else {
    }
    pieces_[index] = piece;
    ids_by_piece_.insert_or_assign(piece, index);
  }
  is_special_.assign(pieces_.size(), false);
  for (const nlohmann::json &added : tokenizer.at("added_tokens")) {
    const int id = added.at("id").get<int>();
    if (id >= 0 && id < static_cast<int>(pieces_.size()) &&
        added.value("special", false)) {
      is_special_[id] = true;
    } else {
    }
    ids_by_piece_.insert_or_assign(added.at("content").get<std::string>(), id);
  }
  for (const std::string &piece : pieces_) {
    const bool byte =
        piece.size() == 6 && piece.starts_with("<0x") && piece.ends_with(">");
    byte_values_.push_back(byte ? std::stoi(piece.substr(3, 2), nullptr, 16)
                                : -1);
  }
  if (static_cast<int>(pieces_.size()) != model_.config().vocabulary_size) {
    throw std::runtime_error(
        "tokenizer.json and config.json differ in vocabulary size");
  } else {
  }
}

int Cohere2Transcriber::TokenId(const std::string &content) const {
  const auto found = ids_by_piece_.find(content);
  if (found == ids_by_piece_.end()) {
    throw std::runtime_error("tokenizer.json has no " + content);
  } else {
  }
  return found->second;
}

std::string LanguageCode(const std::string &language) {
  const std::string name = omni_common::AsciiLowercase(
      omni_common::StripUnicodeWhitespace(language));
  if (name.empty() || name == "auto") {
    return "";
  } else {
  }
  const std::string base = name.substr(0, name.find_first_of("-_"));
  const std::optional<std::string> code =
      omni_common::CohereLanguageCode(base == "cn" ? "zh" : base);
  if (!code.has_value()) {
    throw std::invalid_argument(
        "Unsupported language: '" + omni_common::FromUtf8Lossy(language) +
        "'. Use one of ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, "
        "or omit it to detect the language.");
  } else {
  }
  return *code;
}

std::vector<std::pair<size_t, size_t>>
CutChunks(const std::vector<float> &samples, size_t max_chunk_samples) {
  return omni_common::BoundedEnergyCutChunks(
      samples, max_chunk_samples,
      std::min(max_chunk_samples / 4, kChunkSearchSamples),
      kChunkEnergyWindowSamples,
      std::min(max_chunk_samples / 4, kMinTailSamples));
}

std::vector<int>
Cohere2Transcriber::PromptIds(const Cohere2Options &options) const {
  options.Validate();
  const std::string language = LanguageCode(options.language);
  return {model_.config().decoder_start_token_id,
          TokenId("<|startofcontext|>"),
          TokenId("<|startoftranscript|>"),
          TokenId("<|pnc|>"),
          TokenId("<|" + options.transcript_mode + "|>"),
          TokenId(language.empty() ? "<|unklang|>" : "<|" + language + "|>")};
}

std::string
Cohere2Transcriber::DecodeText(const std::vector<int> &token_ids) const {
  std::string text;
  for (const int id : token_ids) {
    if (id < 0 || id >= static_cast<int>(pieces_.size()) || is_special_[id]) {
      continue;
    } else {
    }
    const std::string &piece = pieces_[id];
    const int byte = byte_values_[id];
    if (byte >= 0) {
      text.push_back(static_cast<char>(byte));
      continue;
    } else {
    }
    size_t start = 0;
    for (size_t found = piece.find(kWordBoundary); found != std::string::npos;
         found = piece.find(kWordBoundary, start)) {
      text.append(piece, start, found - start);
      text.push_back(' ');
      start = found + kWordBoundary.size();
    }
    text.append(piece, start, std::string::npos);
  }
  return omni_common::StripUnicodeWhitespace(omni_common::FromUtf8Lossy(text));
}

void Cohere2Options::Validate() const {
  LanguageCode(language);
  if (transcript_mode != "verbatim" && transcript_mode != "clean") {
    throw std::invalid_argument("transcript_mode must be verbatim or clean");
  } else if (max_new_tokens < 0) {
    throw std::invalid_argument("max_new_tokens must be nonnegative");
  } else if (!std::isfinite(temperature) || temperature < 0) {
    throw std::invalid_argument("temperature must be nonnegative");
  } else if (!std::isfinite(chunk_duration_seconds) ||
             chunk_duration_seconds < 2 ||
             chunk_duration_seconds > kModelWindowSeconds) {
    throw std::invalid_argument(
        "chunk_duration must be between 2 and 35 seconds");
  } else if (!std::isfinite(min_chunk_duration_seconds) ||
             min_chunk_duration_seconds < 0 ||
             min_chunk_duration_seconds > chunk_duration_seconds) {
    throw std::invalid_argument(
        "min_chunk_duration must be between 0 and chunk_duration");
  } else {
  }
}

omni_common::TranscriptionResult
Cohere2Transcriber::Transcribe(const std::vector<float> &samples,
                               const Cohere2Options &options,
                               const std::atomic<bool> &cancel) const {
  const std::vector<int> prompt_ids = PromptIds(options);
  const std::string language = LanguageCode(options.language);
  omni_common::TranscriptionResult result;
  if (!language.empty()) {
    result.language = language;
  } else {
  }
  result.finish_reason = omni_common::FinishReason::kStop;
  if (samples.empty()) {
    return result;
  } else {
  }
  const float sample_rate = static_cast<float>(omni_common::kSampleRate);
  const std::vector<std::pair<size_t, size_t>> chunks =
      CutChunks(samples, static_cast<size_t>(options.chunk_duration_seconds *
                                             sample_rate));
  const size_t min_chunk_samples = static_cast<size_t>(
      std::max(0.0f, options.min_chunk_duration_seconds) * sample_rate);
  // Note (luwux): a chunk with no sample above the silence peak is not
  // decoded, since Cohere Transcribe 2 Nano writes a phrase for silence.
  std::vector<std::pair<size_t, size_t>> audible;
  for (const auto &[start, end] : chunks) {
    if (!omni_common::PeakIsSilent(samples.data() + start, end - start,
                                   kSilentPeak)) {
      audible.emplace_back(start, end);
    } else {
    }
  }
  const omni_common::ChunkDecodeOptions decode_options = {
      .prompt_ids = prompt_ids,
      .max_new_tokens = options.max_new_tokens != 0
                            ? std::optional<int>(options.max_new_tokens)
                            : std::nullopt,
      .temperature = options.temperature,
      .stop_on_token_loop = options.stop_on_token_loop,
      .min_chunk_samples = chunks.size() > 1 ? min_chunk_samples : 0,
  };
  const omni_common::ChunkModel chunk_model = {
      .encode =
          [&](const std::vector<float> &chunk) { return model_.Encode(chunk); },
      .decode =
          [&](const mx::array &token_ids, int start_position,
              const mx::array &memory,
              const std::optional<mx::array> &memory_mask,
              std::vector<DecoderLayerCache> &caches) {
            return model_.Decode(token_ids, start_position, memory, memory_mask,
                                 caches);
          },
      .decoder_layer_count = model_.config().decoder_layer_count,
      .max_positions = model_.config().max_positions,
      .end_of_text_id = model_.config().end_of_text_token_id,
  };
  std::vector<std::string> texts;
  for (const omni_common::ChunkTokens &chunk : omni_common::DecodeChunks(
           chunk_model, samples, audible, decode_options, cancel)) {
    result.generated_token_count += static_cast<int>(chunk.token_ids.size());
    if (chunk.reached_token_limit) {
      result.finish_reason = omni_common::FinishReason::kLength;
    } else {
    }
    texts.push_back(DecodeText(chunk.token_ids));
  }
  result.text = omni_common::JoinTranscriptParts(texts);
  if (chunks.size() > 1) {
    result.window_texts = texts;
  } else {
  }
  return result;
}

} // namespace cohere2_transcribe
