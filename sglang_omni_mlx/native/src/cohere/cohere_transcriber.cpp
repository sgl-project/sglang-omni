// SPDX-License-Identifier: Apache-2.0
#include "cohere/cohere_transcriber.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "common/audio.h"
#include "common/audio_chunks.h"
#include "common/chunk_decoder.h"
#include "common/cohere_language.h"
#include "common/generation.h"
#include "common/layers.h"
#include "common/swift_port.h"
#include "common/text.h"
#include "common/transcription.h"
#include "nlohmann/json.hpp"

namespace cohere_transcribe {

namespace mx = mlx::core;

namespace {

// The energy-cut search around a chunk end and its smallest window.
constexpr size_t kChunkSearchSamples = 5 * omni_common::kSampleRate;
constexpr size_t kChunkEnergyWindowSamples = omni_common::kSampleRate / 10;
// The checkpoint's max_audio_clip_s: the model skips words of longer audio.
constexpr size_t kModelWindowSamples = 35 * omni_common::kSampleRate;
// The model writes words for a sliver of closing silence.
constexpr size_t kMinTailSamples = 4 * omni_common::kSampleRate;

// [start, end) sample ranges: audio up to chunk_seconds is one chunk; longer
// audio is cut at the quietest 100 ms within 5 s of each chunk end.
std::vector<std::pair<size_t, size_t>>
EnergyCutChunks(const std::vector<float> &samples, float chunk_seconds) {
  const size_t total = samples.size();
  const float sample_rate = static_cast<float>(omni_common::kSampleRate);
  if (static_cast<float>(total) / sample_rate <= chunk_seconds) {
    return {{0, total}};
  } else {
  }
  const size_t max_chunk = static_cast<size_t>(chunk_seconds * sample_rate);
  std::vector<std::pair<size_t, size_t>> chunks;
  size_t start = 0;
  while (start < total) {
    const size_t end = std::min(start + max_chunk, total);
    if (end >= total) {
      chunks.emplace_back(start, total);
      break;
    } else {
    }
    const size_t search_start = std::max(
        start, end > kChunkSearchSamples ? end - kChunkSearchSamples : 0);
    const size_t search_end = std::min(total, end + kChunkSearchSamples);
    size_t cut = end;
    if (search_end - search_start > kChunkEnergyWindowSamples) {
      cut = omni_common::QuietestAudioPosition(
          samples, search_start, search_end, kChunkEnergyWindowSamples);
    } else {
    }
    cut = std::max(cut, start + static_cast<size_t>(omni_common::kSampleRate));
    chunks.emplace_back(start, std::min(cut, total));
    start = cut;
  }
  return chunks;
}

} // namespace

CohereTranscriber::CohereTranscriber(
    const std::filesystem::path &model_directory)
    : model_(model_directory),
      vocabulary_(model_directory / "tokenizer.model") {
  const nlohmann::json tokenizer_config = nlohmann::json::parse(
      omni_common::ReadFile(model_directory / "tokenizer_config.json"));
  for (const auto &[id_text, token] :
       tokenizer_config.at("added_tokens_decoder").items()) {
    const int id = std::stoi(id_text);
    special_token_ids_[token.at("content").get<std::string>()] = id;
    special_ids_.insert(id);
  }
  end_of_text_id_ = special_token_ids_.at("<|endoftext|>");
}

std::string
CohereTranscriber::DecodeText(const std::vector<int> &token_ids) const {
  return vocabulary_.Decode(token_ids, special_ids_);
}

omni_common::TranscriptionResult
CohereTranscriber::Transcribe(const std::vector<float> &samples,
                              const CohereOptions &options,
                              const std::atomic<bool> &cancel) const {
  // Note (khazic): context, transcript start, emotion, the language twice,
  // punctuation, no inverse text normalization, no timestamps and no
  // diarization.
  const std::string language =
      omni_common::CohereLanguageCode(options.language).value_or("en");
  const std::string language_token = "<|" + language + "|>";
  omni_common::ChunkDecodeOptions decode_options;
  for (const std::string &token :
       {std::string("<|startofcontext|>"), std::string("<|startoftranscript|>"),
        std::string("<|emo:undefined|>"), language_token, language_token,
        std::string(options.use_punctuation ? "<|pnc|>" : "<|nopnc|>"),
        std::string("<|noitn|>"), std::string("<|notimestamp|>"),
        std::string("<|nodiarize|>")}) {
    const auto found = special_token_ids_.find(token);
    if (found != special_token_ids_.end()) {
      decode_options.prompt_ids.push_back(found->second);
    } else {
    }
  }
  decode_options.max_new_tokens = options.max_new_tokens != 0
                                      ? options.max_new_tokens
                                      : model_.config().max_sequence_length;
  decode_options.temperature = options.temperature;
  omni_common::TranscriptionResult result;
  // Note (khazic): the language actually decoded: an unknown one decodes as
  // English.
  result.language = language;
  result.finish_reason = omni_common::FinishReason::kStop;
  const bool cuts_at_speech = options.voice_activity_detector != nullptr;
  const std::vector<std::pair<size_t, size_t>> chunks =
      cuts_at_speech
          ? silero_vad::SegmentSpeech(*options.voice_activity_detector, samples,
                                      options.speech_segments)
      : options.chunk_duration_seconds.has_value()
          ? EnergyCutChunks(samples, *options.chunk_duration_seconds)
          : omni_common::BoundedEnergyCutChunks(
                samples, kModelWindowSamples, kChunkSearchSamples,
                kChunkEnergyWindowSamples, kMinTailSamples);
  // Note (khazic): of several energy-cut chunks, one shorter than the minimum
  // is padded with silence; speech segments and a single chunk are decoded as
  // cut.
  if (!cuts_at_speech && chunks.size() > 1) {
    decode_options.min_chunk_samples =
        static_cast<size_t>(options.min_chunk_duration_seconds *
                            static_cast<float>(omni_common::kSampleRate));
  } else {
  }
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
      .max_positions = model_.config().max_sequence_length,
      .end_of_text_id = end_of_text_id_,
  };
  for (const omni_common::ChunkTokens &chunk : omni_common::DecodeChunks(
           chunk_model, samples, chunks, decode_options, cancel)) {
    result.generated_token_count += static_cast<int>(chunk.token_ids.size());
    if (chunk.reached_token_limit) {
      result.finish_reason = omni_common::FinishReason::kLength;
    } else {
    }
    const std::string text =
        swift_port::TrimWhitespace(DecodeText(chunk.token_ids), true);
    if (!text.empty()) {
      result.text += (result.text.empty() ? "" : "\n") + text;
    } else {
    }
  }
  return result;
}

} // namespace cohere_transcribe
