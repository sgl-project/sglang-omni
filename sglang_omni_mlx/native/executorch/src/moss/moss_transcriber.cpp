// SPDX-License-Identifier: Apache-2.0
#include "moss/moss_transcriber.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

#include "common/generation.h"
#include "common/wav.h"
#include "moss/moss_audio_encoder.h"
#include "runtime/decoder.h"

namespace moss {

using omni_common::kSampleRate;
using omni_common::TranscriptionResult;

namespace {

constexpr size_t kWindowSamples = 30 * kSampleRate;
// Voxt's final pass cuts a recording at this length.
constexpr float kLongestChunkSeconds = 1200.0f;
// The longest recording that independent chunks leave whole.
constexpr float kShortestChunkSeconds = 65.0f;
// A second of audio takes 13.2 rows of the cache, and its speech and speaker
// tags at most 8.
constexpr float kCacheRowsPerSecond = 22.0f;
// Between the dictionary's terms in Voxt's prompt.
constexpr std::string_view kTermSeparator = ", ";

struct FittedPrompt {
  std::optional<std::string> text;
  // What it takes of the cache, without audio.
  int rows = 0;
};

} // namespace

struct MossTranscriber::Engine {
  explicit Engine(const std::filesystem::path &directory)
      : Engine(directory, omni_executorch::ConfigurePrograms(directory)) {}
  Engine(const std::filesystem::path &directory, const nlohmann::json &settings)
      : audio_token_id(settings.at("audio_token_id")),
        cache_length(settings.at("cache_length")),
        text(directory, audio_token_id), encoder(directory, settings),
        decoder(directory, settings) {}

  // A long dictionary can fill the cache. Its terms come last, the ones that
  // the user changed last first, so the end goes until a whole chunk fits.
  FittedPrompt Fit(const std::optional<std::string> &prompt) const {
    const int most_rows =
        cache_length -
        static_cast<int>(kShortestChunkSeconds * kCacheRowsPerSecond);
    FittedPrompt fitted{prompt, PromptRows(prompt)};
    while (fitted.rows > most_rows) {
      const size_t end = fitted.text->rfind(
          kTermSeparator, fitted.text->size() * most_rows / fitted.rows);
      if (end == std::string::npos) {
        break;
      } else {
      }
      fitted.text->resize(end);
      fitted.rows = PromptRows(fitted.text);
    }
    return fitted;
  }

  int PromptRows(const std::optional<std::string> &prompt) const {
    return static_cast<int>(text.PromptIds(0, prompt).size());
  }

  const int audio_token_id;
  const int cache_length;
  const MossText text;
  MossAudioEncoder encoder;
  omni_executorch::Decoder decoder;
};

MossTranscriber::MossTranscriber(const std::filesystem::path &model_directory,
                                 const omni_common::DraftOptions &draft) {
  if (!draft.directory.empty()) {
    throw std::invalid_argument(
        "the exported programs already include their draft");
  } else {
    engine_ = std::make_unique<Engine>(model_directory);
  }
}

MossTranscriber::~MossTranscriber() = default;

void MossTranscriber::WarmKernels() const {
  const std::atomic<bool> cancel{false};
  MossOptions options;
  options.max_new_tokens = 1;
  // Audio of one short window, then of several whole ones.
  for (const int seconds : {1, 80}) {
    Transcribe(std::vector<float>(seconds * kSampleRate), options, cancel);
  }
}

void MossTranscriber::PrefillWindow(const std::vector<float> &samples,
                                    const std::optional<std::string> &prompt,
                                    const std::atomic<bool> &cancel) const {
  if (samples.size() < kWindowSamples) {
    return;
  } else {
  }
  const omni_executorch::EncodedAudio audio = engine_->encoder.Encode(
      {samples.begin(), samples.begin() + kWindowSamples});
  std::vector<int> prompt_ids =
      engine_->text.PromptIds(audio.row_count, engine_->Fit(prompt).text);
  // A longer recording goes on after the last row.
  while (prompt_ids.back() != engine_->audio_token_id) {
    prompt_ids.pop_back();
  }
  engine_->decoder.Prefill(
      {std::move(prompt_ids), engine_->audio_token_id, audio.windows}, cancel);
}

TranscriptionResult
MossTranscriber::TranscribeChunk(const std::vector<float> &samples,
                                 const MossOptions &options, int max_new_tokens,
                                 double offset_seconds,
                                 const std::atomic<bool> &cancel) const {
  if (cancel.load()) {
    throw omni_common::GenerationCancelled();
  } else {
  }
  const MossText &text = engine_->text;
  const omni_executorch::EncodedAudio audio = engine_->encoder.Encode(samples);
  ChunkOutput output;
  output.sample_count = static_cast<int>(samples.size());
  const omni_executorch::DecodeStatistics statistics = engine_->decoder.Decode(
      {text.PromptIds(audio.row_count, options.prompt), engine_->audio_token_id,
       audio.windows},
      text.GuessedIds(options, max_new_tokens), max_new_tokens,
      [&](int token_id) {
        return text.Commit(output, token_id, options, max_new_tokens);
      },
      cancel);
  output.reused_prompt_token_count = statistics.reused_prompt_token_count;
  return text.ChunkResult(output, offset_seconds, statistics.draft);
}

TranscriptionResult
MossTranscriber::Transcribe(const std::vector<float> &samples,
                            const MossOptions &options,
                            const std::atomic<bool> &cancel) const {
  if (samples.empty()) {
    throw std::invalid_argument("audio must contain at least one sample");
  } else if (options.window_offset_seconds.has_value()) {
    if (options.max_new_tokens.value_or(0) <= 0) {
      throw std::invalid_argument("a realtime window needs max_new_tokens");
    } else {
      return TranscribeChunk(samples, options, *options.max_new_tokens,
                             *options.window_offset_seconds, cancel);
    }
  } else {
  }
  MossOptions chunk_options = options;
  const FittedPrompt prompt = engine_->Fit(options.prompt);
  chunk_options.prompt = prompt.text;
  const float free_rows =
      static_cast<float>(engine_->cache_length - prompt.rows);
  const std::vector<AudioChunk> chunks =
      FinalPassChunks(samples, options,
                      std::clamp(free_rows / kCacheRowsPerSecond,
                                 kShortestChunkSeconds, kLongestChunkSeconds));
  if (chunks.size() > 1) {
    // The guess is of the whole audio, not of a chunk.
    chunk_options.guessed_text.clear();
  } else {
  }
  std::vector<TranscriptionResult> results;
  for (const AudioChunk &chunk : chunks) {
    results.push_back(TranscribeChunk(chunk.samples, chunk_options,
                                      chunk.max_new_tokens,
                                      chunk.offset_seconds, cancel));
  }
  if (!options.keeps_prefilled_window) {
    engine_->decoder.ReleaseAfterFinal();
  }
  return JoinChunks(results);
}

} // namespace moss
