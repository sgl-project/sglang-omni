// SPDX-License-Identifier: Apache-2.0
#include "qwen3_asr/qwen3_asr_transcriber.h"

#include <algorithm>
#include <stdexcept>

#include "qwen3_asr/qwen3_audio.h"
#include "runtime/decoder.h"
#include "runtime/log_mel.h"
#include "runtime/window_encoder.h"

namespace qwen3_asr {

using omni_common::TranscriptionResult;
using omni_executorch::kHopSamples;

namespace {

constexpr int kMelBins = 128;
constexpr int kWindowFrames = 800;
constexpr int kWindowRows = 104;
// The last frames, whose spectrum takes the reflected end of the audio, change
// as a recording grows.
constexpr int kReflectedFrames = 2;
constexpr size_t kLeastSamples = omni_common::kSampleRate / 10;
// A live session can have segments that are longer than a chunk.
constexpr int kMostFrames =
    2 * static_cast<int>(kMaxChunkSamples) / kHopSamples;

} // namespace

struct Qwen3ASRTranscriber::Engine {
  explicit Engine(const std::filesystem::path &directory)
      : Engine(directory, omni_executorch::ConfigurePrograms(directory)) {}
  Engine(const std::filesystem::path &directory, const nlohmann::json &settings)
      : log_mel(kMelBins, kMostFrames),
        encoder(directory, settings, kMelBins, kWindowFrames, kWindowRows,
                true),
        decoder(directory, settings) {}

  // The rows of the samples, without a last window that is not complete yet if
  // the recording goes on.
  omni_executorch::EncodedAudio Encode(const std::vector<float> &samples,
                                       bool goes_on) {
    const size_t padded_count = std::max(samples.size(), kLeastSamples);
    const int frames = static_cast<int>(padded_count / kHopSamples);
    log_mel.Update(samples.data(), samples.size(), padded_count, frames);
    const int complete_frames =
        std::max(0, frames - kReflectedFrames) / kWindowFrames * kWindowFrames;
    std::vector<omni_executorch::MelWindow> windows;
    for (int first = 0; first < (goes_on ? complete_frames : frames);
         first += kWindowFrames) {
      omni_executorch::MelWindow &window = windows.emplace_back();
      window.mel.resize(static_cast<size_t>(kMelBins) * kWindowFrames);
      log_mel.Write(first, kWindowFrames, window.mel.data());
      window.row_count =
          ReferenceTokenCount(std::min(kWindowFrames, frames - first));
    }
    omni_executorch::EncodedAudio audio;
    encoder.Encode(windows, audio);
    return audio;
  }

  omni_executorch::LogMel log_mel;
  omni_executorch::WindowEncoder encoder;
  omni_executorch::Decoder decoder;
};

Qwen3ASRTranscriber::Qwen3ASRTranscriber(
    const std::filesystem::path &model_directory,
    const omni_common::DraftOptions &draft)
    : text_(model_directory) {
  if (!draft.directory.empty()) {
    throw std::invalid_argument(
        "the exported programs already include their draft");
  } else {
    engine_ = std::make_unique<Engine>(model_directory);
  }
}

Qwen3ASRTranscriber::~Qwen3ASRTranscriber() = default;

RetainedText
Qwen3ASRTranscriber::RetainedPrefix(const std::string &text,
                                    int rollback_token_count) const {
  return text_.RetainedPrefix(text, rollback_token_count);
}

std::vector<int>
Qwen3ASRTranscriber::AutoLanguageGuesses(const std::string &language,
                                         const std::string &text) const {
  return text_.AutoLanguageGuesses(language, text);
}

void Qwen3ASRTranscriber::WarmKernels() const {
  const std::atomic<bool> cancel{false};
  TranscriptionOptions options;
  options.max_new_tokens = 1;
  // One window, then several.
  for (const int seconds : {1, 20}) {
    Transcribe(std::vector<float>(seconds * omni_common::kSampleRate), options,
               cancel);
  }
}

bool Qwen3ASRTranscriber::ExtendFinalPrefill(
    const RefreshReuse &, const std::vector<float> &recording_samples, long,
    const TranscriptionOptions &options, const std::atomic<bool> &cancel,
    RefreshReuse &) const {
  const omni_executorch::EncodedAudio audio =
      engine_->Encode(recording_samples, true);
  omni_executorch::Prompt prompt{text_.HeadIds(options), text_.audio_pad_id(),
                                 audio.windows};
  prompt.token_ids.insert(prompt.token_ids.end(), audio.row_count,
                          text_.audio_pad_id());
  engine_->decoder.Prefill(prompt, cancel);
  return false;
}

TranscriptionResult Qwen3ASRTranscriber::Transcribe(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    const std::atomic<bool> &cancel, RefreshReuse *reuse) const {
  if (samples.size() <= kMaxChunkSamples || reuse != nullptr ||
      !options.prefix_token_ids.empty()) {
    return TranscribeChunk(samples, options, cancel);
  } else {
    return TranscribeInChunks(samples, options,
                              [&](const std::vector<float> &chunk_samples,
                                  const TranscriptionOptions &chunk_options) {
                                return TranscribeChunk(chunk_samples,
                                                       chunk_options, cancel);
                              });
  }
}

TranscriptionResult
Qwen3ASRTranscriber::TranscribeChunk(const std::vector<float> &samples,
                                     const TranscriptionOptions &options,
                                     const std::atomic<bool> &cancel) const {
  if (options.repetition_penalty != 1.0f) {
    throw omni_common::UnsupportedRequest(
        "the exported programs have no repetition_penalty");
  } else if (cancel.load()) {
    throw omni_common::GenerationCancelled();
  } else {
  }
  const omni_executorch::EncodedAudio audio = engine_->Encode(samples, false);
  const int max_new_tokens = text_.MaxNewTokens(samples.size(), options);
  DecodedOutput output;
  const omni_executorch::DecodeStatistics statistics = engine_->decoder.Decode(
      {text_.PromptIds(audio.row_count, options), text_.audio_pad_id(),
       audio.windows},
      options.guessed_token_ids, max_new_tokens,
      [&](int token_id) {
        return text_.Commit(output, token_id, options, max_new_tokens);
      },
      cancel);
  TranscriptionResult result =
      text_.FinishedResult(output, options, statistics.draft);
  result.reused_audio_token_count = audio.reused_row_count;
  result.reused_prompt_token_count = statistics.reused_prompt_token_count;
  result.verified_guess_token_count = statistics.verified_guess_token_count;
  result.accepted_guess_token_count = statistics.accepted_guess_token_count;
  return result;
}

} // namespace qwen3_asr
