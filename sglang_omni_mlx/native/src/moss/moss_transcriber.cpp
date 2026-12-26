// SPDX-License-Identifier: Apache-2.0
#include "moss/moss_transcriber.h"

#include <algorithm>
#include <stdexcept>

#include "common/audio.h"
#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/text.h"
#include "common/transcription.h"

namespace moss {

namespace mx = mlx::core;
using omni_common::DraftStatistics;
using omni_common::FinishReason;
using omni_common::GenerationCancelled;
using omni_common::kHopLength;
using omni_common::kSampleRate;
using omni_common::KVCache;
using omni_common::kWhisperWindowSampleCount;
using omni_common::PrefilledSequence;
using omni_common::StripUnicodeWhitespace;
using omni_common::TranscriptionResult;
using omni_common::WhisperWindowFeatures;

namespace {

// Note (Dayuxiaoshui): with the 10 ms hop and the adaptor's frame merge, this
// stride sets how many samples make one audio token.
constexpr int kWhisperEncoderStride = 2;
constexpr int kPrefillStepTokens = 2048;
// Note (Dayuxiaoshui): Voxt's final pass cuts at this length.
constexpr float kChunkDurationSeconds = 1200.0f;
constexpr int kEncoderLengthStepSamples =
    kDenseFrameStep * kWhisperEncoderStride * kHopLength;
// The silence a shorter window carries after its audio, rounded up to a whole
// second; EncodeAudio extends it to 30 s.
constexpr int kWindowSilenceSeconds = 1;
// Note (XXXXRT666): on a 14-minute recording, 8 rows a batch took the server
// to 4.8 GB and 4 rows to 3.6 GB, as Qwen3-ASR's 60 s chunks do, for 16% more
// time.
constexpr size_t kChunkBatchRows = 4;
// The samples of the window features for sample_count samples of audio.
int WindowSampleCount(int sample_count) {
  const int whole_seconds = (sample_count + kSampleRate - 1) / kSampleRate;
  return std::min(kWhisperWindowSampleCount,
                  (whole_seconds + kWindowSilenceSeconds) * kSampleRate);
}

} // namespace

MossTranscriber::MossTranscriber(const std::filesystem::path &model_directory,
                                 const omni_common::DraftOptions &draft)
    : model_(model_directory), text_(model_directory, model_.audio_token_id()) {
  if (!draft.directory.empty()) {
    draft_.emplace(draft, model_.decoder().config());
    draft_bits_ = draft.quantization_bits;
  } else {
  }
}

void MossTranscriber::WarmKernels() const {
  model_.WarmQuantizedMatmuls();
  if (draft_bits_ != 0) {
    omni_common::WarmQuantizedMatmul(omni_common::kDraftQuantizationGroupSize,
                                     draft_bits_);
  } else {
  }
  // One recording of each length the encoder keeps frames in.
  for (int sample_count = kEncoderLengthStepSamples;
       sample_count <= kWhisperWindowSampleCount;
       sample_count += kEncoderLengthStepSamples) {
    mx::eval(PromptEmbeddings(
        std::vector<float>(sample_count),
        text_.PromptIds(AudioTokenCount(sample_count), std::nullopt)));
  }
}

int MossTranscriber::AudioTokenCount(int sample_count) const {
  const int samples_per_token =
      kHopLength * kWhisperEncoderStride * model_.audio_merge_size();
  // Every window's own samples, so a short last window counts fewer.
  int audio_token_count = 0;
  for (int start = 0; start < sample_count;
       start += kWhisperWindowSampleCount) {
    const int length =
        std::min(kWhisperWindowSampleCount, sample_count - start);
    audio_token_count += (length - 1) / samples_per_token + 1;
  }
  return audio_token_count;
}

mx::array
MossTranscriber::PromptEmbeddings(std::span<const float> samples,
                                  std::span<const int> prompt_ids) const {
  const int sample_count = static_cast<int>(samples.size());
  const int prompt_length = static_cast<int>(prompt_ids.size());
  const mx::array token_embeddings = model_.decoder().EmbedTokens(
      mx::array(prompt_ids.data(), {1, prompt_length}, mx::int32));
  std::vector<mx::array> encoded;
  std::vector<mx::array> windows;
  std::vector<int> window_token_counts;
  const auto encode_windows = [&]() {
    encoded.push_back(
        model_.EncodeAudio(mx::stack(windows), window_token_counts));
    windows.clear();
    window_token_counts.clear();
  };
  for (int start = 0; start < sample_count;
       start += kWhisperWindowSampleCount) {
    const int length =
        std::min(kWhisperWindowSampleCount, sample_count - start);
    const int window_sample_count = WindowSampleCount(length);
    // The whole windows of a recording are one batch; a shorter last window is
    // encoded by itself.
    if (window_sample_count < kWhisperWindowSampleCount && !windows.empty()) {
      encode_windows();
    } else {
    }
    windows.push_back(WhisperWindowFeatures(samples.data() + start, length,
                                            model_.mel_bin_count(),
                                            window_sample_count));
    window_token_counts.push_back(AudioTokenCount(length));
  }
  if (windows.empty()) {
    return token_embeddings;
  } else {
  }
  encode_windows();
  const mx::array audio_features = mx::concatenate(encoded, 0);

  const int hidden = token_embeddings.shape(2);
  // Note (Dayuxiaoshui): the digit markers between runs of audio placeholders
  // keep their own token embeddings.
  std::vector<mx::array> pieces;
  int cursor = 0;
  int audio_row = 0;
  const int audio_token_id = model_.audio_token_id();
  for (int position = 0; position < prompt_length;) {
    if (prompt_ids[position] != audio_token_id) {
      ++position;
      continue;
    } else {
    }
    int run_end = position;
    while (run_end < prompt_length && prompt_ids[run_end] == audio_token_id)
      ++run_end;
    if (position > cursor) {
      pieces.push_back(mx::reshape(
          mx::slice(token_embeddings, {0, cursor, 0}, {1, position, hidden}),
          {position - cursor, hidden}));
    } else {
    }
    const int run_length = run_end - position;
    pieces.push_back(mx::slice(audio_features, {audio_row, 0},
                               {audio_row + run_length, hidden}));
    audio_row += run_length;
    cursor = run_end;
    position = run_end;
  }
  if (audio_row != audio_features.shape(0)) {
    throw std::runtime_error("audio features and audio tokens do not match");
  } else {
  }
  if (cursor < prompt_length) {
    pieces.push_back(mx::reshape(
        mx::slice(token_embeddings, {0, cursor, 0}, {1, prompt_length, hidden}),
        {prompt_length - cursor, hidden}));
  } else {
  }
  const mx::array embeddings = mx::expand_dims(mx::concatenate(pieces, 0), 0);
  mx::async_eval(embeddings);
  return embeddings;
}

MossTranscriber::ChunkPrompt
MossTranscriber::EncodePrompt(const std::vector<float> &samples,
                              const MossOptions &options) const {
  const std::vector<int> prompt_ids = text_.PromptIds(
      AudioTokenCount(static_cast<int>(samples.size())), options.prompt);
  const auto begins_with = [](const auto &whole, const auto &beginning) {
    return beginning.size() <= whole.size() &&
           std::equal(beginning.begin(), beginning.end(), whole.begin());
  };
  if (prefilled_window_.has_value() &&
      begins_with(samples, prefilled_window_->samples) &&
      begins_with(prompt_ids, prefilled_window_->prompt_ids)) {
    PrefilledWindow window = *prefilled_window_;
    if (!options.keeps_prefilled_window) {
      prefilled_window_.reset();
    } else {
    }
    return {std::move(window.caches), std::move(window.draft_caches),
            PromptEmbeddings(
                std::span(samples).subspan(window.samples.size()),
                std::span(prompt_ids).subspan(window.prompt_ids.size()))};
  } else {
    return {model_.decoder().NewCaches(),
            draft_.has_value() ? draft_->NewCaches() : std::vector<KVCache>(),
            PromptEmbeddings(samples, prompt_ids)};
  }
}

void MossTranscriber::PrefillWindow(const std::vector<float> &samples,
                                    const std::optional<std::string> &prompt,
                                    const std::atomic<bool> &cancel) const {
  if (samples.size() < kWhisperWindowSampleCount) {
    return;
  } else {
  }
  PrefilledWindow window;
  window.samples.assign(samples.begin(),
                        samples.begin() + kWhisperWindowSampleCount);
  window.prompt_ids =
      text_.PromptIds(AudioTokenCount(kWhisperWindowSampleCount), prompt);
  while (window.prompt_ids.back() != model_.audio_token_id()) {
    window.prompt_ids.pop_back();
  }
  // The last recording's goes before this one's takes its memory.
  prefilled_window_.reset();
  ChunkPrompt chunk{model_.decoder().NewCaches(),
                    draft_.has_value() ? draft_->NewCaches()
                                       : std::vector<KVCache>(),
                    PromptEmbeddings(window.samples, window.prompt_ids)};
  if (draft_.has_value()) {
    omni_common::DraftSequence sequence =
        PrefillWithDraft(std::move(chunk), 0, cancel);
    window.caches = std::move(sequence.target.caches);
    window.draft_caches = std::move(sequence.draft_caches);
  } else {
    window.caches = Prefill(std::move(chunk), cancel).caches;
  }
  std::vector<mx::array> evaluated;
  for (const std::vector<KVCache> *caches :
       {&window.caches, &window.draft_caches}) {
    for (const KVCache &cache : *caches) {
      const std::vector<mx::array> arrays = cache.Arrays();
      evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
    }
  }
  mx::eval(evaluated);
  prefilled_window_ = std::move(window);
}

PrefilledSequence
MossTranscriber::Prefill(ChunkPrompt prompt,
                         const std::atomic<bool> &cancel) const {
  const mx::array &embeddings = prompt.embeddings;
  const int prompt_length = embeddings.shape(1);
  const int hidden = embeddings.shape(2);
  std::vector<KVCache> &caches = prompt.caches;
  int processed = 0;
  while (prompt_length - processed > kPrefillStepTokens) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    mx::async_eval(model_.decoder().Forward(
        mx::slice(embeddings, {0, processed, 0},
                  {1, processed + kPrefillStepTokens, hidden}),
        caches));
    processed += kPrefillStepTokens;
  }
  const mx::array first_token =
      mx::argmax(model_.decoder().LastLogits(model_.decoder().Forward(
          mx::slice(embeddings, {0, processed, 0}, {1, prompt_length, hidden}),
          caches)));
  mx::async_eval({first_token});
  const int cached_length = caches[0].offset();
  return {std::move(caches), cached_length, first_token};
}

omni_common::DraftSequence
MossTranscriber::PrefillWithDraft(ChunkPrompt prompt, int max_new_tokens,
                                  const std::atomic<bool> &cancel) const {
  const mx::array &embeddings = prompt.embeddings;
  const int prompt_length = embeddings.shape(1);
  std::vector<KVCache> &caches = prompt.caches;
  std::vector<KVCache> &draft_caches = prompt.draft_caches;
  std::optional<mx::array> hidden;
  for (int processed = 0; processed < prompt_length;
       processed += kPrefillStepTokens) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const int end = std::min(prompt_length, processed + kPrefillStepTokens);
    hidden = draft_->Prefill(
        model_.decoder(),
        mx::slice(embeddings, {0, processed, 0}, {1, end, embeddings.shape(2)}),
        caches, draft_caches);
    mx::async_eval(*hidden);
  }
  const mx::array first_token =
      mx::argmax(model_.decoder().LastLogits(*hidden));
  mx::async_eval({first_token});
  const int cached_length = caches[0].offset();
  return {{std::move(caches), cached_length, first_token},
          std::move(draft_caches),
          max_new_tokens};
}

TranscriptionResult
MossTranscriber::TranscribeChunk(const std::vector<float> &samples,
                                 const MossOptions &options, int max_new_tokens,
                                 double offset_seconds,
                                 const std::atomic<bool> &cancel) const {
  ChunkPrompt prompt = EncodePrompt(samples, options);
  ChunkOutput output;
  output.reused_prompt_token_count = prompt.caches[0].offset();
  const auto commit = [&](int token_id) {
    return text_.Commit(output, token_id, options, max_new_tokens);
  };
  DraftStatistics draft_statistics;
  if (draft_.has_value()) {
    const std::vector<int> guessed_ids =
        text_.GuessedIds(options, max_new_tokens);
    draft_statistics = draft_->Decode(
        model_.decoder(), prompt.embeddings, guessed_ids, max_new_tokens,
        kPrefillStepTokens, commit, cancel, prompt.caches, prompt.draft_caches);
  } else {
    PrefilledSequence sequence = Prefill(std::move(prompt), cancel);
    model_.decoder().DecodePlain(sequence.first_token, sequence.caches, 1.0f,
                                 commit, cancel);
  }
  return text_.ChunkResult(output, static_cast<int>(samples.size()),
                           offset_seconds, draft_statistics);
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
    }
    return TranscribeChunk(samples, options, *options.max_new_tokens,
                           *options.window_offset_seconds, cancel);
  } else {
  }
  const std::vector<AudioChunk> chunks =
      FinalPassChunks(samples, options, kChunkDurationSeconds);
  std::vector<TranscriptionResult> results;
  if (chunks.size() > 1 && options.independent_chunks) {
    results = TranscribeChunksTogether(chunks, options, cancel);
  } else {
    MossOptions chunk_options = options;
    if (chunks.size() > 1) {
      // Note (XXXXRT666): the guess is of the whole audio, not of a chunk.
      chunk_options.guessed_text.clear();
    } else {
    }
    for (const AudioChunk &chunk : chunks) {
      results.push_back(TranscribeChunk(chunk.samples, chunk_options,
                                        chunk.max_new_tokens,
                                        chunk.offset_seconds, cancel));
      mx::clear_cache();
    }
  }
  return JoinChunks(results);
}

std::vector<TranscriptionResult> MossTranscriber::TranscribeChunksTogether(
    const std::vector<AudioChunk> &chunks, const MossOptions &options,
    const std::atomic<bool> &cancel) const {
  std::vector<TranscriptionResult> results(chunks.size());
  for (size_t first = 0; first < chunks.size(); first += kChunkBatchRows) {
    std::vector<DecodeRow> rows;
    for (size_t chunk = first;
         chunk < std::min(chunks.size(), first + kChunkBatchRows); ++chunk) {
      rows.push_back({chunks[chunk].samples, chunks[chunk].offset_seconds,
                      chunks[chunk].max_new_tokens, &options, &cancel});
    }
    std::exception_ptr error;
    DecodeRows(std::move(rows), [&](size_t row, BatchOutcome outcome) {
      if (outcome.error) {
        error = error ? error : outcome.error;
      } else {
        results[first + row] = std::move(*outcome.result);
      }
    });
    if (error) {
      std::rethrow_exception(error);
    } else {
    }
    mx::clear_cache();
  }
  return results;
}

bool MossTranscriber::CanBatch(const std::vector<float> &samples,
                               const MossOptions &options) const {
  if (samples.empty() ||
      (draft_.has_value() && !options.guessed_text.empty())) {
    return false;
  } else if (options.window_offset_seconds.has_value()) {
    return options.max_new_tokens.value_or(0) > 0;
  } else {
    return samples.size() <= static_cast<size_t>((options.independent_chunks
                                                      ? kIndependentWholeSeconds
                                                      : kChunkDurationSeconds) *
                                                 kSampleRate);
  }
}

void MossTranscriber::TranscribeBatch(const std::vector<BatchRequest> &requests,
                                      const BatchFinished &on_finished) const {
  // A request decoded as one chunk: a realtime window as it is, else the
  // final pass's single chunk, padded to the minimum length.
  std::vector<DecodeRow> rows;
  for (const BatchRequest &request : requests) {
    const MossOptions &options = *request.options;
    if (options.window_offset_seconds.has_value()) {
      rows.push_back({*request.samples, *options.window_offset_seconds,
                      *options.max_new_tokens, &options, request.cancel});
    } else {
      rows.push_back({PaddedTo(*request.samples,
                               static_cast<size_t>(kMinChunkDurationSeconds *
                                                   kSampleRate)),
                      0.0, FinalMaxNewTokens(request.samples->size(), options),
                      &options, request.cancel});
    }
  }
  DecodeRows(std::move(rows), [&](size_t i, BatchOutcome outcome) {
    if (outcome.result.has_value() &&
        !requests[i].options->window_offset_seconds.has_value()) {
      outcome.result->text = StripUnicodeWhitespace(outcome.result->text);
    } else {
    }
    on_finished(i, std::move(outcome));
  });
}

void MossTranscriber::DecodeRows(std::vector<DecodeRow> rows,
                                 const BatchFinished &on_finished) const {
  // The row of each prefilled sequence.
  std::vector<size_t> sequence_rows;
  std::vector<ChunkOutput> outputs;
  // One of the two is filled: draft_sequences with a draft.
  std::vector<PrefilledSequence> sequences;
  std::vector<omni_common::DraftSequence> draft_sequences;
  // Note (XXXXRT666): each row is encoded and prefilled alone, since the
  // prompts differ in length; the decode steps then run for all together.
  for (size_t i = 0; i < rows.size(); ++i) {
    try {
      if (rows[i].cancel->load()) {
        throw GenerationCancelled();
      } else {
      }
      ChunkPrompt prompt = EncodePrompt(rows[i].samples, *rows[i].options);
      ChunkOutput output;
      output.reused_prompt_token_count = prompt.caches[0].offset();
      if (draft_.has_value()) {
        draft_sequences.push_back(PrefillWithDraft(
            std::move(prompt), rows[i].max_new_tokens, *rows[i].cancel));
      } else {
        sequences.push_back(Prefill(std::move(prompt), *rows[i].cancel));
      }
      sequence_rows.push_back(i);
      outputs.push_back(std::move(output));
    } catch (...) {
      on_finished(i, {std::nullopt, std::current_exception()});
    }
  }
  if (sequence_rows.empty()) {
    return;
  } else {
  }
  // Appends the token to its sequence's output; true once that is complete or
  // its request cancelled.
  const auto accept = [&](size_t index, int token_id) {
    const DecodeRow &row = rows[sequence_rows[index]];
    return row.cancel->load() || text_.Commit(outputs[index], token_id,
                                              *row.options, row.max_new_tokens);
  };
  const auto finish = [&](size_t index, const DraftStatistics &statistics) {
    const DecodeRow &row = rows[sequence_rows[index]];
    if (row.cancel->load()) {
      on_finished(
          sequence_rows[index],
          {std::nullopt, std::make_exception_ptr(GenerationCancelled())});
    } else {
      on_finished(sequence_rows[index],
                  {text_.ChunkResult(outputs[index],
                                     static_cast<int>(row.samples.size()),
                                     row.offset_seconds, statistics),
                   nullptr});
    }
  };
  if (draft_.has_value()) {
    draft_->DecodeGreedyBatch(model_.decoder(), draft_sequences, accept,
                              finish);
  } else {
    model_.decoder().DecodeGreedyBatch(
        sequences, [&](size_t index, int token_id) {
          const bool is_done = accept(index, token_id);
          if (is_done) {
            finish(index, {});
          } else {
          }
          return is_done;
        });
  }
}

omni_server::BatchRunner BatchableTranscriptionRunner() {
  return {[](const omni_server::Transcription &transcription) {
            return transcription.target<BatchableTranscription>() != nullptr;
          },
          [](const std::vector<omni_server::BatchItem> &items,
             const omni_server::BatchCompletion &finish) {
            std::vector<BatchRequest> requests;
            const MossTranscriber *transcriber = nullptr;
            for (const omni_server::BatchItem &item : items) {
              const auto *batchable =
                  item.transcription->target<BatchableTranscription>();
              transcriber = batchable->transcriber;
              requests.push_back(
                  {&batchable->samples, &batchable->options, item.cancel});
            }
            transcriber->TranscribeBatch(
                requests, [&](size_t i, BatchOutcome outcome) {
                  finish(i, std::move(outcome.result), outcome.error);
                });
          }};
}

} // namespace moss
