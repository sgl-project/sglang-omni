// SPDX-License-Identifier: Apache-2.0
// Qwen3-ASR transcription on MLX: encoding, prefill and greedy decoding.
#pragma once

#include <atomic>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "common/audio.h"
#include "common/dflash_draft.h"
#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/transcription.h"
#include "common/worker.h"
#include "qwen3_asr/qwen3_asr_model.h"
#include "qwen3_asr/qwen3_asr_text.h"

namespace qwen3_asr {

// What a realtime segment's refreshes keep for the next, and for the Final of
// the same audio: the encoder rows of the attention windows whose audio is
// complete, and the decoder's keys and values through them, with the
// speculative draft's context over the same positions. The next decode's audio
// extends this one's; a decode whose mel differs over those windows (a louder
// frame raises the log-mel floor) keeps the prompt's head alone. One whose
// prompt before the audio differs (a Final's context), or whose draft context
// is gone (the draft backed off), keeps the rows alone.
struct RefreshReuse {
  // The windows' mel frames, [mel_bins, frames].
  std::optional<mlx::core::array> mel;
  // Their encoder rows, [rows, hidden].
  std::optional<mlx::core::array> audio_rows;
  // The prompt's tokens before the audio.
  std::vector<int> head_ids;
  // Keys and values of head_ids and audio_rows, or of a part of head_ids.
  std::vector<omni_common::KVCache> caches;
  // The draft's context over them; empty without the draft.
  std::vector<omni_common::KVCache> draft_caches;
  // The sample of the session's audio the windows start at.
  long recording_start_sample = 0;
};

struct BatchRequest {
  const std::vector<float> *samples;
  const TranscriptionOptions *options;
  const std::atomic<bool> *cancel;
};

// A finished request's result, or the exception that ended it.
struct BatchOutcome {
  std::optional<omni_common::TranscriptionResult> result;
  std::exception_ptr error;
};

class Qwen3ASRTranscriber {
public:
  // With a DFlash draft directory, decoding verifies the draft's proposals
  // instead of one token per step; the transcript stays greedy.
  Qwen3ASRTranscriber(const std::filesystem::path &model_directory,
                      const omni_common::DraftOptions &draft);

  // As Qwen3ASRText's.
  RetainedText RetainedPrefix(const std::string &text,
                              int rollback_token_count) const {
    return text_.RetainedPrefix(text, rollback_token_count);
  }
  std::vector<int> AutoLanguageGuesses(const std::string &language,
                                       const std::string &text) const {
    return text_.AutoLanguageGuesses(language, text);
  }
  // Audio over kMaxChunkSamples is cut at quiet points into chunks decoded one
  // by one, the silent ones left out; their texts are joined, they share
  // max_new_tokens, and the guesses go unused. Audio with reuse or a prefix is
  // decoded whole. With reuse, a realtime refresh or a Final over its audio:
  // the audio windows reuse holds are not encoded or prefilled again, and reuse
  // then holds this decode's for the next.
  omni_common::TranscriptionResult Transcribe(
      const std::vector<float> &samples, const TranscriptionOptions &options,
      const std::atomic<bool> &cancel, RefreshReuse *reuse = nullptr) const;
  // Runs the encoder and the decoder on every row tile of a quantized matmul,
  // so that a backend which compiles kernels on first use does it now.
  void WarmKernels() const;
  // Extends final_reuse, a Final's, by the prompt's head and the recording's
  // complete windows, a chunk of the head or a window at a time; false once
  // nothing is left to extend it by. A window recording_reuse has encoded is
  // taken from it, any other is encoded from recording_samples.
  // recording_samples is the session's audio from recording_start_sample;
  // windows of another start are dropped.
  bool ExtendFinalPrefill(const RefreshReuse &recording_reuse,
                          const std::vector<float> &recording_samples,
                          long recording_start_sample,
                          const TranscriptionOptions &options,
                          const std::atomic<bool> &cancel,
                          RefreshReuse &final_reuse) const;
  // Whether the request can decode together with others: the batched loop
  // has no repetition penalty, decodes a request's audio whole and ignores
  // guesses, which a request keeps by decoding alone.
  bool CanBatch(size_t sample_count,
                const TranscriptionOptions &options) const {
    return sample_count <= kMaxChunkSamples &&
           options.repetition_penalty == 1.0f &&
           options.guessed_token_ids.empty();
  }
  // Transcribes several requests, decoding them together, with the draft
  // when there is one (without its backoff). Output is greedy, as
  // Transcribe's, though a batch's products round differently and can flip a
  // near tie. on_finished gets each request's index and outcome as soon as
  // that request finishes, once per request.
  using BatchFinished = std::function<void(size_t, BatchOutcome)>;
  void TranscribeBatch(const std::vector<BatchRequest> &requests,
                       const BatchFinished &on_finished) const;

private:
  // Decodes samples as one prompt.
  omni_common::TranscriptionResult
  TranscribeChunk(const std::vector<float> &samples,
                  const TranscriptionOptions &options,
                  const std::atomic<bool> &cancel, RefreshReuse *reuse) const;
  struct Prompt {
    mlx::core::array embeddings;
    int max_new_tokens;
  };
  // Mel, audio encoder and prompt embeddings [1, length, hidden], plus the
  // token budget.
  Prompt BuildPrompt(const std::vector<float> &samples,
                     const TranscriptionOptions &options) const;
  struct RefreshPrompt {
    // The prompt after the positions held has keys and values for.
    mlx::core::array embeddings;
    // The cache positions the next refresh can reuse.
    int kept_length;
    // The audio rows that were not encoded again.
    int reused_row_count;
    // The prompt's tokens that were not computed again.
    int reused_token_count;
  };
  // A refresh's prompt over what held can reuse, after which held holds this
  // refresh's complete windows; held starts over when it cannot be reused,
  // with the draft's context when the refresh decodes with the draft.
  RefreshPrompt BuildRefreshPrompt(const std::vector<float> &samples,
                                   const TranscriptionOptions &options,
                                   bool uses_draft, RefreshReuse &held) const;
  struct BatchRow;
  // Prefills every request; one that fails is reported finished with its
  // error and gets no row.
  std::vector<BatchRow> PrefillRows(const std::vector<BatchRequest> &requests,
                                    const BatchFinished &on_finished) const;
  // Decodes the rows together until each has finished or been cancelled,
  // reporting each as it does.
  void DecodeRows(const std::vector<BatchRequest> &requests,
                  std::vector<BatchRow> &rows,
                  const BatchFinished &on_finished) const;
  // Appends the token to the row; true once the row's result is final.
  bool AcceptToken(BatchRow &row, int token_id,
                   const TranscriptionOptions &options,
                   BatchOutcome &outcome) const;
  Qwen3ASR model_;
  Qwen3ASRText text_;
  std::optional<omni_common::DFlashDraft> draft_;
  int draft_bits_ = 0;
};

// One request the worker may decode together with others. Called alone it
// transcribes serially; BatchableTranscriptionRunner finds it through
// std::function::target<BatchableTranscription>().
struct BatchableTranscription {
  const Qwen3ASRTranscriber *transcriber;
  std::vector<float> samples;
  TranscriptionOptions options;

  omni_common::TranscriptionResult
  operator()(const std::atomic<bool> &cancel) const {
    return transcriber->Transcribe(samples, options, cancel);
  }
};

// The worker's batching of consecutive BatchableTranscription requests,
// decoded together by their transcriber's TranscribeBatch.
omni_server::BatchRunner BatchableTranscriptionRunner();

} // namespace qwen3_asr
