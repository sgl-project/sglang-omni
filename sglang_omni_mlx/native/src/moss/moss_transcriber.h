// SPDX-License-Identifier: Apache-2.0
// MOSS-Transcribe-Diarize transcription: prompt with time markers, greedy
// decoding, and timestamped speaker segments, as Voxt's Swift port runs it.
#pragma once

#include <atomic>
#include <exception>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/dflash_draft.h"
#include "common/transcription.h"
#include "common/worker.h"
#include "moss/moss_model.h"
#include "moss/moss_text.h"

namespace moss {

// One request of a batch: its audio, options and cancel flag.
struct BatchRequest {
  const std::vector<float> *samples;
  const MossOptions *options;
  const std::atomic<bool> *cancel;
};

// A finished request's result, or the exception that ended it.
struct BatchOutcome {
  std::optional<omni_common::TranscriptionResult> result;
  std::exception_ptr error;
};

class MossTranscriber {
public:
  MossTranscriber(const std::filesystem::path &model_directory,
                  const omni_common::DraftOptions &draft);

  // Compiles the kernels of the decoder's and the draft's matmuls
  // (omni_common::WarmQuantizedMatmul).
  void WarmKernels() const;
  omni_common::TranscriptionResult
  Transcribe(const std::vector<float> &samples, const MossOptions &options,
             const std::atomic<bool> &cancel) const;
  // Encodes and prefills the 30 s window the samples begin with, if they fill
  // one, and keeps it for the next transcription whose audio begins with the
  // same samples, which then starts after it. One window is kept at a time.
  void PrefillWindow(const std::vector<float> &samples,
                     const std::optional<std::string> &prompt,
                     const std::atomic<bool> &cancel) const;
  // Whether the request can decode together with others: one chunk, without
  // a guessed text, which a request keeps by decoding alone.
  bool CanBatch(const std::vector<float> &samples,
                const MossOptions &options) const;
  // Transcribes several requests, decoding them together; on_finished gets
  // each request's index and outcome as soon as that request finishes.
  using BatchFinished = std::function<void(size_t, BatchOutcome)>;
  void TranscribeBatch(const std::vector<BatchRequest> &requests,
                       const BatchFinished &on_finished) const;

private:
  // A recording's first window and the prompt up to its last audio token,
  // which the caches hold; draft_caches are the draft's context, empty without
  // a draft.
  struct PrefilledWindow {
    std::vector<float> samples;
    std::vector<int> prompt_ids;
    std::vector<omni_common::KVCache> caches;
    std::vector<omni_common::KVCache> draft_caches;
  };
  // One chunk's prompt: the caches hold its beginning, and embeddings
  // [1, length, hidden] are the rest.
  struct ChunkPrompt {
    std::vector<omni_common::KVCache> caches;
    std::vector<omni_common::KVCache> draft_caches;
    mlx::core::array embeddings;
  };
  // Encodes the chunk's audio, taking the prefilled window when the chunk
  // begins with it.
  ChunkPrompt EncodePrompt(const std::vector<float> &samples,
                           const MossOptions &options) const;
  // Embeddings [1, length, hidden] of prompt_ids, whose audio tokens are the
  // samples'.
  mlx::core::array PromptEmbeddings(std::span<const float> samples,
                                    std::span<const int> prompt_ids) const;
  int AudioTokenCount(int sample_count) const;
  // The chunked prefill of the prompt and the first greedy token.
  omni_common::PrefilledSequence Prefill(ChunkPrompt prompt,
                                         const std::atomic<bool> &cancel) const;
  // Prefill with the draft's context over the prompt beside it.
  omni_common::DraftSequence
  PrefillWithDraft(ChunkPrompt prompt, int max_new_tokens,
                   const std::atomic<bool> &cancel) const;
  omni_common::TranscriptionResult
  TranscribeChunk(const std::vector<float> &samples, const MossOptions &options,
                  int max_new_tokens, double offset_seconds,
                  const std::atomic<bool> &cancel) const;
  // One row of a batched decode: a chunk's samples, where its timestamps
  // start, its token budget, and its request's options and cancel flag.
  struct DecodeRow {
    std::vector<float> samples;
    double offset_seconds = 0.0;
    int max_new_tokens = 0;
    const MossOptions *options = nullptr;
    const std::atomic<bool> *cancel = nullptr;
  };
  // Decodes the rows together, with the draft when there is one, each encoded
  // and prefilled alone; on_finished gets each row's index and outcome as soon
  // as it finishes.
  void DecodeRows(std::vector<DecodeRow> rows,
                  const BatchFinished &on_finished) const;
  // A final pass's chunks, decoded as rows of batches, in order.
  std::vector<omni_common::TranscriptionResult>
  TranscribeChunksTogether(const std::vector<AudioChunk> &chunks,
                           const MossOptions &options,
                           const std::atomic<bool> &cancel) const;
  MossTranscribeDiarize model_;
  MossText text_;
  std::optional<omni_common::DFlashDraft> draft_;
  int draft_bits_ = 0;
  // Written by PrefillWindow and taken by EncodePrompt, both on the worker's
  // one thread.
  mutable std::optional<PrefilledWindow> prefilled_window_;
};

// One request the worker may decode together with others. Called alone it
// transcribes serially; BatchableTranscriptionRunner finds it through
// std::function::target<BatchableTranscription>().
struct BatchableTranscription {
  const MossTranscriber *transcriber;
  std::vector<float> samples;
  MossOptions options;

  omni_common::TranscriptionResult
  operator()(const std::atomic<bool> &cancel) const {
    return transcriber->Transcribe(samples, options, cancel);
  }
};

// The worker's batching of consecutive BatchableTranscription requests,
// decoded together by their transcriber's TranscribeBatch.
omni_server::BatchRunner BatchableTranscriptionRunner();

} // namespace moss
