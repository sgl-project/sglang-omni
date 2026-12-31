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
#include "common/tokenizer.h"
#include "common/transcription.h"
#include "common/worker.h"
#include "moss/moss_model.h"

namespace moss {

struct MossOptions {
  // The task instruction; blank is the model's default diarization prompt.
  std::optional<std::string> prompt;
  // Note (Dayuxiaoshui): unset or zero is Voxt's final-pass budget for the
  // audio's duration, applied per chunk; with independent_chunks it is each
  // chunk's own.
  std::optional<int> max_new_tokens;
  // Note (Dayuxiaoshui): decoding always stops at <|im_end|>; these add the
  // checks Voxt's Swift port always applied.
  bool stop_at_end_of_text = false;
  bool stop_on_token_loop = false;
  // Cuts audio over 65 s into chunks of at most 60 s decoded side by side,
  // which is faster, but each chunk numbers its speakers anew: for a caller
  // that wants the words only.
  bool independent_chunks = false;
  // Text the audio likely holds, such as a live preview's without its tags.
  // Only what greedy decoding also writes is kept, so it changes the time and
  // not the output. Read with the draft loaded, for audio decoded as one chunk.
  std::string guessed_text;
  // Leaves the prefilled window for the next transcription too: this one is
  // provisional.
  bool keeps_prefilled_window = false;
  // Realtime: decode the samples as one window that starts this far into the
  // session, without chunking or padding.
  std::optional<double> window_offset_seconds;
  // Prefills [S01] to reduce unwanted translation of short Mandarin and
  // mixed Mandarin-English dictation. With DFlash, draft proposals and preview
  // guesses also account for speaker tags.
  bool prime_plain_text = false;
};

// Token ids used to steer DFlash draft proposals for speaker-prefixed
// plain-text dictation.
struct PlainSpeakerTagTokens {
  int open_id = -1;
  int zero_digit_id = -1;
  int default_digit_id = -1;
  int alternate_digit_id = -1;
  int close_id = -1;
  int space_anchor_id = -1;
  std::vector<int> comma_anchor_ids;
  std::vector<int> digit_ids;

  bool IsValid() const {
    return open_id >= 0 && zero_digit_id >= 0 && default_digit_id >= 0 &&
           alternate_digit_id >= 0 && close_id >= 0;
  }
};

// Tracks completed [S0<digit>] tags across committed tokens and produces
// MOSS's draft-only proposal override for bare-space and comma anchors.
class PlainSpeakerTagProposer {
public:
  explicit PlainSpeakerTagProposer(const PlainSpeakerTagTokens &tokens);

  omni_common::DraftProposalOverride
  NextProposal(int anchor_id, std::span<const int> committed_ids);

  int last_speaker_digit_id() const { return last_speaker_digit_id_; }

private:
  PlainSpeakerTagTokens tokens_;
  int last_speaker_digit_id_ = -1;
  size_t scanned_token_count_ = 0;
};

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
  std::vector<int> PromptIds(int audio_token_count,
                             const std::optional<std::string> &prompt,
                             bool prime_plain_text) const;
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
  // Generated ids of a chunk, why decoding stopped, and how much of its prompt
  // was prefilled ahead.
  struct ChunkOutput {
    std::vector<int> output_ids;
    omni_common::FinishReason finish_reason =
        omni_common::FinishReason::kLength;
    int reused_prompt_token_count = 0;
  };
  // Whether the last kTagLoopTokens decode to tags alone, checked every
  // kTagLoopCheckTokens.
  bool IsTagLoop(const std::vector<int> &output_ids) const;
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
  // Appends the token to the output; true once the chunk is finished.
  bool Commit(ChunkOutput &output, int token_id, const MossOptions &options,
              int max_new_tokens) const;
  omni_common::TranscriptionResult
  ChunkResult(const ChunkOutput &output, int sample_count,
              double offset_seconds,
              const omni_common::DraftStatistics &draft_statistics) const;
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
  TranscribeChunksTogether(const std::vector<std::vector<float>> &chunks,
                           const std::vector<double> &offsets_seconds,
                           const MossOptions &options,
                           const std::atomic<bool> &cancel) const;
  std::vector<int> AudioSpanIds(int audio_token_count) const;

  MossTranscribeDiarize model_;
  std::optional<omni_common::DFlashDraft> draft_;
  int draft_bits_ = 0;
  omni_common::Tokenizer tokenizer_;
  std::vector<int> digit_token_ids_;
  int end_of_text_id_ = 0;
  int im_end_id_ = 0;
  float audio_tokens_per_second_ = 12.5f;
  int time_marker_every_seconds_ = 5;
  bool enable_time_marker_ = true;
  // Written by PrefillWindow and taken by EncodePrompt, both on the worker's
  // one thread.
  mutable std::optional<PrefilledWindow> prefilled_window_;
  std::optional<mlx::core::array> plain_draft_timestamp_bias_;
  PlainSpeakerTagTokens plain_speaker_tag_tokens_;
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

// Throws std::invalid_argument for a prompt with more than one audio
// placeholder, so the server can reject it before decoding.
void ValidatePrompt(const std::optional<std::string> &prompt);

// Renders the chat prompt carrying <|audio_pad|> for PromptIds, appending
// [S01] to the assistant turn when prime_plain_text is true and prompt is not
// already a raw template containing <|audio_pad|>.
std::string RenderMossPrompt(const std::optional<std::string> &prompt,
                             bool prime_plain_text);

// Splits guessed text for a speaker-prefixed plain-text prompt around [S<digit>
// boundaries (with a leading space for ASCII starts) so re-encoding emits
// MOSS's native [S token id rather than BPE-merged punctuation+bracket pairs.
std::vector<std::string> SplitPlainTextGuessPieces(std::string_view text);

// Whether text holds timestamp and speaker tags alone, whole or cut: the
// decoder counting them up over sound that is not speech.
bool IsTagsOnly(std::string_view text);
// Timestamp tags [12.34] shifted by offset_seconds, printed with 2 decimals.
std::string OffsetTimestampTags(const std::string &text, double offset_seconds);
// [start][Sxx]text[end] segments; one unlabelled segment spanning the audio
// when none parse.
std::vector<omni_common::SpeakerSegment> ParseSegments(const std::string &text,
                                                       double duration_seconds,
                                                       double offset_seconds);

} // namespace moss
