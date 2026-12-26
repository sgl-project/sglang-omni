// SPDX-License-Identifier: Apache-2.0
// MOSS-Transcribe-Diarize's request options, prompt with time markers, chunks
// of long audio, stop rules and timestamped speaker segments, which do not
// depend on the inference engine.
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/generation.h"
#include "common/tokenizer.h"
#include "common/transcription.h"

namespace moss {

inline constexpr float kMinChunkDurationSeconds = 1.0f;
// The longest audio that independent_chunks leaves whole.
inline constexpr float kIndependentWholeSeconds = 65.0f;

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
};

// Generated ids of a chunk, why decoding stopped, and how much of its prompt
// was prefilled ahead.
struct ChunkOutput {
  // Of the chunk's audio.
  int sample_count = 0;
  std::vector<int> output_ids;
  omni_common::FinishReason finish_reason = omni_common::FinishReason::kLength;
  int reused_prompt_token_count = 0;
};

class MossText {
public:
  MossText(const std::filesystem::path &model_directory, int audio_token_id);

  std::vector<int> PromptIds(int audio_token_count,
                             const std::optional<std::string> &prompt) const;
  // The tokens of the request's guessed_text, at most max_new_tokens.
  std::vector<int> GuessedIds(const MossOptions &options,
                              int max_new_tokens) const;
  // Appends the token to the output; true once the chunk is finished.
  bool Commit(ChunkOutput &output, int token_id, const MossOptions &options,
              int max_new_tokens) const;
  omni_common::TranscriptionResult
  ChunkResult(const ChunkOutput &output, double offset_seconds,
              const omni_common::DraftStatistics &draft_statistics) const;

private:
  // Whether the last kTagLoopTokens decode to tags alone, checked every
  // kTagLoopCheckTokens.
  bool IsTagLoop(const std::vector<int> &output_ids) const;
  // The number of ids through the first of the copies at the end, or all of
  // them if the end does not repeat.
  size_t CountWithoutRepeats(std::vector<int> output_ids) const;
  std::vector<int> AudioSpanIds(int audio_token_count) const;

  int audio_token_id_;
  omni_common::Tokenizer tokenizer_;
  std::vector<int> digit_token_ids_;
  // The tokens before the digits of a speaker label.
  std::vector<int> speaker_token_ids_;
  int end_of_text_id_ = 0;
  int im_end_id_ = 0;
  float audio_tokens_per_second_ = 12.5f;
  int time_marker_every_seconds_ = 5;
  bool enable_time_marker_ = true;
};

// Throws std::invalid_argument for a prompt with more than one audio
// placeholder, so the server can reject it before decoding.
void ValidatePrompt(const std::optional<std::string> &prompt);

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

// The token budget per chunk of a final pass.
int FinalMaxNewTokens(size_t sample_count, const MossOptions &options);
// The samples, followed by silence up to min_samples.
std::vector<float> PaddedTo(std::vector<float> samples, size_t min_samples);

// A part of a recording and the token budget of its transcription.
struct AudioChunk {
  std::vector<float> samples;
  double offset_seconds = 0.0;
  int max_new_tokens = 0;
};

// The chunks of a final pass, cut at quiet points: of at most
// chunk_duration_seconds, or as independent_chunks says.
std::vector<AudioChunk> FinalPassChunks(const std::vector<float> &samples,
                                        const MossOptions &options,
                                        float chunk_duration_seconds);
// The transcription of a recording from its chunks', the texts joined with
// line breaks.
omni_common::TranscriptionResult
JoinChunks(const std::vector<omni_common::TranscriptionResult> &results);

} // namespace moss
