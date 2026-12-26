// SPDX-License-Identifier: Apache-2.0
// Qwen3-ASR's request options, prompt, stop rules and output text, which do not
// depend on the inference engine.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/generation.h"
#include "common/tokenizer.h"
#include "common/transcription.h"
#include "common/wav.h"
#include "qwen3_asr/qwen3_audio.h"

namespace qwen3_asr {

// The longest audio decoded as one prompt, above the longest corpus clip: on
// 10 to 15 minutes the model can repeat a sentence until its tokens run out,
// or drop speech.
inline constexpr size_t kMaxChunkSamples = 120 * omni_common::kSampleRate;
// A realtime segment or a chunk of longer audio whose peak is below this is not
// decoded, as the model writes words for silence.
inline constexpr float kSilentPeak = 1e-3f;

struct TranscriptionOptions {
  std::optional<std::string> language;
  std::optional<std::string> context;
  std::optional<int> max_new_tokens;
  bool stop_at_end_of_text = false;
  // Stops decoding at a greedy token loop and keeps one copy of its unit; the
  // HTTP server turns it on when a request leaves it out.
  bool stop_on_token_loop = false;
  // Divides the logits of tokens already generated (multiplies them when
  // negative); 1 turns it off.
  float repetition_penalty = 1.0f;
  AudioLayout layout = AudioLayout::kReference;
  // Realtime refreshes continue from text already shown, as ids and text.
  std::vector<int> prefix_token_ids;
  std::string prefix_text;
  // Tokens likely to come next (a realtime refresh's previous text after the
  // prefix, or a Final's live preview), checked in the prompt's pass and kept
  // while greedy decoding agrees; those past the token budget are left out.
  std::vector<int> guessed_token_ids;
};

// The canonical prompt name for a Qwen3-ASR language code or name. Like
// Voxt's Swift port, a name outside the table is used as given; blank is none.
std::optional<std::string> NormalizeLanguage(const std::string &language);

// Text already shown, split where a realtime refresh continues from it.
struct RetainedText {
  std::vector<int> prefix_ids;
  std::string prefix_text;
  // The tokens after the prefix, which may still change.
  std::vector<int> rest_ids;
};

// Generated ids of a decode and why it stopped.
struct DecodedOutput {
  std::vector<int> token_ids;
  omni_common::FinishReason finish_reason = omni_common::FinishReason::kLength;
  bool stopped_on_token_loop = false;
};

class Qwen3ASRText {
public:
  explicit Qwen3ASRText(const std::filesystem::path &model_directory);

  int audio_pad_id() const { return audio_pad_id_; }
  int end_of_text_id() const { return end_of_text_id_; }

  std::vector<int> PromptIds(int audio_token_count,
                             const TranscriptionOptions &options) const;
  // The prompt's tokens before the audio.
  std::vector<int> HeadIds(const TranscriptionOptions &options) const;
  // Text already shown minus its last tokens, cut back to whole characters.
  RetainedText RetainedPrefix(const std::string &text,
                              int rollback_token_count) const;
  // note (chenye): an auto-language decode generates the language header
  // as well as the transcript. Propose both without adding them to the prompt.
  std::vector<int> AutoLanguageGuesses(const std::string &language,
                                       const std::string &text) const;
  // The token budget: the request's, else one that grows with the audio.
  static int MaxNewTokens(size_t sample_count,
                          const TranscriptionOptions &options);
  // Appends the token to the output; true once the output is complete.
  bool Commit(DecodedOutput &output, int token_id,
              const TranscriptionOptions &options, int max_new_tokens) const;
  // The result for a complete output; a stop on a token loop keeps one copy
  // of the looping unit.
  omni_common::TranscriptionResult FinishedResult(
      const DecodedOutput &output, const TranscriptionOptions &options,
      const omni_common::DraftStatistics &draft_statistics = {}) const;

private:
  bool IsStopToken(int token_id, const TranscriptionOptions &options) const;
  std::pair<std::string, std::optional<std::string>>
  SplitOutput(const std::vector<int> &output_ids,
              const TranscriptionOptions &options) const;

  omni_common::Tokenizer tokenizer_;
  int audio_pad_id_;
  int end_of_text_id_;
  int im_end_id_;
  std::vector<int> asr_text_ids_;
};

// Audio over kMaxChunkSamples cut at quiet points into chunks transcribed one
// by one, the silent ones left out; their texts are joined, they share
// max_new_tokens, and the guesses go unused.
omni_common::TranscriptionResult TranscribeInChunks(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    const std::function<omni_common::TranscriptionResult(
        const std::vector<float> &, const TranscriptionOptions &)>
        &transcribe_chunk);

} // namespace qwen3_asr
