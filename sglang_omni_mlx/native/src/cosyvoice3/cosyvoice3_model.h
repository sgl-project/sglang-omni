// SPDX-License-Identifier: Apache-2.0
// Fun-CosyVoice3 0.5B: a Qwen2 decoder that samples 25 Hz speech tokens after
// the text, the DiT flow that turns them into mel frames, and the HiFT
// vocoder that turns those into 24 kHz samples.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/campplus.h"
#include "common/dflash_draft.h"
#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "common/text.h"
#include "common/tokenizer.h"
#include "cosyvoice3/cosyvoice3_audio.h"
#include "cosyvoice3/cosyvoice3_vocoder.h"
#include "mlx/mlx.h"

namespace cosyvoice3 {

inline constexpr int kSpeechTokenSize = 6561;
inline constexpr int kTotalSpeechVocabularySize = kSpeechTokenSize + 200;
inline constexpr int kSosTokenId = kSpeechTokenSize;
inline constexpr int kTaskTokenId = kSpeechTokenSize + 2;
// The most speech tokens one request generates: 2048 tokens, 82 seconds.
inline constexpr int kMaxSpeechTokens = 2048;
// The decoder's context: SOS, text, TASK and speech tokens.
inline constexpr int kMaxContextTokens = 32768;
// The recent speech tokens a sampled token must not repeat, else it is drawn
// again from the whole distribution without it.
inline constexpr int kRepetitionWindow = 10;
inline constexpr float kGreedyTemperature = 1e-6f;

// The sampler's settings; the defaults are the CUDA server's.
struct SamplingOptions {
  // Below 1e-6 samples greedily.
  float temperature = 0.7f;
  float top_p = 0.8f;
  // -1 keeps every token.
  int top_k = 20;
  float repetition_penalty = 1.21f;
  uint64_t seed = 0;
  // At most this many speech tokens, else 20 per target text token.
  std::optional<int> max_new_tokens;
};

// One request's text: the target, and the instruction that styles it or the
// reference audio's transcript (not both).
struct SpeechText {
  std::string text;
  std::optional<std::string> instructions;
  std::optional<std::string> reference_text;
};

// A reference recording at the rates its two encoders take.
struct ReferenceAudio {
  std::vector<float> samples_16k;
  std::vector<float> samples_24k;
};

// What a reference recording conditions: its speech tokens (the LLM's speech
// prompt when its transcript is given), and the flow's prompt, its tokens
// trimmed to half its mel frames, mel [1, 2 * flow tokens, 80] and speaker
// embedding [1, 192].
struct Reference {
  std::vector<int> speech_tokens;
  std::vector<int> flow_tokens;
  mlx::core::array prompt_mel;
  mlx::core::array speaker_embedding;
};

struct GeneratedSpeech {
  // As sampled, before silent runs are trimmed.
  std::vector<int> speech_tokens;
  omni_common::FinishReason finish_reason = omni_common::FinishReason::kStop;
  omni_common::DraftStatistics draft_statistics;
};

class CosyVoice3DSparkDraft;

class CosyVoice3Model {
public:
  explicit CosyVoice3Model(const std::filesystem::path &model_directory,
                           const omni_common::DraftOptions &draft = {});
  ~CosyVoice3Model();
  CosyVoice3Model(const CosyVoice3Model &) = delete;
  CosyVoice3Model &operator=(const CosyVoice3Model &) = delete;

  // The prompt's text token ids, then the target text's.
  std::pair<std::vector<int>, std::vector<int>>
  EncodeText(const SpeechText &text) const;

  // Encodes a reference recording; throws std::invalid_argument for audio
  // too short to give a speech token.
  Reference EncodeReference(const ReferenceAudio &audio) const;

  // Samples speech tokens after the text ids and the prompt speech tokens;
  // calls on_token with each one and throws GenerationCancelled once
  // cancel is set.
  GeneratedSpeech Generate(const std::vector<int> &prompt_text_ids,
                           const std::vector<int> &target_text_ids,
                           const std::vector<int> &prompt_speech_tokens,
                           const SamplingOptions &options,
                           const std::atomic<bool> &cancel,
                           const std::function<void(int)> &on_token) const;

  // Float32 samples of speech tokens in the reference's voice, or with no
  // speaker without one; calls on_step before each flow step and before the
  // vocoder, which may throw to stop it.
  mlx::core::array Vocode(const std::vector<int> &speech_tokens,
                          const std::optional<Reference> &reference,
                          const std::function<void()> &on_step) const;
  // Vocode's two halves: the flow's mel [1, 80, frames], and its samples.
  mlx::core::array Mel(const std::vector<int> &speech_tokens,
                       const std::optional<Reference> &reference,
                       const std::function<void()> &on_step) const;
  mlx::core::array Samples(const mlx::core::array &mel) const;

  // Logits [1, 1, 6761] after embeddings [1, tokens, 896], appended to
  // caches.
  mlx::core::array
  ForwardEmbeddings(const mlx::core::array &embeddings,
                    std::vector<omni_common::KVCache> &caches) const;
  // [SOS, text, TASK, prompt speech] embeddings.
  mlx::core::array
  BuildPromptEmbeddings(const std::vector<int> &text_token_ids,
                        const std::vector<int> &prompt_speech_token_ids) const;
  // Includes the extended control-token vocabulary for teacher forcing.
  mlx::core::array
  SpeechEmbeddings(const std::vector<int> &speech_token_ids) const;
  std::vector<omni_common::KVCache> NewCaches() const;

private:
  // Ids of text with the checkpoint's special tokens split out.
  std::vector<int> Encode(const std::string &text) const;

  omni_common::Checkpoint checkpoint_;
  omni_common::Qwen3Decoder decoder_;
  std::unique_ptr<omni_common::Tokenizer> tokenizer_;
  Flow flow_;
  Hift hift_;
  omni_common::CamPlusEncoder speaker_encoder_;
  // Note (Minyi Tang): the speech tokenizer's 1 GB of weights are loaded for
  // each EncodeReference and freed after it, so a server that clones no new
  // voice does not hold them.
  std::filesystem::path speech_tokenizer_directory_;
  std::unique_ptr<CosyVoice3DSparkDraft> draft_;
};

// Speech tokens the language model samples after prompt_embeddings [1,
// length, hidden]: decoder is its Qwen2 layers, checkpoint holds its
// speech_embedding, model.norm and llm_decoder. A stop is suppressed before
// min_tokens tokens and at most max_tokens are sampled; with a draft, each
// round verifies the draft's block. Calls on_token with each token and throws
// GenerationCancelled once cancel is set.
GeneratedSpeech DecodeSpeechTokens(const omni_common::Qwen3Decoder &decoder,
                                   const omni_common::Checkpoint &checkpoint,
                                   const mlx::core::array &prompt_embeddings,
                                   const SamplingOptions &options,
                                   int min_tokens, int max_tokens,
                                   const CosyVoice3DSparkDraft *draft,
                                   const std::atomic<bool> &cancel,
                                   const std::function<void(int)> &on_token);

// Draw one token from a vector of temperature-scaled, masked logits.
mlx::core::array SampleScaledLogits(const mlx::core::array &scaled_logits,
                                    const mlx::core::array &random_key);

// The distributions [k + 1, 6761] the sampler draws each token of a draft
// block from, after target_logits [k + 1, 6761]: row j follows the anchor,
// the committed_count-th token, and the proposals [k] before j, which join
// seen [6761] and recent [kRepetitionWindow].
mlx::core::array BlockTargetProbabilities(const mlx::core::array &target_logits,
                                          const mlx::core::array &proposed,
                                          const mlx::core::array &seen,
                                          const mlx::core::array &recent,
                                          int committed_count, int min_tokens,
                                          const SamplingOptions &options);

struct BlockVerification {
  // Whether each proposal [k] is accepted, bool.
  mlx::core::array accepted;
  // The token [k + 1], int32, committed at each row when its proposal is
  // rejected, or at the last row after every proposal is accepted.
  mlx::core::array tokens;
};

// Speculative rejection sampling: accepts each proposal x [k], drawn from
// draft_probabilities [k, 6761], with probability min(1, p(x) / q(x)) under
// target_probabilities [k + 1, 6761], draws each row's replacement from
// max(p - q, 0), and the last row's token from p.
BlockVerification RejectionSample(const mlx::core::array &target_probabilities,
                                  const mlx::core::array &draft_probabilities,
                                  const mlx::core::array &proposed,
                                  const mlx::core::array &random_key);

// Verifies the draft's proposals [k], drawn after draft_logits [k, 6761]
// scaled by the temperature, against target_logits [k + 1, 6761] on the GPU,
// so that the committed tokens are distributed as plain decoding's; a greedy
// request accepts the proposals equal to the target's argmax.
BlockVerification VerifyDraftBlock(
    const mlx::core::array &target_logits, const mlx::core::array &draft_logits,
    const mlx::core::array &proposed, const mlx::core::array &seen,
    const mlx::core::array &recent, int committed_count, int min_tokens,
    const SamplingOptions &options, const mlx::core::array &random_key);

// The reference recording in WAV bytes at both encoders' rates; throws
// std::invalid_argument for audio it cannot take.
ReferenceAudio ReadReferenceAudio(std::string_view wav_bytes);

// Speech tokens with every run of more than five silent tokens cut to five.
std::vector<int> TrimSilentRuns(const std::vector<int> &speech_tokens);

} // namespace cosyvoice3
