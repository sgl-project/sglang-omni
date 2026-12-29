// SPDX-License-Identifier: Apache-2.0
// GPT-SoVITS end to end: text and a reference recording to a waveform, the
// sentences of a long text generated and decoded in batches and sent in
// order.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common/generation.h"
#include "gpt_sovits/gpt_sovits_checkpoint.h"
#include "gpt_sovits/gpt_sovits_decoder.h"
#include "gpt_sovits/gpt_sovits_semantic.h"
#include "gpt_sovits/gpt_sovits_text.h"

namespace gpt_sovits {

// Semantic tokens a request may generate: one hour at 25 a second.
inline constexpr int kMaxRequestSemanticTokens = 90000;

// What MLX may keep of freed buffers, which the batches of a long text seldom
// reuse, for a program to set before it synthesizes.
inline constexpr size_t kCacheLimitBytes = 2ULL * 1024 * 1024 * 1024;

struct SynthesisRequest {
  std::string text;
  TextLanguage language = TextLanguage::kChinese;
  // Off, the whole text is synthesized as one segment.
  bool split_sentences = true;
  // The reference recording's WAV file and its transcript.
  std::string reference_wav;
  std::string reference_text;
  SemanticSampling sampling;
  uint64_t seed = 0;
  int max_new_tokens = kMaxRequestSemanticTokens;
  DecodeOptions decode;
  // Sends the sentences in order as they are decoded, the first on its own;
  // otherwise all audio is sent once the whole text is generated.
  bool stream = false;
};

// Where a synthesis spent its time, in seconds.
struct StageSeconds {
  // The reference recording and its transcript; near zero for a voice already
  // prepared.
  double voice = 0.0;
  // Until the text's features are queued on the GPU.
  double frontend = 0.0;
  // Without the sentences read or decoded while others are generated.
  double semantic = 0.0;
  double decode = 0.0;
  // From the start to the first samples sent.
  double first_audio = 0.0;
};

struct SynthesisResult {
  omni_common::FinishReason finish_reason = omni_common::FinishReason::kStop;
  // Of the sentences read, which stops once max_new_tokens is spent.
  size_t prompt_token_count = 0;
  int completion_token_count = 0;
  StageSeconds seconds;
};

// A request's text as the model reads it.
struct PreparedText {
  // Each ready for the text frontend.
  std::vector<std::string> sentences;
  std::string transcript;
};

// Throws std::invalid_argument for text or a transcript the model cannot read,
// which a server checks before the request waits for the model.
PreparedText PrepareText(const SynthesisRequest &request);

struct ModelOptions {
  // The dictionaries the build generates; gpt_sovits_text_data beside the
  // running program when empty.
  std::filesystem::path text_data_directory;
  bool use_half_precision = true;
  // Bits of each weight of the text-to-semantic layers in half precision:
  // kSemanticQuantizedBits or 16, which is float16.
  int semantic_bits = kSemanticQuantizedBits;
  // Sentences generated together, and decoded together; 0 picks the model's
  // default.
  int max_semantic_batch = 0;
  int max_decode_batch = 0;
};

// The value of --semantic-bits. Throws std::invalid_argument for a width the
// model does not take.
int ParseSemanticBits(const std::string &value);

class GptSovitsModel {
public:
  GptSovitsModel(const std::filesystem::path &model_directory,
                 const ModelOptions &options);
  ~GptSovitsModel();

  SoVITSVersion version() const;
  int sample_rate() const;
  // The decode settings a request starts from: V5's steps and guidance, the
  // v2 family's noise.
  DecodeOptions default_decode_options() const;

  // Synthesizes request, calling send with consecutive float samples at
  // sample_rate() and check between steps, which may throw to cancel. Throws
  // std::invalid_argument for text or audio it cannot use. A stream throws it
  // after its first send only for a later sentence with a number or a
  // character that cannot be read out.
  SynthesisResult
  Synthesize(const SynthesisRequest &request,
             const std::function<void(std::vector<float>)> &send,
             const std::function<void()> &check) const;

private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace gpt_sovits
