// SPDX-License-Identifier: Apache-2.0
// Native Cohere Transcribe 2 decoding.
#pragma once

#include <atomic>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "cohere2/cohere2_model.h"
#include "common/transcription.h"

namespace cohere2_transcribe {

inline constexpr float kSilentPeak = 1e-3f;
inline constexpr float kModelWindowSeconds = 35.0f;

struct Cohere2Options {
  // An ISO code or an English name of one of the model's 14 languages; empty,
  // "auto" or any other language lets the model detect it (<|unklang|>).
  std::string language;
  // "verbatim" keeps fillers and false starts as spoken; "clean" drops them.
  std::string transcript_mode = "verbatim";
  // One budget shared by every chunk; zero is the decoder's context.
  int max_new_tokens = 0;
  float temperature = 0.0f;
  // Longer audio is cut into chunks of at most this, at the quietest 100 ms in
  // the 5 s before each limit, as the reference does at 35 s.
  float chunk_duration_seconds = kModelWindowSeconds;
  // Note (khazic): of several chunks, one shorter than this is padded with
  // silence.
  float min_chunk_duration_seconds = 1.0f;
  // A chunk whose last 24 tokens use at most 3 ids stops, cut back to the
  // first copy of the repeating unit.
  bool stop_on_token_loop = true;

  void Validate() const;
};

class Cohere2Transcriber {
public:
  // Reads the checkpoint and tokenizer.json; the model's weights in dtype,
  // its encoder layers in encoder_bits when not 0 (Cohere2Model).
  explicit Cohere2Transcriber(const std::filesystem::path &model_directory,
                              mlx::core::Dtype dtype = mlx::core::float16,
                              int encoder_bits = 0);

  omni_common::TranscriptionResult
  Transcribe(const std::vector<float> &samples, const Cohere2Options &options,
             const std::atomic<bool> &cancel) const;

  // The language code the prompt takes ("" for the model's detection).
  static std::string LanguageCode(const std::string &language);
  // [decoder start, <|startofcontext|>, <|startoftranscript|>, <|pnc|>,
  // <|verbatim|> or <|clean|>, <|language|> or <|unklang|>], as the official
  // chat template writes it (always <|pnc|>); throws
  // std::invalid_argument for another transcript mode.
  std::vector<int> PromptIds(const Cohere2Options &options) const;
  // Text of generated ids: special tokens dropped, ▁ as a space, byte
  // fallback pieces as their bytes, surrounding spaces stripped.
  std::string DecodeText(const std::vector<int> &token_ids) const;

  const Cohere2Model &model() const { return model_; }

private:
  struct ChunkResult {
    std::vector<int> token_ids;
    bool reached_token_limit = false;
  };

  // Each chunk's generated ids, the chunks decoded as rows of one batch.
  std::vector<ChunkResult>
  TranscribeChunks(const std::vector<std::vector<float>> &chunks,
                   const std::vector<int> &prompt_ids, int max_new_tokens,
                   float temperature, bool stop_on_token_loop,
                   const std::atomic<bool> &cancel) const;
  int TokenId(const std::string &content) const;

  Cohere2Model model_;
  // Each id's piece, and whether it is a special token decoding drops.
  std::vector<std::string> pieces_;
  std::vector<bool> is_special_;
  std::unordered_map<std::string, int> ids_by_piece_;
  // Byte fallback values, or -1 for a whole piece.
  std::vector<int> byte_values_;
};

} // namespace cohere2_transcribe
