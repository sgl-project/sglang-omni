// SPDX-License-Identifier: Apache-2.0
// Native Cohere Transcribe 2 decoding.
#pragma once

#include <atomic>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cohere2/cohere2_model.h"
#include "common/transcription.h"

namespace cohere2_transcribe {

inline constexpr float kSilentPeak = 1e-3f;
inline constexpr float kModelWindowSeconds = 35.0f;

struct Cohere2Options {
  // As LanguageCode takes it.
  std::string language;
  // "verbatim" keeps fillers and false starts as spoken; "clean" drops them.
  std::string transcript_mode = "verbatim";
  // One budget the chunks share in order; zero gives each chunk the decoder's
  // context, so audio of any length is transcribed to its end.
  int max_new_tokens = 0;
  float temperature = 0.0f;
  // Longer audio is cut into chunks of at most this, as CutChunks cuts them.
  float chunk_duration_seconds = kModelWindowSeconds;
  // Note (khazic): of several chunks, one shorter than this is padded with
  // silence.
  float min_chunk_duration_seconds = 1.0f;
  // A chunk whose last 24 tokens use at most 3 ids stops, cut back to the
  // first copy of the repeating unit.
  bool stop_on_token_loop = true;

  void Validate() const;
};

// The code of one of the model's 14 languages, given as its ISO code or
// English name in any case, with a region suffix ignored and cn for zh. Empty
// for "" and "auto", which let the model detect the language; throws
// std::invalid_argument for any other language.
std::string LanguageCode(const std::string &language);

// The chunks audio longer than max_chunk_samples is decoded in: each cut at
// the quietest 100 ms of the 5 s before its limit, the last at least 4 s long.
// For a shorter limit each is at most a quarter of it.
std::vector<std::pair<size_t, size_t>>
CutChunks(const std::vector<float> &samples, size_t max_chunk_samples);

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
