// SPDX-License-Identifier: Apache-2.0
// Cohere Transcribe transcription as Voxt's Swift port runs it: the task
// prompt, greedy decoding, energy-cut chunks for long audio and the
// SentencePiece decoding of the generated ids.
#pragma once

#include <atomic>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "cohere/cohere_model.h"
#include "common/swift_port.h"
#include "common/transcription.h"
#include "silero_vad/speech_segments.h"

namespace cohere_transcribe {

struct CohereOptions {
  // As CohereLanguageCode takes it; the model does not detect the language.
  std::string language = "en";
  // Punctuation and casing.
  bool use_punctuation = true;
  // One budget the chunks share in order; zero gives each chunk the decoder's
  // context, so audio of any length is transcribed to its end.
  int max_new_tokens = 0;
  // Zero decodes greedily.
  float temperature = 0.0f;
  // Longer audio is cut into chunks of about this, each at the quietest point
  // within 5 s of its end. Without it, chunks are at most the model's 35 s
  // window, and the last at least 4 s.
  std::optional<float> chunk_duration_seconds;
  // Shorter chunks are padded with silence.
  float min_chunk_duration_seconds = 1.0f;
  // Long audio cut at speech with this Silero VAD instead of at the quietest
  // point, as Voxt's voice-activity strategy does; no speech is no text.
  const silero_vad::SileroVAD *voice_activity_detector = nullptr;
  silero_vad::SpeechSegmentConfig speech_segments;
};

class CohereTranscriber {
public:
  // Reads the checkpoint, tokenizer.model and tokenizer_config.json.
  explicit CohereTranscriber(const std::filesystem::path &model_directory);

  omni_common::TranscriptionResult
  Transcribe(const std::vector<float> &samples, const CohereOptions &options,
             const std::atomic<bool> &cancel) const;

private:
  // Text of generated ids: special ids dropped, SentencePiece pieces joined.
  std::string DecodeText(const std::vector<int> &token_ids) const;
  CohereModel model_;
  swift_port::SentencePieceVocabulary vocabulary_;
  std::map<std::string, int> special_token_ids_;
  // Added tokens, which decoding drops beside control and unused pieces.
  std::set<int> special_ids_;
  int end_of_text_id_ = 0;
};

} // namespace cohere_transcribe
