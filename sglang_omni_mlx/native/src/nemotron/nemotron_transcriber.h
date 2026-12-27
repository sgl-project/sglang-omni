// SPDX-License-Identifier: Apache-2.0
// Nemotron 3.5 ASR transcription as Voxt's Swift port runs it: one
// cache-aware streaming loop for both the Final pass and live sessions,
// greedy RNN-T decoding, and the vocabulary's text with sentence segments.
#pragma once

#include <atomic>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "common/transcription.h"
#include "nemotron/nemotron_decoder.h"
#include "nemotron/nemotron_model.h"

namespace nemotron {

struct NemotronOptions {
  // A prompt dictionary key such as "en-US"; unknown or none is the model's
  // default language.
  std::optional<std::string> language;
  // Encoder frames per chunk, 80 ms each; none is the native chunk.
  std::optional<int> chunk_frames;
};

class NemotronTranscriber;

// One audio stream decoded as it arrives: audio is encoded in whole chunks
// of mel frames that later audio can no longer change, and Finish flushes
// the rest, so every chunk sees the context one Transcribe of all the audio
// gives it, and the text matches up to rounding.
class NemotronStream {
public:
  NemotronStream(const NemotronTranscriber &transcriber,
                 const NemotronOptions &options);

  void Append(const std::vector<float> &samples,
              const std::atomic<bool> &cancel);
  // Appends the last samples and decodes everything left, tail included.
  void Finish(const std::vector<float> &samples,
              const std::atomic<bool> &cancel);

  // The transcript so far, trimmed as Swift trims it.
  std::string Text() const;
  omni_common::TranscriptionResult Result() const;

private:
  struct Token {
    std::string text;
    // A space that no combining mark attaches to, for sentence closing.
    bool has_standalone_space = false;
    double start_seconds = 0.0;
  };

  // Those with text.
  std::vector<Token> Tokens() const;

  const NemotronTranscriber &transcriber_;
  std::optional<std::string> language_;
  NemotronDecoder decoder_;
};

class NemotronTranscriber {
public:
  explicit NemotronTranscriber(const std::filesystem::path &model_directory);

  // The whole recording through the streaming loop; with no chunk_frames,
  // at the native chunk size, as Voxt's Swift port decodes its Final pass.
  // The audio goes in one block of chunks at a time, so memory stays flat
  // with length.
  omni_common::TranscriptionResult
  Transcribe(const std::vector<float> &samples, const NemotronOptions &options,
             const std::atomic<bool> &cancel) const;

  const NemotronModel &model() const { return model_; }
  // Seconds of audio per encoder frame.
  double frame_seconds() const { return model_.frame_seconds(); }
  bool IsSpecialToken(int token_id) const;
  // The token's text, its word marker read as a space.
  const std::string &TokenText(int token_id) const;
  bool HasStandaloneSpace(int token_id) const;

private:
  NemotronModel model_;
  std::vector<std::string> token_texts_;
  std::vector<bool> standalone_spaces_;
  std::vector<bool> special_tokens_;
};

} // namespace nemotron
