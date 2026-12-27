// SPDX-License-Identifier: Apache-2.0
#include "nemotron/nemotron_transcriber.h"

#include <algorithm>

#include "common/swift_port.h"
#include "common/text.h"
#include "common/transcription.h"

namespace nemotron {

namespace {

constexpr const char *kWordMarker = "\xE2\x96\x81"; // U+2581
} // namespace

NemotronTranscriber::NemotronTranscriber(
    const std::filesystem::path &model_directory)
    : model_(model_directory) {
  for (const std::string &piece : model_.vocabulary()) {
    std::string text = piece;
    for (size_t marker = text.find(kWordMarker); marker != std::string::npos;
         marker = text.find(kWordMarker, marker + 1)) {
      text.replace(marker, std::string(kWordMarker).size(), " ");
    }
    standalone_spaces_.push_back(omni_common::ContainsStandaloneSpace(text));
    token_texts_.push_back(text);
    const bool language_tag = piece.size() > 1 && piece.front() == '<' &&
                              piece.back() == '>' &&
                              omni_common::Contains(piece, "-");
    const bool control = piece.size() > 3 && piece.rfind("<|", 0) == 0 &&
                         piece.compare(piece.size() - 2, 2, "|>") == 0;
    special_tokens_.push_back(language_tag || control || piece == "<unk>" ||
                              piece == "<pad>");
  }
}

bool NemotronTranscriber::IsSpecialToken(int token_id) const {
  return token_id >= 0 && token_id < static_cast<int>(special_tokens_.size()) &&
         special_tokens_[token_id];
}

const std::string &NemotronTranscriber::TokenText(int token_id) const {
  return token_texts_.at(token_id);
}

bool NemotronTranscriber::HasStandaloneSpace(int token_id) const {
  return standalone_spaces_.at(token_id);
}

omni_common::TranscriptionResult
NemotronTranscriber::Transcribe(const std::vector<float> &samples,
                                const NemotronOptions &options,
                                const std::atomic<bool> &cancel) const {
  NemotronStream stream(*this, options);
  stream.Finish(samples, cancel);
  return stream.Result();
}

NemotronStream::NemotronStream(const NemotronTranscriber &transcriber,
                               const NemotronOptions &options)
    : transcriber_(transcriber), language_(options.language),
      decoder_(transcriber.model(),
               transcriber.model().PromptIndex(options.language),
               options.chunk_frames.value_or(
                   transcriber.model().native_chunk_frames())) {}

void NemotronStream::Append(const std::vector<float> &samples,
                            const std::atomic<bool> &cancel) {
  decoder_.Append(samples, cancel);
}

void NemotronStream::Finish(const std::vector<float> &samples,
                            const std::atomic<bool> &cancel) {
  decoder_.Append(samples, cancel);
  decoder_.Finish(cancel);
}

std::vector<NemotronStream::Token> NemotronStream::Tokens() const {
  std::vector<Token> tokens;
  for (const omni_common::TransducerToken &token : decoder_.tokens()) {
    if (!transcriber_.IsSpecialToken(token.id)) {
      tokens.push_back({transcriber_.TokenText(token.id),
                        transcriber_.HasStandaloneSpace(token.id),
                        token.frame * transcriber_.frame_seconds()});
    } else {
    }
  }
  return tokens;
}

std::string NemotronStream::Text() const {
  std::string text;
  for (const Token &token : Tokens()) {
    text += token.text;
  }
  return swift_port::TrimWhitespace(text, true);
}

omni_common::TranscriptionResult NemotronStream::Result() const {
  const double frame_seconds = transcriber_.frame_seconds();
  const std::vector<Token> tokens = Tokens();
  omni_common::TranscriptionResult result;
  result.text = Text();
  result.language = language_;
  result.generated_token_count = static_cast<int>(tokens.size());
  result.finish_reason = omni_common::FinishReason::kStop;
  // Note (Dayuxiaoshui): a sentence closes on ! ? and their CJK forms, or on a
  // period that ends the transcript or precedes a word boundary.
  std::string sentence;
  double sentence_start = 0.0;
  for (size_t index = 0; index < tokens.size(); ++index) {
    const Token &token = tokens[index];
    if (sentence.empty()) {
      sentence_start = token.start_seconds;
    } else {
    }
    sentence += token.text;
    const bool closes =
        omni_common::Contains(token.text, "!") ||
        omni_common::Contains(token.text, "?") ||
        omni_common::Contains(token.text, "\xE3\x80\x82") || // 。
        omni_common::Contains(token.text, "\xEF\xBC\x9F") || // ？
        omni_common::Contains(token.text, "\xEF\xBC\x81") || // ！
        (omni_common::Contains(token.text, ".") &&
         (index + 1 == tokens.size() ||
          tokens[index + 1].has_standalone_space));
    if (closes || index + 1 == tokens.size()) {
      result.segments.push_back(
          {sentence_start, token.start_seconds + frame_seconds, "", sentence});
      sentence.clear();
    } else {
    }
  }
  return result;
}

} // namespace nemotron
