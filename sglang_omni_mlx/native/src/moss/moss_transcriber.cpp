// SPDX-License-Identifier: Apache-2.0
#include "moss/moss_transcriber.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>

#include "common/audio.h"
#include "common/audio_chunks.h"
#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/text.h"
#include "common/transcription.h"
#include "nlohmann/json.hpp"

namespace moss {

namespace mx = mlx::core;
using omni_common::DraftStatistics;
using omni_common::FinishReason;
using omni_common::GenerationCancelled;
using omni_common::IsTokenLoop;
using omni_common::kHopLength;
using omni_common::kSampleRate;
using omni_common::KVCache;
using omni_common::kWhisperWindowSampleCount;
using omni_common::PrefilledSequence;
using omni_common::SpeakerSegment;
using omni_common::StripUnicodeWhitespace;
using omni_common::TranscriptionResult;
using omni_common::WhisperWindowFeatures;

namespace {

constexpr const char *kAudioPad = "<|audio_pad|>";
constexpr const char *kAudioStart = "<|audio_start|>";
constexpr const char *kAudioEnd = "<|audio_end|>";
constexpr const char *kPlainSpeakerPrefix = "[S01]";
constexpr const char *kDefaultPrompt =
    "Transcribe the audio into text. Start each segment with the start "
    "timestamp and speaker label ([S01], [S02], [S03], ...), write the "
    "corresponding spoken content, and end each segment with the ending "
    "timestamp to clearly mark the segment range.";
// Note (Dayuxiaoshui): with the 10 ms hop and the adaptor's frame merge, this
// stride sets how many samples make one audio token.
constexpr int kWhisperEncoderStride = 2;
constexpr int kPrefillStepTokens = 2048;
constexpr int kEncoderLengthStepSamples =
    kDenseFrameStep * kWhisperEncoderStride * kHopLength;
// The silence a shorter window carries after its audio, rounded up to a whole
// second; EncodeAudio extends it to 30 s.
constexpr int kWindowSilenceSeconds = 1;
// Note (Dayuxiaoshui): Voxt's final-pass budget, 28 tokens per second of
// audio plus headroom, clamped.
constexpr double kDefaultTokensPerAudioSecond = 28.0;
constexpr int kDefaultExtraTokens = 64;
// About eight empty segments. A transcript has words well inside that.
constexpr size_t kTagLoopTokens = 128;
constexpr size_t kTagLoopCheckTokens = 16;
constexpr int kDefaultMinTokens = 256;
constexpr int kDefaultMaxTokens = 8192;
// Note (Dayuxiaoshui): Voxt's final pass cuts at these lengths.
constexpr float kChunkDurationSeconds = 1200.0f;
constexpr float kMinChunkDurationSeconds = 1.0f;
// Note (XXXXRT666): with independent_chunks, a final pass longer than 65 s is
// cut into chunks of at most 60 s, at the quietest 400 ms of the last 10 s
// before each limit (a pause between sentences rather than a breath, where MOSS
// keeps the sentences on both sides), with a last chunk of at least 5 s, and up
// to 4 chunks decode as rows of one batch. Audio up to 65 s stays whole, as
// Voxt's 60 s requests with their 5 s cut search do. Other requests keep the
// 1200 s chunks, so a speaker keeps one label.
constexpr float kIndependentChunkSeconds = 60.0f;
constexpr float kIndependentWholeSeconds = 65.0f;
constexpr float kIndependentCutSearchSeconds = 10.0f;
constexpr float kIndependentCutWindowMilliseconds = 400.0f;
constexpr float kIndependentMinTailSeconds = 5.0f;
// Note (XXXXRT666): on a 14-minute recording, 8 rows a batch took the server
// to 4.8 GB and 4 rows to 3.6 GB, as Qwen3-ASR's 60 s chunks do, for 16% more
// time.
constexpr size_t kChunkBatchRows = 4;
// Note (Dayuxiaoshui): a cut lands on the quietest 100 ms within 5 s of the
// chunk boundary, as MLXAudio's splitter cuts.
constexpr float kCutSearchSeconds = 5.0f;
constexpr float kCutEnergyWindowMilliseconds = 100.0f;
// Note (XXXXRT666): MOSS writes its timestamps with decimals; a bare [1] is a
// reference in the speech.
const char *const kTimestampPattern = R"(\[(\d+[\.,]\d+)\])";
const char *const kSegmentPattern =
    R"(\[(\d+(?:[\.,]\d+)?)\]\[(S\d+)\]([\s\S]*?)\[(\d+(?:[\.,]\d+)?)\])";

double TimestampValue(std::string text) {
  std::replace(text.begin(), text.end(), ',', '.');
  // Note (Dayuxiaoshui): strtod, not stod: a huge digit run reads as infinity,
  // as Voxt's Swift Double() reads it, instead of throwing.
  return std::strtod(text.c_str(), nullptr);
}

std::string FormatTimestamp(double seconds) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "[%.2f]", seconds);
  return buffer;
}

// The token budget per chunk of a final pass.
int FinalMaxNewTokens(size_t sample_count, const MossOptions &options) {
  const double duration_seconds =
      static_cast<double>(sample_count) / kSampleRate;
  return options.max_new_tokens.value_or(0) != 0
             ? *options.max_new_tokens
             : std::min(kDefaultMaxTokens,
                        std::max(kDefaultMinTokens,
                                 static_cast<int>(
                                     std::ceil(duration_seconds *
                                               kDefaultTokensPerAudioSecond)) +
                                     kDefaultExtraTokens));
}

struct AudioChunk {
  std::vector<float> samples;
  double offset_seconds = 0.0;
};

// The samples of the window features for sample_count samples of audio.
int WindowSampleCount(int sample_count) {
  const int whole_seconds = (sample_count + kSampleRate - 1) / kSampleRate;
  return std::min(kWhisperWindowSampleCount,
                  (whole_seconds + kWindowSilenceSeconds) * kSampleRate);
}

std::vector<float> PaddedTo(std::vector<float> samples, size_t min_samples) {
  if (samples.size() < min_samples) {
    samples.resize(min_samples, 0.0f);
  } else {
  }
  return samples;
}

// Note (Dayuxiaoshui): a chunk shorter than the minimum is padded up to it, as
// MLXAudio pads it.
std::vector<AudioChunk> SplitAudio(const std::vector<float> &samples,
                                   float chunk_duration_seconds,
                                   float min_chunk_duration_seconds) {
  const int sample_rate = kSampleRate;
  const int total_samples = static_cast<int>(samples.size());
  const float total_seconds =
      static_cast<float>(total_samples) / static_cast<float>(sample_rate);
  const size_t min_samples =
      static_cast<size_t>(min_chunk_duration_seconds * sample_rate);
  if (total_seconds <= chunk_duration_seconds) {
    return {{PaddedTo(samples, min_samples), 0.0}};
  } else {
  }
  const int max_chunk_samples =
      static_cast<int>(chunk_duration_seconds * sample_rate);
  const int search_samples = static_cast<int>(kCutSearchSeconds * sample_rate);
  const int energy_window_samples =
      static_cast<int>(kCutEnergyWindowMilliseconds * sample_rate / 1000.0f);
  std::vector<AudioChunk> chunks;
  int start_sample = 0;
  while (start_sample < total_samples) {
    const int end_sample =
        std::min(start_sample + max_chunk_samples, total_samples);
    const double offset_seconds =
        static_cast<float>(start_sample) / static_cast<float>(sample_rate);
    if (end_sample >= total_samples) {
      chunks.push_back(
          {PaddedTo({samples.begin() + start_sample, samples.end()},
                    min_samples),
           offset_seconds});
      break;
    } else {
    }
    const int search_start =
        std::max(start_sample, end_sample - search_samples);
    const int search_end = std::min(total_samples, end_sample + search_samples);
    int cut_sample = end_sample;
    if (search_end - search_start > energy_window_samples) {
      cut_sample = static_cast<int>(omni_common::QuietestAudioPosition(
          samples, search_start, search_end, energy_window_samples));
    } else {
    }
    cut_sample = std::max(cut_sample, start_sample + sample_rate);
    const int actual_end = std::min(cut_sample, total_samples);
    chunks.push_back({PaddedTo({samples.begin() + start_sample,
                                samples.begin() + actual_end},
                               min_samples),
                      offset_seconds});
    start_sample = cut_sample;
  }
  return chunks;
}

} // namespace

bool IsTagsOnly(std::string_view text) {
  return !text.empty() && text.find_first_not_of("[]S0123456789., \t\r\n") ==
                              std::string_view::npos;
}

std::string OffsetTimestampTags(const std::string &text,
                                double offset_seconds) {
  if (offset_seconds == 0.0) {
    return text;
  } else {
  }
  static const std::regex pattern(kTimestampPattern);
  std::string output;
  auto cursor = text.cbegin();
  for (std::sregex_iterator match(text.begin(), text.end(), pattern), end;
       match != end; ++match) {
    output.append(cursor, text.cbegin() + match->position(0));
    output +=
        FormatTimestamp(TimestampValue((*match)[1].str()) + offset_seconds);
    cursor = text.cbegin() + match->position(0) + match->length(0);
  }
  output.append(cursor, text.cend());
  return output;
}

std::vector<SpeakerSegment> ParseSegments(const std::string &text,
                                          double duration_seconds,
                                          double offset_seconds) {
  static const std::regex pattern(kSegmentPattern);
  std::vector<SpeakerSegment> segments;
  for (std::sregex_iterator match(text.begin(), text.end(), pattern), end;
       match != end; ++match) {
    const double start = TimestampValue((*match)[1].str());
    const double end_seconds = TimestampValue((*match)[4].str());
    const std::string segment_text = StripUnicodeWhitespace((*match)[3].str());
    if (end_seconds < start || segment_text.empty()) {
      continue;
    } else {
    }
    SpeakerSegment segment;
    segment.start_seconds = start + offset_seconds;
    segment.end_seconds = end_seconds + offset_seconds;
    segment.speaker = (*match)[2].str();
    segment.text = segment_text;
    segments.push_back(std::move(segment));
  }
  if (segments.empty()) {
    SpeakerSegment segment;
    segment.start_seconds = offset_seconds;
    segment.end_seconds = offset_seconds + std::max(duration_seconds, 0.0);
    segment.text = text;
    segments.push_back(std::move(segment));
  } else {
  }
  return segments;
}

void ValidatePrompt(const std::optional<std::string> &prompt) {
  const std::string &instruction = prompt.value_or("");
  const size_t first = instruction.find(kAudioPad);
  if (first != std::string::npos &&
      instruction.find(kAudioPad, first + std::string(kAudioPad).size()) !=
          std::string::npos) {
    throw std::invalid_argument(
        "prompt must carry at most one <|audio_pad|> placeholder");
  } else {
  }
}

MossTranscriber::MossTranscriber(const std::filesystem::path &model_directory,
                                 const omni_common::DraftOptions &draft)
    : model_(model_directory), tokenizer_(model_directory) {
  if (!draft.directory.empty()) {
    draft_.emplace(draft, model_.decoder().config());
    draft_bits_ = draft.quantization_bits;
  } else {
  }
  for (char digit = '0'; digit <= '9'; ++digit) {
    const std::vector<int> ids = tokenizer_.Encode(std::string(1, digit));
    if (ids.size() != 1) {
      throw std::runtime_error(std::string("digit ") + digit +
                               " is not a single token");
    } else {
    }
    digit_token_ids_.push_back(ids[0]);
  }
  end_of_text_id_ = tokenizer_.AddedTokenId("<|endoftext|>");
  im_end_id_ = tokenizer_.AddedTokenId("<|im_end|>");
  std::ifstream processor_stream(model_directory / "processor_config.json");
  if (processor_stream) {
    const nlohmann::json processor = nlohmann::json::parse(processor_stream);
    audio_tokens_per_second_ =
        processor.value("audio_tokens_per_second", audio_tokens_per_second_);
    time_marker_every_seconds_ = processor.value("time_marker_every_seconds",
                                                 time_marker_every_seconds_);
    enable_time_marker_ =
        processor.value("enable_time_marker", enable_time_marker_);
  } else {
  }
  const auto single_token = [&](const std::string &piece) -> int {
    const std::vector<int> ids = tokenizer_.Encode(piece);
    return ids.size() == 1 ? ids[0] : -1;
  };
  plain_speaker_tag_tokens_.open_id = single_token("[S");
  if (draft_.has_value()) {
    plain_draft_timestamp_bias_ =
        draft_->BuildDraftLogitMask([&](int target_id) {
          const std::string piece = tokenizer_.Decode({target_id}, false);
          return !piece.empty() && piece.back() == '[';
        });
    const int close_bracket_id = single_token("]");
    const int space_id = single_token(" ");
    const int comma_en_id = single_token(",");
    const int comma_zh_id = single_token("\xef\xbc\x8c");
    if (plain_speaker_tag_tokens_.open_id >= 0 && close_bracket_id >= 0 &&
        digit_token_ids_.size() >= 3) {
      plain_speaker_tag_tokens_.zero_digit_id = digit_token_ids_[0];
      plain_speaker_tag_tokens_.default_digit_id = digit_token_ids_[1];
      plain_speaker_tag_tokens_.alternate_digit_id = digit_token_ids_[2];
      plain_speaker_tag_tokens_.close_id = close_bracket_id;
      plain_speaker_tag_tokens_.space_anchor_id = space_id;
      if (comma_en_id >= 0) {
        plain_speaker_tag_tokens_.comma_anchor_ids.push_back(comma_en_id);
      } else {
      }
      if (comma_zh_id >= 0) {
        plain_speaker_tag_tokens_.comma_anchor_ids.push_back(comma_zh_id);
      } else {
      }
      plain_speaker_tag_tokens_.digit_ids = digit_token_ids_;
    } else {
    }
  } else {
  }
}

PlainSpeakerTagProposer::PlainSpeakerTagProposer(
    const PlainSpeakerTagTokens &tokens)
    : tokens_(tokens), last_speaker_digit_id_(tokens.default_digit_id) {}

omni_common::DraftProposalOverride
PlainSpeakerTagProposer::NextProposal(int anchor_id,
                                      std::span<const int> committed_ids) {
  if (!tokens_.IsValid()) {
    return {};
  } else {
  }
  if (committed_ids.size() >= 4) {
    const size_t scan_start =
        scanned_token_count_ >= 3 ? scanned_token_count_ - 3 : 0;
    const size_t scan_end = committed_ids.size() - 3;
    for (size_t i = scan_start; i < scan_end; ++i) {
      if (committed_ids[i] == tokens_.open_id &&
          committed_ids[i + 1] == tokens_.zero_digit_id &&
          committed_ids[i + 3] == tokens_.close_id) {
        const int digit_id = committed_ids[i + 2];
        const bool is_digit =
            tokens_.digit_ids.empty() ||
            std::find(tokens_.digit_ids.begin(), tokens_.digit_ids.end(),
                      digit_id) != tokens_.digit_ids.end();
        if (is_digit) {
          last_speaker_digit_id_ = digit_id;
        } else {
        }
      } else {
      }
    }
  } else {
  }
  scanned_token_count_ = committed_ids.size();
  if (tokens_.space_anchor_id >= 0 && anchor_id == tokens_.space_anchor_id) {
    const int speaker_digit_id =
        last_speaker_digit_id_ == tokens_.default_digit_id
            ? tokens_.alternate_digit_id
            : last_speaker_digit_id_;
    return {omni_common::DraftProposalAction::kReplace,
            {tokens_.open_id, tokens_.zero_digit_id, speaker_digit_id,
             tokens_.close_id}};
  } else if (std::find(tokens_.comma_anchor_ids.begin(),
                       tokens_.comma_anchor_ids.end(),
                       anchor_id) != tokens_.comma_anchor_ids.end()) {
    return {omni_common::DraftProposalAction::kPrepend,
            {tokens_.open_id, tokens_.zero_digit_id, last_speaker_digit_id_,
             tokens_.close_id}};
  } else {
    return {};
  }
}

std::vector<std::string> SplitPlainTextGuessPieces(std::string_view text) {
  std::string normalized(text);
  if (!normalized.empty() && static_cast<unsigned char>(normalized[0]) < 0x80 &&
      normalized[0] != ' ' && normalized[0] != '[') {
    normalized.insert(normalized.begin(), ' ');
  } else {
  }
  std::vector<std::string> pieces;
  size_t pos = 0;
  while (pos < normalized.size()) {
    const size_t hit = normalized.find("[S", pos);
    if (hit == std::string::npos) {
      pieces.push_back(normalized.substr(pos));
      break;
    } else if (hit + 2 < normalized.size() &&
               std::isdigit(static_cast<unsigned char>(normalized[hit + 2])) !=
                   0) {
      if (hit > pos) {
        pieces.push_back(normalized.substr(pos, hit - pos));
      } else {
      }
      pieces.push_back("[S");
      pos = hit + 2;
    } else {
      pieces.push_back(normalized.substr(pos, hit + 2 - pos));
      pos = hit + 2;
    }
  }
  return pieces;
}

std::vector<int> MossTranscriber::AudioSpanIds(int audio_token_count) const {
  const int audio_token_id = model_.audio_token_id();
  const int tokens_per_marker =
      static_cast<int>(audio_tokens_per_second_ *
                       static_cast<float>(time_marker_every_seconds_));
  if (!enable_time_marker_ || audio_token_count <= 0 ||
      time_marker_every_seconds_ <= 0 || tokens_per_marker <= 0) {
    return std::vector<int>(std::max(audio_token_count, 0), audio_token_id);
  } else {
  }
  // Note (Dayuxiaoshui): tokens per marker are truncated as the reference
  // truncates them, so markers drift half a token every 5 s there too.
  const float duration_seconds =
      static_cast<float>(audio_token_count) / audio_tokens_per_second_;
  std::vector<int> ids;
  int consumed = 0;
  for (int seconds = time_marker_every_seconds_;
       seconds <= static_cast<int>(duration_seconds);
       seconds += time_marker_every_seconds_) {
    const int position =
        (seconds / time_marker_every_seconds_) * tokens_per_marker;
    if (position > consumed) {
      ids.insert(ids.end(), position - consumed, audio_token_id);
      consumed = position;
    } else {
    }
    for (const char digit : std::to_string(seconds)) {
      ids.push_back(digit_token_ids_[digit - '0']);
    }
  }
  if (audio_token_count > consumed) {
    ids.insert(ids.end(), audio_token_count - consumed, audio_token_id);
  } else {
  }
  return ids;
}

void MossTranscriber::WarmKernels() const {
  model_.WarmQuantizedMatmuls();
  if (draft_bits_ != 0) {
    omni_common::WarmQuantizedMatmul(omni_common::kDraftQuantizationGroupSize,
                                     draft_bits_);
  } else {
  }
  // One recording of each length the encoder keeps frames in.
  for (int sample_count = kEncoderLengthStepSamples;
       sample_count <= kWhisperWindowSampleCount;
       sample_count += kEncoderLengthStepSamples) {
    mx::eval(PromptEmbeddings(
        std::vector<float>(sample_count),
        PromptIds(AudioTokenCount(sample_count), std::nullopt, false)));
  }
}

std::string RenderMossPrompt(const std::optional<std::string> &prompt,
                             bool prime_plain_text) {
  ValidatePrompt(prompt);
  const std::string instruction =
      StripUnicodeWhitespace(prompt.value_or("")).empty()
          ? std::string(kDefaultPrompt)
          : *prompt;
  if (instruction.find(kAudioPad) != std::string::npos) {
    return instruction;
  } else {
    return "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
           "<|im_start|>user\n" +
           std::string(kAudioStart) + kAudioPad + kAudioEnd + "\n" +
           instruction + "<|im_end|>\n<|im_start|>assistant\n" +
           (prime_plain_text ? std::string(kPlainSpeakerPrefix)
                             : std::string());
  }
}

std::vector<int>
MossTranscriber::PromptIds(int audio_token_count,
                           const std::optional<std::string> &prompt,
                           bool prime_plain_text) const {
  const std::string rendered = RenderMossPrompt(prompt, prime_plain_text);
  const size_t pad = rendered.find(kAudioPad);
  const std::string after =
      rendered.substr(pad + std::string(kAudioPad).size());
  std::vector<int> ids = tokenizer_.Encode(rendered.substr(0, pad));
  const std::vector<int> span = AudioSpanIds(audio_token_count);
  ids.insert(ids.end(), span.begin(), span.end());
  const std::vector<int> suffix = tokenizer_.Encode(after);
  ids.insert(ids.end(), suffix.begin(), suffix.end());
  return ids;
}

int MossTranscriber::AudioTokenCount(int sample_count) const {
  const int samples_per_token =
      kHopLength * kWhisperEncoderStride * model_.audio_merge_size();
  // Every window's own samples, so a short last window counts fewer.
  int audio_token_count = 0;
  for (int start = 0; start < sample_count;
       start += kWhisperWindowSampleCount) {
    const int length =
        std::min(kWhisperWindowSampleCount, sample_count - start);
    audio_token_count += (length - 1) / samples_per_token + 1;
  }
  return audio_token_count;
}

mx::array
MossTranscriber::PromptEmbeddings(std::span<const float> samples,
                                  std::span<const int> prompt_ids) const {
  const int sample_count = static_cast<int>(samples.size());
  const int prompt_length = static_cast<int>(prompt_ids.size());
  const mx::array token_embeddings = model_.decoder().EmbedTokens(
      mx::array(prompt_ids.data(), {1, prompt_length}, mx::int32));
  std::vector<mx::array> encoded;
  std::vector<mx::array> windows;
  std::vector<int> window_token_counts;
  const auto encode_windows = [&]() {
    encoded.push_back(
        model_.EncodeAudio(mx::stack(windows), window_token_counts));
    windows.clear();
    window_token_counts.clear();
  };
  for (int start = 0; start < sample_count;
       start += kWhisperWindowSampleCount) {
    const int length =
        std::min(kWhisperWindowSampleCount, sample_count - start);
    const int window_sample_count = WindowSampleCount(length);
    // The whole windows of a recording are one batch; a shorter last window is
    // encoded by itself.
    if (window_sample_count < kWhisperWindowSampleCount && !windows.empty()) {
      encode_windows();
    } else {
    }
    windows.push_back(WhisperWindowFeatures(samples.data() + start, length,
                                            model_.mel_bin_count(),
                                            window_sample_count));
    window_token_counts.push_back(AudioTokenCount(length));
  }
  if (windows.empty()) {
    return token_embeddings;
  } else {
  }
  encode_windows();
  const mx::array audio_features = mx::concatenate(encoded, 0);

  const int hidden = token_embeddings.shape(2);
  // Note (Dayuxiaoshui): the digit markers between runs of audio placeholders
  // keep their own token embeddings.
  std::vector<mx::array> pieces;
  int cursor = 0;
  int audio_row = 0;
  const int audio_token_id = model_.audio_token_id();
  for (int position = 0; position < prompt_length;) {
    if (prompt_ids[position] != audio_token_id) {
      ++position;
      continue;
    } else {
    }
    int run_end = position;
    while (run_end < prompt_length && prompt_ids[run_end] == audio_token_id)
      ++run_end;
    if (position > cursor) {
      pieces.push_back(mx::reshape(
          mx::slice(token_embeddings, {0, cursor, 0}, {1, position, hidden}),
          {position - cursor, hidden}));
    } else {
    }
    const int run_length = run_end - position;
    pieces.push_back(mx::slice(audio_features, {audio_row, 0},
                               {audio_row + run_length, hidden}));
    audio_row += run_length;
    cursor = run_end;
    position = run_end;
  }
  if (audio_row != audio_features.shape(0)) {
    throw std::runtime_error("audio features and audio tokens do not match");
  } else {
  }
  if (cursor < prompt_length) {
    pieces.push_back(mx::reshape(
        mx::slice(token_embeddings, {0, cursor, 0}, {1, prompt_length, hidden}),
        {prompt_length - cursor, hidden}));
  } else {
  }
  const mx::array embeddings = mx::expand_dims(mx::concatenate(pieces, 0), 0);
  mx::async_eval(embeddings);
  return embeddings;
}

MossTranscriber::ChunkPrompt
MossTranscriber::EncodePrompt(const std::vector<float> &samples,
                              const MossOptions &options) const {
  const std::vector<int> prompt_ids =
      PromptIds(AudioTokenCount(static_cast<int>(samples.size())),
                options.prompt, options.prime_plain_text);
  const auto begins_with = [](const auto &whole, const auto &beginning) {
    return beginning.size() <= whole.size() &&
           std::equal(beginning.begin(), beginning.end(), whole.begin());
  };
  if (prefilled_window_.has_value() &&
      begins_with(samples, prefilled_window_->samples) &&
      begins_with(prompt_ids, prefilled_window_->prompt_ids)) {
    PrefilledWindow window = *prefilled_window_;
    if (!options.keeps_prefilled_window) {
      prefilled_window_.reset();
    } else {
    }
    return {std::move(window.caches), std::move(window.draft_caches),
            PromptEmbeddings(
                std::span(samples).subspan(window.samples.size()),
                std::span(prompt_ids).subspan(window.prompt_ids.size()))};
  } else {
    return {model_.decoder().NewCaches(),
            draft_.has_value() ? draft_->NewCaches() : std::vector<KVCache>(),
            PromptEmbeddings(samples, prompt_ids)};
  }
}

void MossTranscriber::PrefillWindow(const std::vector<float> &samples,
                                    const std::optional<std::string> &prompt,
                                    const std::atomic<bool> &cancel) const {
  if (samples.size() < kWhisperWindowSampleCount) {
    return;
  } else {
  }
  PrefilledWindow window;
  window.samples.assign(samples.begin(),
                        samples.begin() + kWhisperWindowSampleCount);
  window.prompt_ids =
      PromptIds(AudioTokenCount(kWhisperWindowSampleCount), prompt, false);
  while (window.prompt_ids.back() != model_.audio_token_id()) {
    window.prompt_ids.pop_back();
  }
  // The last recording's goes before this one's takes its memory.
  prefilled_window_.reset();
  ChunkPrompt chunk{model_.decoder().NewCaches(),
                    draft_.has_value() ? draft_->NewCaches()
                                       : std::vector<KVCache>(),
                    PromptEmbeddings(window.samples, window.prompt_ids)};
  if (draft_.has_value()) {
    omni_common::DraftSequence sequence =
        PrefillWithDraft(std::move(chunk), 0, cancel);
    window.caches = std::move(sequence.target.caches);
    window.draft_caches = std::move(sequence.draft_caches);
  } else {
    window.caches = Prefill(std::move(chunk), cancel).caches;
  }
  std::vector<mx::array> evaluated;
  for (const std::vector<KVCache> *caches :
       {&window.caches, &window.draft_caches}) {
    for (const KVCache &cache : *caches) {
      const std::vector<mx::array> arrays = cache.Arrays();
      evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
    }
  }
  mx::eval(evaluated);
  prefilled_window_ = std::move(window);
}

PrefilledSequence
MossTranscriber::Prefill(ChunkPrompt prompt,
                         const std::atomic<bool> &cancel) const {
  const mx::array &embeddings = prompt.embeddings;
  const int prompt_length = embeddings.shape(1);
  const int hidden = embeddings.shape(2);
  std::vector<KVCache> &caches = prompt.caches;
  int processed = 0;
  while (prompt_length - processed > kPrefillStepTokens) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    mx::async_eval(model_.decoder().Forward(
        mx::slice(embeddings, {0, processed, 0},
                  {1, processed + kPrefillStepTokens, hidden}),
        caches));
    processed += kPrefillStepTokens;
  }
  const mx::array first_token =
      mx::argmax(model_.decoder().LastLogits(model_.decoder().Forward(
          mx::slice(embeddings, {0, processed, 0}, {1, prompt_length, hidden}),
          caches)));
  mx::async_eval({first_token});
  const int cached_length = caches[0].offset();
  return {std::move(caches), cached_length, first_token};
}

omni_common::DraftSequence
MossTranscriber::PrefillWithDraft(ChunkPrompt prompt, int max_new_tokens,
                                  const std::atomic<bool> &cancel) const {
  const mx::array &embeddings = prompt.embeddings;
  const int prompt_length = embeddings.shape(1);
  std::vector<KVCache> &caches = prompt.caches;
  std::vector<KVCache> &draft_caches = prompt.draft_caches;
  std::optional<mx::array> hidden;
  for (int processed = 0; processed < prompt_length;
       processed += kPrefillStepTokens) {
    if (cancel.load()) {
      throw GenerationCancelled();
    } else {
    }
    const int end = std::min(prompt_length, processed + kPrefillStepTokens);
    hidden = draft_->Prefill(
        model_.decoder(),
        mx::slice(embeddings, {0, processed, 0}, {1, end, embeddings.shape(2)}),
        caches, draft_caches);
    mx::async_eval(*hidden);
  }
  const mx::array first_token =
      mx::argmax(model_.decoder().LastLogits(*hidden));
  mx::async_eval({first_token});
  const int cached_length = caches[0].offset();
  return {{std::move(caches), cached_length, first_token},
          std::move(draft_caches),
          max_new_tokens};
}

// Over a few notification chimes in a silent track the
// decoder wrote [0.00][S01][0.20][0.20][S02]... to the budget, 2921 tokens
// for 102 seconds. The numbers count up, so IsTokenLoop sees no repeat.
bool MossTranscriber::IsTagLoop(const std::vector<int> &output_ids) const {
  if (output_ids.size() < kTagLoopTokens ||
      output_ids.size() % kTagLoopCheckTokens != 0) {
    return false;
  } else {
  }
  return IsTagsOnly(tokenizer_.Decode(
      std::vector<int>(output_ids.end() - kTagLoopTokens, output_ids.end()),
      true));
}

bool MossTranscriber::Commit(ChunkOutput &output, int token_id,
                             const MossOptions &options,
                             int max_new_tokens) const {
  if (token_id == im_end_id_ ||
      (options.stop_at_end_of_text && token_id == end_of_text_id_)) {
    output.finish_reason = FinishReason::kStop;
    return true;
  } else {
  }
  output.output_ids.push_back(token_id);
  if (options.stop_on_token_loop &&
      (IsTokenLoop(output.output_ids) || IsTagLoop(output.output_ids))) {
    output.finish_reason = FinishReason::kStop;
    return true;
  } else {
    return static_cast<int>(output.output_ids.size()) >= max_new_tokens;
  }
}

TranscriptionResult
MossTranscriber::ChunkResult(const ChunkOutput &output, int sample_count,
                             double offset_seconds,
                             const DraftStatistics &draft_statistics) const {
  const std::string raw_text =
      StripUnicodeWhitespace(tokenizer_.Decode(output.output_ids, true));
  TranscriptionResult result;
  result.text = OffsetTimestampTags(raw_text, offset_seconds);
  result.segments =
      ParseSegments(raw_text, static_cast<double>(sample_count) / kSampleRate,
                    offset_seconds);
  result.generated_token_count = static_cast<int>(output.output_ids.size());
  result.finish_reason = output.finish_reason;
  result.draft_statistics = draft_statistics;
  result.reused_prompt_token_count = output.reused_prompt_token_count;
  return result;
}

TranscriptionResult
MossTranscriber::TranscribeChunk(const std::vector<float> &samples,
                                 const MossOptions &options, int max_new_tokens,
                                 double offset_seconds,
                                 const std::atomic<bool> &cancel) const {
  ChunkPrompt prompt = EncodePrompt(samples, options);
  ChunkOutput output;
  output.reused_prompt_token_count = prompt.caches[0].offset();
  const auto commit = [&](int token_id) {
    return Commit(output, token_id, options, max_new_tokens);
  };
  DraftStatistics draft_statistics;
  if (draft_.has_value()) {
    std::vector<int> guessed_ids;
    if (options.prime_plain_text && plain_speaker_tag_tokens_.open_id >= 0 &&
        !options.guessed_text.empty()) {
      for (const std::string &piece :
           SplitPlainTextGuessPieces(options.guessed_text)) {
        if (piece == "[S") {
          guessed_ids.push_back(plain_speaker_tag_tokens_.open_id);
        } else {
          const std::vector<int> ids = tokenizer_.Encode(piece);
          guessed_ids.insert(guessed_ids.end(), ids.begin(), ids.end());
        }
      }
    } else {
      guessed_ids = tokenizer_.Encode(options.guessed_text);
    }
    guessed_ids.resize(
        std::min(guessed_ids.size(), static_cast<size_t>(max_new_tokens)));
    std::optional<omni_common::DraftProposalHint> hint;
    if (options.prime_plain_text) {
      hint.emplace();
      if (plain_draft_timestamp_bias_.has_value()) {
        hint->draft_logit_bias = &*plain_draft_timestamp_bias_;
      } else {
      }
      if (plain_speaker_tag_tokens_.IsValid()) {
        PlainSpeakerTagProposer proposer(plain_speaker_tag_tokens_);
        hint->propose = [proposer = std::move(proposer)](
                            int anchor_id,
                            std::span<const int> committed_ids) mutable {
          return proposer.NextProposal(anchor_id, committed_ids);
        };
      } else {
      }
    } else {
    }
    draft_statistics = draft_->Decode(
        model_.decoder(), prompt.embeddings, guessed_ids, max_new_tokens,
        kPrefillStepTokens, commit, cancel, prompt.caches, prompt.draft_caches,
        1.0f, nullptr, nullptr, hint.has_value() ? &*hint : nullptr);
  } else {
    PrefilledSequence sequence = Prefill(std::move(prompt), cancel);
    omni_common::RepetitionPenalty no_penalty(
        1.0f, model_.decoder().config().vocab_size);
    model_.decoder().DecodePlain(sequence.first_token, sequence.caches,
                                 no_penalty, commit, cancel);
  }
  return ChunkResult(output, static_cast<int>(samples.size()), offset_seconds,
                     draft_statistics);
}

TranscriptionResult
MossTranscriber::Transcribe(const std::vector<float> &samples,
                            const MossOptions &options,
                            const std::atomic<bool> &cancel) const {
  if (samples.empty()) {
    throw std::invalid_argument("audio must contain at least one sample");
  } else if (options.window_offset_seconds.has_value()) {
    if (options.max_new_tokens.value_or(0) <= 0) {
      throw std::invalid_argument("a realtime window needs max_new_tokens");
    } else {
    }
    return TranscribeChunk(samples, options, *options.max_new_tokens,
                           *options.window_offset_seconds, cancel);
  } else {
  }
  const int max_new_tokens = FinalMaxNewTokens(samples.size(), options);
  std::vector<TranscriptionResult> results;
  if (!options.independent_chunks) {
    const std::vector<AudioChunk> chunks =
        SplitAudio(samples, kChunkDurationSeconds, kMinChunkDurationSeconds);
    MossOptions chunk_options = options;
    if (chunks.size() > 1) {
      // Note (XXXXRT666): the guess is of the whole audio, not of a chunk.
      chunk_options.guessed_text.clear();
    } else {
    }
    for (const AudioChunk &chunk : chunks) {
      results.push_back(TranscribeChunk(chunk.samples, chunk_options,
                                        max_new_tokens, chunk.offset_seconds,
                                        cancel));
      mx::clear_cache();
    }
  } else {
    std::vector<std::vector<float>> chunks;
    std::vector<double> offsets_seconds;
    const std::vector<std::pair<size_t, size_t>> ranges =
        samples.size() <=
                static_cast<size_t>(kIndependentWholeSeconds * kSampleRate)
            ? std::vector<std::pair<size_t, size_t>>{{0, samples.size()}}
            : omni_common::BoundedEnergyCutChunks(
                  samples,
                  static_cast<size_t>(kIndependentChunkSeconds * kSampleRate),
                  static_cast<size_t>(kIndependentCutSearchSeconds *
                                      kSampleRate),
                  static_cast<size_t>(kIndependentCutWindowMilliseconds *
                                      kSampleRate / 1000.0f),
                  static_cast<size_t>(kIndependentMinTailSeconds *
                                      kSampleRate));
    for (const auto &[start, end] : ranges) {
      chunks.push_back(PaddedTo(
          {samples.begin() + start, samples.begin() + end},
          static_cast<size_t>(kMinChunkDurationSeconds * kSampleRate)));
      offsets_seconds.push_back(static_cast<double>(start) / kSampleRate);
    }
    if (chunks.size() == 1) {
      results.push_back(TranscribeChunk(chunks[0], options, max_new_tokens,
                                        offsets_seconds[0], cancel));
    } else {
      results =
          TranscribeChunksTogether(chunks, offsets_seconds, options, cancel);
    }
    mx::clear_cache();
  }
  TranscriptionResult combined;
  combined.finish_reason = FinishReason::kStop;
  for (const TranscriptionResult &result : results) {
    const std::string text = StripUnicodeWhitespace(result.text);
    if (!text.empty()) {
      combined.text += (combined.text.empty() ? "" : "\n") + text;
    } else {
    }
    combined.segments.insert(combined.segments.end(), result.segments.begin(),
                             result.segments.end());
    combined.generated_token_count += result.generated_token_count;
    combined.draft_statistics += result.draft_statistics;
    combined.reused_prompt_token_count += result.reused_prompt_token_count;
    // Note (Dayuxiaoshui): one truncated chunk cuts the whole transcript short.
    if (result.finish_reason == FinishReason::kLength) {
      combined.finish_reason = FinishReason::kLength;
    } else {
    }
  }
  return combined;
}

std::vector<TranscriptionResult> MossTranscriber::TranscribeChunksTogether(
    const std::vector<std::vector<float>> &chunks,
    const std::vector<double> &offsets_seconds, const MossOptions &options,
    const std::atomic<bool> &cancel) const {
  std::vector<TranscriptionResult> results(chunks.size());
  for (size_t first = 0; first < chunks.size(); first += kChunkBatchRows) {
    std::vector<DecodeRow> rows;
    for (size_t chunk = first;
         chunk < std::min(chunks.size(), first + kChunkBatchRows); ++chunk) {
      rows.push_back({chunks[chunk], offsets_seconds[chunk],
                      FinalMaxNewTokens(chunks[chunk].size(), options),
                      &options, &cancel});
    }
    std::exception_ptr error;
    DecodeRows(std::move(rows), [&](size_t row, BatchOutcome outcome) {
      if (outcome.error) {
        error = error ? error : outcome.error;
      } else {
        results[first + row] = std::move(*outcome.result);
      }
    });
    if (error) {
      std::rethrow_exception(error);
    } else {
    }
    mx::clear_cache();
  }
  return results;
}

bool MossTranscriber::CanBatch(const std::vector<float> &samples,
                               const MossOptions &options) const {
  if (samples.empty() ||
      (draft_.has_value() && !options.guessed_text.empty())) {
    return false;
  } else if (options.window_offset_seconds.has_value()) {
    return options.max_new_tokens.value_or(0) > 0;
  } else {
    return samples.size() <= static_cast<size_t>((options.independent_chunks
                                                      ? kIndependentWholeSeconds
                                                      : kChunkDurationSeconds) *
                                                 kSampleRate);
  }
}

void MossTranscriber::TranscribeBatch(const std::vector<BatchRequest> &requests,
                                      const BatchFinished &on_finished) const {
  // A request decoded as one chunk: a realtime window as it is, else the
  // final pass's single chunk, padded to the minimum length.
  std::vector<DecodeRow> rows;
  for (const BatchRequest &request : requests) {
    const MossOptions &options = *request.options;
    if (options.window_offset_seconds.has_value()) {
      rows.push_back({*request.samples, *options.window_offset_seconds,
                      *options.max_new_tokens, &options, request.cancel});
    } else {
      rows.push_back({PaddedTo(*request.samples,
                               static_cast<size_t>(kMinChunkDurationSeconds *
                                                   kSampleRate)),
                      0.0, FinalMaxNewTokens(request.samples->size(), options),
                      &options, request.cancel});
    }
  }
  DecodeRows(std::move(rows), [&](size_t i, BatchOutcome outcome) {
    if (outcome.result.has_value() &&
        !requests[i].options->window_offset_seconds.has_value()) {
      outcome.result->text = StripUnicodeWhitespace(outcome.result->text);
    } else {
    }
    on_finished(i, std::move(outcome));
  });
}

void MossTranscriber::DecodeRows(std::vector<DecodeRow> rows,
                                 const BatchFinished &on_finished) const {
  // The row of each prefilled sequence.
  std::vector<size_t> sequence_rows;
  std::vector<ChunkOutput> outputs;
  // One of the two is filled: draft_sequences with a draft.
  std::vector<PrefilledSequence> sequences;
  std::vector<omni_common::DraftSequence> draft_sequences;
  // Note (XXXXRT666): each row is encoded and prefilled alone, since the
  // prompts differ in length; the decode steps then run for all together.
  for (size_t i = 0; i < rows.size(); ++i) {
    try {
      if (rows[i].cancel->load()) {
        throw GenerationCancelled();
      } else {
      }
      ChunkPrompt prompt = EncodePrompt(rows[i].samples, *rows[i].options);
      ChunkOutput output;
      output.reused_prompt_token_count = prompt.caches[0].offset();
      if (draft_.has_value()) {
        draft_sequences.push_back(PrefillWithDraft(
            std::move(prompt), rows[i].max_new_tokens, *rows[i].cancel));
      } else {
        sequences.push_back(Prefill(std::move(prompt), *rows[i].cancel));
      }
      sequence_rows.push_back(i);
      outputs.push_back(std::move(output));
    } catch (...) {
      on_finished(i, {std::nullopt, std::current_exception()});
    }
  }
  if (sequence_rows.empty()) {
    return;
  } else {
  }
  // Appends the token to its sequence's output; true once that is complete or
  // its request cancelled.
  const auto accept = [&](size_t index, int token_id) {
    const DecodeRow &row = rows[sequence_rows[index]];
    return row.cancel->load() ||
           Commit(outputs[index], token_id, *row.options, row.max_new_tokens);
  };
  const auto finish = [&](size_t index, const DraftStatistics &statistics) {
    const DecodeRow &row = rows[sequence_rows[index]];
    if (row.cancel->load()) {
      on_finished(
          sequence_rows[index],
          {std::nullopt, std::make_exception_ptr(GenerationCancelled())});
    } else {
      on_finished(
          sequence_rows[index],
          {ChunkResult(outputs[index], static_cast<int>(row.samples.size()),
                       row.offset_seconds, statistics),
           nullptr});
    }
  };
  if (draft_.has_value()) {
    const bool all_plain_prime = std::all_of(
        sequence_rows.begin(), sequence_rows.end(),
        [&](size_t row) { return rows[row].options->prime_plain_text; });
    const mx::array *batch_draft_bias =
        all_plain_prime && plain_draft_timestamp_bias_.has_value()
            ? &*plain_draft_timestamp_bias_
            : nullptr;
    draft_->DecodeGreedyBatch(model_.decoder(), draft_sequences, accept, finish,
                              batch_draft_bias);
  } else {
    model_.decoder().DecodeGreedyBatch(
        sequences, [&](size_t index, int token_id) {
          const bool is_done = accept(index, token_id);
          if (is_done) {
            finish(index, {});
          } else {
          }
          return is_done;
        });
  }
}

omni_server::BatchRunner BatchableTranscriptionRunner() {
  return {[](const omni_server::Transcription &transcription) {
            return transcription.target<BatchableTranscription>() != nullptr;
          },
          [](const std::vector<omni_server::BatchItem> &items,
             const omni_server::BatchCompletion &finish) {
            std::vector<BatchRequest> requests;
            const MossTranscriber *transcriber = nullptr;
            for (const omni_server::BatchItem &item : items) {
              const auto *batchable =
                  item.transcription->target<BatchableTranscription>();
              transcriber = batchable->transcriber;
              requests.push_back(
                  {&batchable->samples, &batchable->options, item.cancel});
            }
            transcriber->TranscribeBatch(
                requests, [&](size_t i, BatchOutcome outcome) {
                  finish(i, std::move(outcome.result), outcome.error);
                });
          }};
}

} // namespace moss
