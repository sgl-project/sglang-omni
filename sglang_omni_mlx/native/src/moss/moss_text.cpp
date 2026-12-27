// SPDX-License-Identifier: Apache-2.0
#include "moss/moss_text.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <utility>

#include "common/audio_chunks.h"
#include "common/text.h"
#include "common/wav.h"
#include "nlohmann/json.hpp"

namespace moss {

using omni_common::DraftStatistics;
using omni_common::FinishReason;
using omni_common::IsTokenLoop;
using omni_common::kSampleRate;
using omni_common::SpeakerSegment;
using omni_common::StripUnicodeWhitespace;
using omni_common::TranscriptionResult;

namespace {

constexpr const char *kAudioPad = "<|audio_pad|>";
constexpr const char *kAudioStart = "<|audio_start|>";
constexpr const char *kAudioEnd = "<|audio_end|>";
constexpr const char *kDefaultPrompt =
    "Transcribe the audio into text. Start each segment with the start "
    "timestamp and speaker label ([S01], [S02], [S03], ...), write the "
    "corresponding spoken content, and end each segment with the ending "
    "timestamp to clearly mark the segment range.";
// Note (Dayuxiaoshui): Voxt's final-pass budget, 28 tokens per second of
// audio plus headroom, clamped.
constexpr double kDefaultTokensPerAudioSecond = 28.0;
constexpr int kDefaultExtraTokens = 64;
// About eight empty segments. A transcript has words well inside that.
constexpr size_t kTagLoopTokens = 128;
constexpr size_t kTagLoopCheckTokens = 16;
// Speech has at most 8 tokens a second, timestamps included.
constexpr size_t kFastestTokensPerSecond = 12;
constexpr size_t kLeastCopies = 3;
constexpr size_t kLeastRepeatedTokens = 24;
constexpr int kDefaultMinTokens = 256;
constexpr int kDefaultMaxTokens = 8192;
// Note (XXXXRT666): with independent_chunks, a final pass longer than 65 s is
// cut into chunks of at most 60 s, at the quietest 400 ms of the last 10 s
// before each limit (a pause between sentences rather than a breath, where MOSS
// keeps the sentences on both sides), with a last chunk of at least 5 s, and up
// to 4 chunks decode as rows of one batch. Audio up to 65 s stays whole, as
// Voxt's 60 s requests with their 5 s cut search do. Other requests keep the
// 1200 s chunks, so a speaker keeps one label.
constexpr float kIndependentChunkSeconds = 60.0f;
constexpr float kIndependentCutSearchSeconds = 10.0f;
constexpr float kIndependentCutWindowMilliseconds = 400.0f;
constexpr float kIndependentMinTailSeconds = 5.0f;
// Note (Dayuxiaoshui): a cut lands on the quietest 100 ms within 5 s of the
// chunk boundary, as MLXAudio's splitter cuts.
constexpr float kCutSearchSeconds = 5.0f;
constexpr float kCutEnergyWindowMilliseconds = 100.0f;
constexpr size_t kMinChunkSamples =
    static_cast<size_t>(kMinChunkDurationSeconds * kSampleRate);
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

// Note (Dayuxiaoshui): a chunk shorter than the minimum is padded up to it, as
// MLXAudio pads it.
std::vector<AudioChunk> SplitAudio(const std::vector<float> &samples,
                                   const MossOptions &options,
                                   float chunk_duration_seconds) {
  const int sample_rate = kSampleRate;
  const int total_samples = static_cast<int>(samples.size());
  const float total_seconds =
      static_cast<float>(total_samples) / static_cast<float>(sample_rate);
  const int max_new_tokens = FinalMaxNewTokens(samples.size(), options);
  if (total_seconds <= chunk_duration_seconds) {
    return {{PaddedTo(samples, kMinChunkSamples), 0.0, max_new_tokens}};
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
                    kMinChunkSamples),
           offset_seconds, max_new_tokens});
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
                               kMinChunkSamples),
                      offset_seconds, max_new_tokens});
    start_sample = cut_sample;
  }
  return chunks;
}

std::vector<AudioChunk> IndependentChunks(const std::vector<float> &samples,
                                          const MossOptions &options) {
  const std::vector<std::pair<size_t, size_t>> ranges =
      samples.size() <=
              static_cast<size_t>(kIndependentWholeSeconds * kSampleRate)
          ? std::vector<std::pair<size_t, size_t>>{{0, samples.size()}}
          : omni_common::BoundedEnergyCutChunks(
                samples,
                static_cast<size_t>(kIndependentChunkSeconds * kSampleRate),
                static_cast<size_t>(kIndependentCutSearchSeconds * kSampleRate),
                static_cast<size_t>(kIndependentCutWindowMilliseconds *
                                    kSampleRate / 1000.0f),
                static_cast<size_t>(kIndependentMinTailSeconds * kSampleRate));
  std::vector<AudioChunk> chunks;
  for (const auto &[start, end] : ranges) {
    std::vector<float> chunk = PaddedTo(
        {samples.begin() + start, samples.begin() + end}, kMinChunkSamples);
    const int max_new_tokens = FinalMaxNewTokens(chunk.size(), options);
    chunks.push_back({std::move(chunk),
                      static_cast<double>(start) / kSampleRate,
                      max_new_tokens});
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

std::vector<float> PaddedTo(std::vector<float> samples, size_t min_samples) {
  if (samples.size() < min_samples) {
    samples.resize(min_samples, 0.0f);
  } else {
  }
  return samples;
}

std::vector<AudioChunk> FinalPassChunks(const std::vector<float> &samples,
                                        const MossOptions &options,
                                        float chunk_duration_seconds) {
  return options.independent_chunks
             ? IndependentChunks(samples, options)
             : SplitAudio(samples, options, chunk_duration_seconds);
}

TranscriptionResult
JoinChunks(const std::vector<TranscriptionResult> &results) {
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

MossText::MossText(const std::filesystem::path &model_directory,
                   int audio_token_id)
    : audio_token_id_(audio_token_id), tokenizer_(model_directory) {
  for (char digit = '0'; digit <= '9'; ++digit) {
    const std::vector<int> ids = tokenizer_.Encode(std::string(1, digit));
    if (ids.size() != 1) {
      throw std::runtime_error(std::string("digit ") + digit +
                               " is not a single token");
    } else {
    }
    digit_token_ids_.push_back(ids[0]);
  }
  // "[S" at the start, but "][" and "S" after a timestamp.
  for (const char *label : {"[S0", "][S0"}) {
    const std::vector<int> ids = tokenizer_.Encode(label);
    speaker_token_ids_.push_back(ids.at(ids.size() - 2));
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
}

std::vector<int> MossText::AudioSpanIds(int audio_token_count) const {
  const int tokens_per_marker =
      static_cast<int>(audio_tokens_per_second_ *
                       static_cast<float>(time_marker_every_seconds_));
  if (!enable_time_marker_ || audio_token_count <= 0 ||
      time_marker_every_seconds_ <= 0 || tokens_per_marker <= 0) {
    return std::vector<int>(std::max(audio_token_count, 0), audio_token_id_);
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
      ids.insert(ids.end(), position - consumed, audio_token_id_);
      consumed = position;
    } else {
    }
    for (const char digit : std::to_string(seconds)) {
      ids.push_back(digit_token_ids_[digit - '0']);
    }
  }
  if (audio_token_count > consumed) {
    ids.insert(ids.end(), audio_token_count - consumed, audio_token_id_);
  } else {
  }
  return ids;
}

std::vector<int>
MossText::PromptIds(int audio_token_count,
                    const std::optional<std::string> &prompt) const {
  ValidatePrompt(prompt);
  const std::string instruction =
      StripUnicodeWhitespace(prompt.value_or("")).empty()
          ? std::string(kDefaultPrompt)
          : *prompt;
  const std::string rendered =
      instruction.find(kAudioPad) != std::string::npos
          ? instruction
          : "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n" +
                std::string(kAudioStart) + kAudioPad + kAudioEnd + "\n" +
                instruction + "<|im_end|>\n<|im_start|>assistant\n";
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

std::vector<int> MossText::GuessedIds(const MossOptions &options,
                                      int max_new_tokens) const {
  std::vector<int> ids = tokenizer_.Encode(options.guessed_text);
  ids.resize(std::min(ids.size(), static_cast<size_t>(max_new_tokens)));
  return ids;
}

// Over a few notification chimes in a silent track the
// decoder wrote [0.00][S01][0.20][0.20][S02]... to the budget, 2921 tokens
// for 102 seconds. The numbers count up, so IsTokenLoop sees no repeat.
bool MossText::IsTagLoop(const std::vector<int> &output_ids) const {
  if (output_ids.size() < kTagLoopTokens ||
      output_ids.size() % kTagLoopCheckTokens != 0) {
    return false;
  } else {
  }
  return IsTagsOnly(tokenizer_.Decode(
      std::vector<int>(output_ids.end() - kTagLoopTokens, output_ids.end()),
      true));
}

// note (XXXXRT): copies can differ in their digits, because repeated sentences
// can have timestamps or count up. Speaker labels have to be the same, because
// several people can say the same short reply in turn.
size_t MossText::CountWithoutRepeats(std::vector<int> output_ids) const {
  const auto contains = [](const std::vector<int> &ids, int token_id) {
    return std::find(ids.begin(), ids.end(), token_id) != ids.end();
  };
  bool is_in_label = false;
  for (int &token_id : output_ids) {
    if (!contains(digit_token_ids_, token_id)) {
      is_in_label = contains(speaker_token_ids_, token_id);
    } else if (!is_in_label) {
      token_id = digit_token_ids_.front();
    } else {
    }
  }
  const size_t count = output_ids.size();
  for (size_t unit = 1; kLeastCopies * unit <= count; ++unit) {
    size_t start = count - unit;
    while (start > 0 && output_ids[start - 1] == output_ids[start - 1 + unit]) {
      --start;
    }
    if (count - start >= std::max(kLeastRepeatedTokens, kLeastCopies * unit)) {
      return start + unit;
    } else {
    }
  }
  return count;
}

bool MossText::Commit(ChunkOutput &output, int token_id,
                      const MossOptions &options, int max_new_tokens) const {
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
  }
  // note (XXXXRT): the model can repeat a sentence to the budget, mostly on
  // silence. A person who repeats one does not speak that fast.
  const bool is_faster_than_speech =
      output.output_ids.size() * kSampleRate >
      kFastestTokensPerSecond * static_cast<size_t>(output.sample_count);
  if (options.stop_on_token_loop && is_faster_than_speech) {
    const size_t count = CountWithoutRepeats(output.output_ids);
    if (count < output.output_ids.size()) {
      output.output_ids.resize(count);
      output.finish_reason = FinishReason::kStop;
      return true;
    } else {
    }
  } else {
  }
  return static_cast<int>(output.output_ids.size()) >= max_new_tokens;
}

TranscriptionResult
MossText::ChunkResult(const ChunkOutput &output, double offset_seconds,
                      const DraftStatistics &draft_statistics) const {
  const std::string raw_text =
      StripUnicodeWhitespace(tokenizer_.Decode(output.output_ids, true));
  TranscriptionResult result;
  result.text = OffsetTimestampTags(raw_text, offset_seconds);
  result.segments = ParseSegments(
      raw_text, static_cast<double>(output.sample_count) / kSampleRate,
      offset_seconds);
  result.generated_token_count = static_cast<int>(output.output_ids.size());
  result.finish_reason = output.finish_reason;
  result.draft_statistics = draft_statistics;
  result.reused_prompt_token_count = output.reused_prompt_token_count;
  return result;
}

} // namespace moss
