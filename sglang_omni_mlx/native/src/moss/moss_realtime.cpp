// SPDX-License-Identifier: Apache-2.0
#include "moss/moss_realtime.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "common/audio.h"
#include "common/transcription.h"

namespace moss {

using omni_common::kSampleRate;
using omni_common::SpeakerSegmentsJson;
using omni_common::TranscriptionResult;

namespace {

// Note (Dayuxiaoshui): Voxt's Swift session: 4 s windows, and at most one
// preview a second of the last 2.5 s pending, once 1.25 s has arrived.
constexpr size_t kWindowSamples = 4 * kSampleRate;
constexpr size_t kPreviewSamples = kSampleRate * 5 / 2;
// 0.75 s, not Swift's 1.25 s: first text 0.55 s sooner, same finals (MacBook
// Air A/B, 3 runs per arm).
constexpr size_t kMinPreviewSamples = kSampleRate * 3 / 4;
constexpr auto kPreviewInterval = std::chrono::seconds(1);
// Note (Dayuxiaoshui): Voxt's intermediate budget, scaled by window length; a
// preview gets half a final window's, since it is decoded again.
constexpr int kMaxTokensPerPass = 1024;
constexpr double kPreviewTokensPerSecond = 16.0;
constexpr int kMinPreviewTokens = 48;
constexpr double kFinalTokensPerSecond = 32.0;
constexpr int kMinFinalTokens = 96;

int64_t SteadyClockMilliseconds(std::chrono::steady_clock::time_point time) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             time.time_since_epoch())
      .count();
}

} // namespace

MossRealtimeSession::MossRealtimeSession(
    omni_server::TranscriptionWorker &worker, TranscribeFn transcribe,
    Sender sender, ClockFn clock)
    : PreviewedRealtimeSession(worker, std::move(sender), kWindowSamples),
      transcribe_(std::move(transcribe)), clock_(std::move(clock)) {}

void MossRealtimeSession::UpdateSession(const nlohmann::json &session) {
  const nlohmann::json value = session.value("prompt", nlohmann::json());
  const std::optional<std::string> prompt =
      value.is_string() ? std::optional<std::string>(value.get<std::string>())
                        : std::nullopt;
  try {
    ValidatePrompt(prompt);
  } catch (const std::invalid_argument &error) {
    SendError("invalid_request_error", "invalid_prompt", error.what());
    return;
  }
  const nlohmann::json prime_value =
      session.value("prime_plain_text", nlohmann::json());
  const bool prime_plain_text =
      prime_value.is_boolean() && prime_value.get<bool>();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    prompt_ = prompt;
    prime_plain_text_ = prime_plain_text;
  }
  Send({{"type", "transcription_session.updated"}});
}

std::optional<size_t> MossRealtimeSession::PreviewStart() {
  const auto now = clock_();
  if (segment_.size() < kMinPreviewSamples ||
      (last_decode_time_.has_value() &&
       now - *last_decode_time_ < kPreviewInterval)) {
    return std::nullopt;
  } else {
    last_decode_time_ = now;
    return segment_.size() - std::min(segment_.size(), kPreviewSamples);
  }
}

size_t MossRealtimeSession::FullSegmentCut() {
  last_decode_time_ = clock_();
  return kWindowSamples;
}

size_t MossRealtimeSession::RestCut() const {
  if (segment_.size() >= 2 * kWindowSamples) {
    // Note (Dayuxiaoshui): a backlog goes out window by window; as one
    // window, as Swift sent it, it would hit the budget and lose its tail.
    return kWindowSamples;
  } else {
    // Note (Dayuxiaoshui): the rest is one window, as Swift ended; under
    // two windows it stays within the token budget.
    return segment_.size();
  }
}

omni_server::Transcription MossRealtimeSession::TranscriptionOf(
    std::shared_ptr<const Decode> decode) const {
  const double seconds =
      static_cast<double>(decode->samples.size()) / kSampleRate;
  const int token_count = static_cast<int>(
      std::ceil(seconds * (decode->is_final ? kFinalTokensPerSecond
                                            : kPreviewTokensPerSecond)));
  MossOptions options;
  options.prompt = prompt_;
  options.prime_plain_text = prime_plain_text_;
  options.window_offset_seconds =
      static_cast<double>(decode->start_sample) / kSampleRate;
  // Note (Dayuxiaoshui): Voxt's Swift session always applied both stops.
  options.stop_at_end_of_text = true;
  options.stop_on_token_loop = true;
  options.max_new_tokens = std::clamp(
      token_count, decode->is_final ? kMinFinalTokens : kMinPreviewTokens,
      kMaxTokensPerPass);
  return [transcribe = transcribe_, options = std::move(options),
          decode = std::move(decode)](const std::atomic<bool> &cancel) {
    return transcribe(decode->samples, options, cancel);
  };
}

void MossRealtimeSession::Commit(const std::string &text,
                                 const TranscriptionResult &result,
                                 nlohmann::ordered_json &event) {
  if (!text.empty()) {
    committed_texts_.push_back(text);
  } else {
  }
  committed_segments_.insert(committed_segments_.end(), result.segments.begin(),
                             result.segments.end());
  event["segments"] = SpeakerSegmentsJson(result.segments);
}

nlohmann::ordered_json MossRealtimeSession::CompletedEvent() const {
  std::string text;
  for (const std::string &part : committed_texts_) {
    text += (text.empty() ? "" : "\n") + part;
  }
  return {{"type", "transcription.completed"},
          {"text", text},
          {"segments", SpeakerSegmentsJson(committed_segments_)}};
}

// No prompt, transcript or speaker content. A stage's cost is the difference
// of two consecutive stamps.
void MossRealtimeSession::LogDecode(const Decode &decode,
                                    const TranscriptionResult &result) const {
  const nlohmann::ordered_json line = {
      {"event", "moss_preview_timing"},
      {"window_id", decode.segment_id},
      {"kind", decode.is_final ? "final" : "preview"},
      {"audio_sample_count", decode.samples.size()},
      {"append_at_ms", SteadyClockMilliseconds(decode.times.due)},
      {"decision_at_ms", SteadyClockMilliseconds(decode.times.decided)},
      {"submit_at_ms", SteadyClockMilliseconds(decode.times.submitted)},
      {"transcribe_started_at_ms",
       SteadyClockMilliseconds(decode.times.started)},
      {"transcribe_at_ms", SteadyClockMilliseconds(decode.times.finished)},
      {"publish_at_ms", SteadyClockMilliseconds(decode.times.published)},
      {"min_preview_samples", kMinPreviewSamples},
      {"verify_round_count", result.draft_statistics.verify_round_count},
      {"proposed_draft_token_count",
       result.draft_statistics.proposed_token_count},
      {"accepted_draft_token_count",
       result.draft_statistics.accepted_token_count}};
  std::cerr << line.dump() << "\n";
}

} // namespace moss
