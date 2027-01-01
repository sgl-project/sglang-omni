// SPDX-License-Identifier: Apache-2.0
#include "cohere2/cohere2_realtime.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "common/audio.h"
#include "common/text.h"

namespace cohere2_transcribe {

using omni_common::kSampleRate;
using omni_common::TranscriptionResult;

namespace {

bool IsSilent(const std::vector<float> &samples) {
  return omni_common::PeakIsSilent(samples.data(), samples.size(), kSilentPeak);
}

size_t SamplesOf(double seconds) {
  if (!std::isfinite(seconds) || seconds <= 0 ||
      seconds * kSampleRate > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("invalid realtime interval");
  } else {
    return static_cast<size_t>(std::lround(seconds * kSampleRate));
  }
}

} // namespace

RealtimeSettings MakeRealtimeSettings(int first_decode_ms,
                                      int decode_interval_ms,
                                      double max_segment_seconds) {
  RealtimeSettings settings;
  settings.first_decode_samples = SamplesOf(first_decode_ms / 1000.0);
  settings.decode_interval_samples = SamplesOf(decode_interval_ms / 1000.0);
  settings.max_segment_samples = SamplesOf(max_segment_seconds);
  if (settings.first_decode_samples == 0 ||
      settings.decode_interval_samples == 0 ||
      max_segment_seconds < kMinChunkLimitSeconds ||
      max_segment_seconds > kModelWindowSeconds) {
    throw std::invalid_argument(
        "the realtime cadence must be positive and the longest segment "
        "between 2 and 35 s");
  } else {
  }
  return settings;
}

Cohere2RealtimeSession::Cohere2RealtimeSession(
    omni_server::TranscriptionWorker &worker, TranscribeFn transcribe,
    Cohere2Options defaults, RealtimeSettings settings, Sender sender)
    : PreviewedRealtimeSession(worker, std::move(sender),
                               settings.max_segment_samples),
      transcribe_(std::move(transcribe)), settings_(settings),
      options_(std::move(defaults)) {}

void Cohere2RealtimeSession::UpdateSession(const nlohmann::json &session) {
  std::optional<std::string> language;
  if (session.contains("language")) {
    const nlohmann::json &value = session.at("language");
    try {
      if (value.is_null()) {
        language = "";
      } else if (value.is_string()) {
        language = LanguageCode(value.get<std::string>());
      } else {
        throw std::invalid_argument("language must be a string or null.");
      }
    } catch (const std::invalid_argument &error) {
      SendError("invalid_request_error", "invalid_language", error.what());
      return;
    }
  } else {
  }
  const nlohmann::json mode =
      session.value("transcript_mode", nlohmann::json());
  if (session.contains("transcript_mode") &&
      (!mode.is_string() || (mode != "verbatim" && mode != "clean"))) {
    SendError("invalid_request_error", "invalid_transcript_mode",
              "transcript_mode must be verbatim or clean.");
    return;
  } else {
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (language.has_value()) {
      options_.language = *language;
    } else {
    }
    if (mode.is_string()) {
      options_.transcript_mode = mode.get<std::string>();
    } else {
    }
  }
  Send({{"type", "transcription_session.updated"},
        {"session_id", session_id()}});
}

std::optional<size_t> Cohere2RealtimeSession::PreviewStart() {
  const size_t due_sample_count =
      previewed_sample_count_ > 0
          ? previewed_sample_count_ + settings_.decode_interval_samples
          : settings_.first_decode_samples;
  if (segment_.size() < due_sample_count || IsSilent(segment_)) {
    return std::nullopt;
  } else {
    return 0;
  }
}

size_t Cohere2RealtimeSession::FullSegmentCut() {
  return LiveCut(segment_, settings_.max_segment_samples);
}

size_t Cohere2RealtimeSession::RestCut() const {
  return CutChunks(segment_, settings_.max_segment_samples).front().second;
}

omni_server::Transcription Cohere2RealtimeSession::TranscriptionOf(
    std::shared_ptr<const Decode> decode) const {
  return [transcribe = transcribe_, options = options_,
          decode = std::move(decode)](const std::atomic<bool> &cancel) {
    if (IsSilent(decode->samples)) {
      return TranscriptionResult();
    } else {
      return transcribe(decode->samples, options, cancel);
    }
  };
}

void Cohere2RealtimeSession::Commit(const std::string &text,
                                    const TranscriptionResult &,
                                    nlohmann::ordered_json &) {
  committed_.push_back(text);
}

nlohmann::ordered_json Cohere2RealtimeSession::CompletedEvent() const {
  return {{"type", "transcription.completed"},
          {"text", omni_common::JoinTranscriptParts(committed_)}};
}

} // namespace cohere2_transcribe
