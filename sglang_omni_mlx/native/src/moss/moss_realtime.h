// SPDX-License-Identifier: Apache-2.0
// MOSS-Transcribe-Diarize realtime over one socket: fixed windows finalized as
// audio arrives, with previews of the audio still pending, as Voxt's Swift
// streaming session runs the model.
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/previewed_realtime.h"
#include "common/transcription.h"
#include "common/worker.h"
#include "moss/moss_transcriber.h"
#include "nlohmann/json.hpp"

namespace moss {

class MossRealtimeSession : public omni_server::PreviewedRealtimeSession {
public:
  // One window's decode, as MossTranscriber::Transcribe runs it; a seam so
  // tests can drive scheduling without a checkpoint.
  using TranscribeFn = std::function<omni_common::TranscriptionResult(
      const std::vector<float> &, const MossOptions &,
      const std::atomic<bool> &)>;
  // steady_clock::now in production; tests inject a virtual clock so timed
  // scenarios are deterministic.
  using ClockFn = std::function<std::chrono::steady_clock::time_point()>;

  MossRealtimeSession(omni_server::TranscriptionWorker &worker,
                      TranscribeFn transcribe, Sender sender,
                      ClockFn clock = std::chrono::steady_clock::now);

private:
  void UpdateSession(const nlohmann::json &session) override;
  std::optional<size_t> PreviewStart() override;
  size_t FullSegmentCut() override;
  size_t RestCut() const override;
  omni_server::Transcription
  TranscriptionOf(std::shared_ptr<const Decode> decode) const override;
  void Commit(const std::string &text,
              const omni_common::TranscriptionResult &result,
              nlohmann::ordered_json &event) override;
  nlohmann::ordered_json CompletedEvent() const override;
  // Logs the decode's timing line.
  void LogDecode(const Decode &decode,
                 const omni_common::TranscriptionResult &result) const override;

  TranscribeFn transcribe_;
  ClockFn clock_;
  std::optional<std::string> prompt_;
  bool prime_plain_text_ = false;
  // When the last preview or full window's final started.
  std::optional<std::chrono::steady_clock::time_point> last_decode_time_;
  std::vector<std::string> committed_texts_;
  std::vector<omni_common::SpeakerSegment> committed_segments_;
};

} // namespace moss
