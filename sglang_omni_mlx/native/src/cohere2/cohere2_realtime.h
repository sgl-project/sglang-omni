// SPDX-License-Identifier: Apache-2.0
// Realtime Cohere Transcribe 2: previews re-encode the whole open segment,
// because attention spans the full input.
#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "cohere2/cohere2_transcriber.h"
#include "common/previewed_realtime.h"
#include "common/transcription.h"
#include "common/worker.h"

namespace cohere2_transcribe {

struct RealtimeSettings {
  // The first preview once the segment has this much audio, some of it
  // audible, then one each time it has grown by decode_interval_samples.
  size_t first_decode_samples = 0;
  size_t decode_interval_samples = 0;
  // A segment that reaches this much audio is finalized up to a quiet point
  // before it (LiveCut).
  size_t max_segment_samples = 0;
};

// Settings from milliseconds and seconds; throws std::invalid_argument for a
// cadence that is not positive or a longest segment outside 2 to 35 s.
RealtimeSettings MakeRealtimeSettings(int first_decode_ms,
                                      int decode_interval_ms,
                                      double max_segment_seconds);

class Cohere2RealtimeSession : public omni_server::PreviewedRealtimeSession {
public:
  // One decode, as Cohere2Transcriber::Transcribe runs it; a seam so tests can
  // drive the session without a checkpoint.
  using TranscribeFn = std::function<omni_common::TranscriptionResult(
      const std::vector<float> &, const Cohere2Options &,
      const std::atomic<bool> &)>;

  Cohere2RealtimeSession(omni_server::TranscriptionWorker &worker,
                         TranscribeFn transcribe, Cohere2Options defaults,
                         RealtimeSettings settings, Sender sender);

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

  TranscribeFn transcribe_;
  const RealtimeSettings settings_;
  Cohere2Options options_;
  std::vector<std::string> committed_;
};

} // namespace cohere2_transcribe
