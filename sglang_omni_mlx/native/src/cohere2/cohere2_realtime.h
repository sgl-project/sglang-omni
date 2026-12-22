// SPDX-License-Identifier: Apache-2.0
// Realtime previews re-encode the open segment because attention spans the full
// input.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "cohere2/cohere2_transcriber.h"
#include "common/realtime_connection.h"
#include "common/transcription.h"
#include "common/worker.h"

namespace cohere2_transcribe {

struct RealtimeSettings {
  // The first preview once the segment has this much audio, some of it
  // audible, then one each time it has grown by decode_interval_samples.
  int first_decode_samples = 0;
  int decode_interval_samples = 0;
  // A segment that reaches this much audio is finalized up to a quiet point
  // before it (LiveCut).
  int max_segment_samples = 0;
};

// Settings from milliseconds and seconds; throws std::invalid_argument for a
// cadence that is not positive or a longest segment outside 2 to 35 s.
RealtimeSettings MakeRealtimeSettings(int first_decode_ms,
                                      int decode_interval_ms,
                                      double max_segment_seconds);

class Cohere2RealtimeSession : public omni_server::RealtimeConnection {
public:
  // One decode, as Cohere2Transcriber::Transcribe runs it; a seam so tests can
  // drive the session without a checkpoint.
  using TranscribeFn = std::function<omni_common::TranscriptionResult(
      const std::vector<float> &, const Cohere2Options &,
      const std::atomic<bool> &)>;

  Cohere2RealtimeSession(omni_server::TranscriptionWorker &worker,
                         TranscribeFn transcribe, Cohere2Options defaults,
                         RealtimeSettings settings, Sender sender);

  bool Handle(const nlohmann::json &message) override;
  void Close() override;

private:
  enum class Kind { kPreview, kFinal };

  struct Decode {
    Kind kind = Kind::kPreview;
    int segment_id = 0;
    std::vector<float> samples;
    Cohere2Options options;
  };

  void Append(const nlohmann::json &audio);
  // The decode now due, if any (mutex_ held).
  // Note (Dayuxiaoshui): returns nothing while a decode runs, so the session
  // never has two on the worker.
  std::optional<Decode> NextDecode();
  // The segment's first sample_count samples as its final decode; the rest
  // opens the next segment (mutex_ held).
  Decode TakeFinal(size_t sample_count);
  Cohere2Options DecodeOptions() const;
  omni_server::Transcription Job(const Decode &decode) const;
  // Queues decode on the worker; its completion publishes and starts the next
  // decode that came due meanwhile.
  void Submit(Decode decode, omni_server::CancelFlag flag);
  void OnDecodeDone();
  void Publish(const Decode &decode,
               const omni_common::TranscriptionResult &result);
  // Note (Dayuxiaoshui): finalizes all the audio that has arrived, after any
  // decode in flight.
  void Flush();
  void CancelPreviewLocked();

  omni_server::TranscriptionWorker &worker_;
  TranscribeFn transcribe_;
  const RealtimeSettings settings_;

  // Session state; decodes finish on the worker thread.
  std::mutex mutex_;
  std::condition_variable decode_done_;
  Cohere2Options options_;
  // The open segment's audio, from its start.
  std::vector<float> segment_;
  int segment_id_ = 0;
  // Samples appended over the whole session.
  int64_t received_samples_ = 0;
  // The segment's length when its last preview was taken; 0 before one.
  size_t previewed_samples_ = 0;
  // The segment has audio above the silence peak; it has no preview before.
  bool segment_is_audible_ = false;
  bool decoding_ = false;
  // Note (luwux): while a flush finalizes the audio, no decode starts from a
  // completion: the flush decodes all of it itself.
  bool flushing_ = false;
  bool preview_in_flight_ = false;
  omni_server::CancelFlag preview_cancel_ = omni_server::NewCancelFlag();
  std::vector<std::string> committed_;
};

} // namespace cohere2_transcribe
