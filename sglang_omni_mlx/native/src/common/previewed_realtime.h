// SPDX-License-Identifier: Apache-2.0
// Scheduling shared by the realtime sessions that decode their open segment
// again as it grows.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "common/realtime_connection.h"
#include "common/transcription.h"
#include "common/worker.h"

namespace omni_server {

// Audio gathers in an open segment. Previews decode it as it stands; a final
// decode closes it once it is full or the client commits, and what the final
// leaves opens the next segment. The session has one decode on the worker at a
// time, and a final that is due cancels the preview in flight. A model says
// when previews start, where segments are cut and how one is transcribed.
class PreviewedRealtimeSession : public RealtimeConnection {
public:
  // A segment is full at max_segment_samples.
  PreviewedRealtimeSession(TranscriptionWorker &worker, Sender sender,
                           size_t max_segment_samples);

  bool Handle(const nlohmann::json &message) override;
  void Close() override;

protected:
  // A decode's steps on the steady clock.
  struct DecodeTimes {
    using TimePoint = std::chrono::steady_clock::time_point;
    // The append, commit or finished decode that made this one due.
    TimePoint due;
    TimePoint decided;
    TimePoint submitted;
    TimePoint started;
    TimePoint finished;
    TimePoint published;
  };

  struct Decode {
    bool is_final = false;
    int segment_id = 0;
    // The first sample's position in the session.
    int64_t start_sample = 0;
    std::vector<float> samples;
    DecodeTimes times;
  };

  // Applies a session.update's session object and answers the client; takes
  // mutex_ itself.
  virtual void UpdateSession(const nlohmann::json &session) = 0;

  // The rest run with mutex_ held.
  // The first sample of segment_ a preview due now decodes, or nothing; the
  // preview then starts.
  virtual std::optional<size_t> PreviewStart() = 0;
  // The samples the final of a full segment takes; the final then starts.
  virtual size_t FullSegmentCut() = 0;
  // The samples the next final takes once no more audio follows segment_.
  virtual size_t RestCut() const = 0;
  virtual Transcription
  TranscriptionOf(std::shared_ptr<const Decode> decode) const = 0;
  // Keeps a final's stripped text and result for CompletedEvent, and adds what
  // its event carries besides the text.
  virtual void Commit(const std::string &text,
                      const omni_common::TranscriptionResult &result,
                      nlohmann::ordered_json &event) = 0;
  // The event that answers transcription.done.
  virtual nlohmann::ordered_json CompletedEvent() const = 0;

  // Called without mutex_ after a decode's event is sent.
  virtual void LogDecode(const Decode &,
                         const omni_common::TranscriptionResult &) const {}

  // Session state; decodes finish on the worker thread.
  std::mutex mutex_;
  // The open segment's audio, from its start.
  std::vector<float> segment_;
  // The segment's length when its last preview started; 0 before one.
  size_t previewed_sample_count_ = 0;

private:
  void Append(const nlohmann::json &audio);
  bool SegmentIsFull() const { return segment_.size() >= max_segment_samples_; }
  // The decode now due, if any (mutex_ held).
  // Note (Dayuxiaoshui): returns nothing while a decode runs, so the session
  // never has two on the worker.
  std::shared_ptr<Decode> NextDecode(DecodeTimes::TimePoint due);
  // The segment's samples from start to end as a decode now running (mutex_
  // held).
  std::shared_ptr<Decode> StartDecode(bool is_final, size_t start, size_t end,
                                      DecodeTimes::TimePoint due);
  // The segment's first sample_count samples as its final decode; the rest
  // opens the next segment (mutex_ held).
  std::shared_ptr<Decode> StartFinal(size_t sample_count,
                                     DecodeTimes::TimePoint due);
  // TranscriptionOf, stamping when the worker starts it (mutex_ held).
  Transcription Job(const std::shared_ptr<Decode> &decode) const;
  // Queues decode on the worker; its completion publishes and starts the final
  // of a segment that filled meanwhile.
  void Submit(std::shared_ptr<Decode> decode, Transcription job,
              CancelFlag flag);
  void OnDecodeDone();
  void Publish(Decode &decode, const omni_common::TranscriptionResult &result);
  // Note (Dayuxiaoshui): finalizes all the audio that has arrived, after any
  // decode in flight.
  void Flush();
  // A final of the same audio is due, so the preview in flight is already
  // replaced (mutex_ held).
  void CancelPreviewLocked();

  TranscriptionWorker &worker_;
  const size_t max_segment_samples_;
  std::condition_variable decode_done_;
  int segment_id_ = 0;
  // The open segment's first sample in the session.
  int64_t segment_start_sample_ = 0;
  bool decoding_ = false;
  // decoding_ is a preview, and that preview's flag; a final keeps the
  // session's flag, so only previews are ever preempted.
  bool preview_in_flight_ = false;
  CancelFlag preview_cancel_ = NewCancelFlag();
};

} // namespace omni_server
