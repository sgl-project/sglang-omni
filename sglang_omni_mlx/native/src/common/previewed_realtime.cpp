// SPDX-License-Identifier: Apache-2.0
#include "common/previewed_realtime.h"

#include <utility>

#include "common/audio.h"
#include "common/text.h"

namespace omni_server {

using omni_common::TranscriptionResult;
using Clock = std::chrono::steady_clock;

namespace {

// Note (luwux): a session takes one day of audio at most, so the audio it
// holds and the text it keeps stay bounded.
constexpr int64_t kMaxSessionSamples =
    int64_t{24} * 60 * 60 * omni_common::kSampleRate;

} // namespace

PreviewedRealtimeSession::PreviewedRealtimeSession(TranscriptionWorker &worker,
                                                   Sender sender,
                                                   size_t max_segment_samples)
    : RealtimeConnection(std::move(sender)), worker_(worker),
      max_segment_samples_(max_segment_samples) {}

void PreviewedRealtimeSession::Close() {
  {
    // Under the lock, so that a decode finishing now starts no other.
    std::lock_guard<std::mutex> lock(mutex_);
    cancel_->store(true);
    CancelPreviewLocked();
  }
  RealtimeConnection::Close();
}

void PreviewedRealtimeSession::CancelPreviewLocked() {
  if (preview_in_flight_) {
    preview_cancel_->store(true);
  } else {
  }
}

bool PreviewedRealtimeSession::Handle(const nlohmann::json &message) {
  const nlohmann::json type = message.value("type", nlohmann::json());
  if (type == "session.update") {
    const std::optional<nlohmann::json> session = ManualTurnSession(message);
    if (session.has_value()) {
      UpdateSession(*session);
    } else {
    }
    return true;
  } else if (type == "input_audio_buffer.append") {
    Append(message.value("audio", nlohmann::json()));
    return true;
  } else if (type == "input_audio_buffer.commit") {
    Flush();
    return true;
  } else if (type == "transcription.done") {
    Flush();
    nlohmann::ordered_json completed;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      completed = CompletedEvent();
    }
    Send(std::move(completed));
    return false;
  } else {
    SendError("invalid_request_error", "invalid_event", "Unknown event type.");
    return true;
  }
}

void PreviewedRealtimeSession::Append(const nlohmann::json &audio) {
  const Clock::time_point appended_at = Clock::now();
  const std::optional<std::vector<float>> appended = AppendedSamples(audio);
  if (!appended.has_value()) {
    return;
  } else {
  }
  std::shared_ptr<Decode> decode;
  Transcription job;
  CancelFlag flag;
  bool is_too_long = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    is_too_long = segment_start_sample_ +
                      static_cast<int64_t>(segment_.size() + appended->size()) >
                  kMaxSessionSamples;
    if (!is_too_long) {
      segment_.insert(segment_.end(), appended->begin(), appended->end());
      decode = NextDecode(appended_at);
    } else {
    }
    if (decode != nullptr) {
      job = Job(decode);
      flag = decode->is_final ? cancel_ : preview_cancel_;
    } else {
    }
  }
  if (is_too_long) {
    SendError("invalid_request_error", "session_too_long",
              "A session takes at most 24 hours of audio.");
  } else if (decode != nullptr) {
    Submit(std::move(decode), std::move(job), std::move(flag));
  } else {
  }
}

std::shared_ptr<PreviewedRealtimeSession::Decode>
PreviewedRealtimeSession::NextDecode(DecodeTimes::TimePoint due) {
  if (cancel_->load()) {
    return nullptr;
  } else if (decoding_) {
    // A full segment outranks the preview in flight: cancelling it starts the
    // segment's final at the preview's completion, not after work it replaces.
    if (SegmentIsFull()) {
      CancelPreviewLocked();
    } else {
    }
    return nullptr;
  } else if (SegmentIsFull()) {
    return StartFinal(FullSegmentCut(), due);
  } else {
  }
  const std::optional<size_t> preview_start = PreviewStart();
  if (!preview_start.has_value()) {
    return nullptr;
  } else {
  }
  previewed_sample_count_ = segment_.size();
  preview_in_flight_ = true;
  preview_cancel_ = NewCancelFlag();
  return StartDecode(false, *preview_start, segment_.size(), due);
}

std::shared_ptr<PreviewedRealtimeSession::Decode>
PreviewedRealtimeSession::StartDecode(bool is_final, size_t start, size_t end,
                                      DecodeTimes::TimePoint due) {
  const auto decode = std::make_shared<Decode>();
  decode->is_final = is_final;
  decode->segment_id = segment_id_;
  decode->start_sample = segment_start_sample_ + static_cast<int64_t>(start);
  decode->samples.assign(segment_.begin() + start, segment_.begin() + end);
  decode->times.due = due;
  decode->times.decided = Clock::now();
  decoding_ = true;
  return decode;
}

std::shared_ptr<PreviewedRealtimeSession::Decode>
PreviewedRealtimeSession::StartFinal(size_t sample_count,
                                     DecodeTimes::TimePoint due) {
  std::shared_ptr<Decode> decode = StartDecode(true, 0, sample_count, due);
  segment_.erase(segment_.begin(), segment_.begin() + sample_count);
  segment_start_sample_ += static_cast<int64_t>(sample_count);
  segment_id_ += 1;
  previewed_sample_count_ = 0;
  return decode;
}

Transcription
PreviewedRealtimeSession::Job(const std::shared_ptr<Decode> &decode) const {
  return [decode, transcription = TranscriptionOf(decode)](
             const std::atomic<bool> &cancel) {
    decode->times.started = Clock::now();
    return transcription(cancel);
  };
}

void PreviewedRealtimeSession::Submit(std::shared_ptr<Decode> decode,
                                      Transcription job, CancelFlag flag) {
  std::weak_ptr<PreviewedRealtimeSession> weak_self =
      std::static_pointer_cast<PreviewedRealtimeSession>(shared_from_this());
  const CancelFlag callback_flag = flag;
  decode->times.submitted = Clock::now();
  worker_.Submit(
      std::move(job), std::move(flag),
      [weak_self, decode = std::move(decode), flag = callback_flag](
          std::optional<TranscriptionResult> result, std::exception_ptr error) {
        const std::shared_ptr<PreviewedRealtimeSession> self = weak_self.lock();
        if (!self) {
          return;
        } else if (error) {
          self->ReportDecodeFailure(error);
        } else if (!decode->is_final && flag->load()) {
          // The transcriber can return after its last cancellation check; the
          // cancelled preview's result is already replaced, so it is dropped.
        } else {
          self->Publish(*decode, *result);
        }
        self->OnDecodeDone();
      });
}

void PreviewedRealtimeSession::OnDecodeDone() {
  const Clock::time_point finished_at = Clock::now();
  std::shared_ptr<Decode> next;
  Transcription job;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    decoding_ = false;
    preview_in_flight_ = false;
    // A segment that filled while this decode ran is due now, not at the next
    // append or commit; a cancelled preview's completion starts it.
    if (SegmentIsFull()) {
      next = NextDecode(finished_at);
    } else {
    }
    if (next != nullptr) {
      job = Job(next);
    } else {
    }
  }
  decode_done_.notify_all();
  if (next != nullptr) {
    Submit(std::move(next), std::move(job), cancel_);
  } else {
  }
}

void PreviewedRealtimeSession::Publish(Decode &decode,
                                       const TranscriptionResult &result) {
  decode.times.finished = Clock::now();
  const std::string text = omni_common::StripUnicodeWhitespace(result.text);
  // Note (Dayuxiaoshui): an empty preview is still sent, to clear the one on
  // screen.
  nlohmann::ordered_json event = {{"type", "transcription.segment"},
                                  {"segment_id", decode.segment_id},
                                  {"text", text},
                                  {"is_final", decode.is_final}};
  if (decode.is_final) {
    // Note (Dayuxiaoshui): a final is committed before its event is sent, so a
    // client that has seen every segment has seen everything committed.
    std::lock_guard<std::mutex> lock(mutex_);
    Commit(text, result, event);
  } else {
  }
  Send(std::move(event));
  decode.times.published = Clock::now();
  LogDecode(decode, result);
}

void PreviewedRealtimeSession::Flush() {
  const Clock::time_point committed_at = Clock::now();
  while (true) {
    std::shared_ptr<Decode> decode;
    Transcription job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      CancelPreviewLocked();
      decode_done_.wait(lock, [&] { return !decoding_; });
      if (segment_.empty()) {
        return;
      } else {
      }
      decode = StartFinal(RestCut(), committed_at);
      job = Job(decode);
    }
    try {
      decode->times.submitted = Clock::now();
      Publish(*decode, worker_.Transcribe(std::move(job), cancel_));
    } catch (...) {
      ReportDecodeFailure(std::current_exception());
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      decoding_ = false;
    }
    decode_done_.notify_all();
  }
}

} // namespace omni_server
