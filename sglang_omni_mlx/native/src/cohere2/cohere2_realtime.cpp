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

// Note (luwux): a session takes one day of audio at most, so the audio it
// holds and the text it keeps stay bounded.
constexpr int64_t kMaxSessionSeconds = 24 * 60 * 60;

bool IsSilent(const std::vector<float> &samples) {
  return omni_common::PeakIsSilent(samples.data(), samples.size(), kSilentPeak);
}

int SamplesOf(double seconds) {
  if (!std::isfinite(seconds) || seconds <= 0 ||
      seconds * kSampleRate > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("invalid realtime interval");
  } else {
    return static_cast<int>(std::lround(seconds * kSampleRate));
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
  if (settings.first_decode_samples <= 0 ||
      settings.decode_interval_samples <= 0 ||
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
    : RealtimeConnection(std::move(sender)), worker_(worker),
      transcribe_(std::move(transcribe)), settings_(settings),
      options_(std::move(defaults)) {}

void Cohere2RealtimeSession::Close() {
  {
    // Under the lock, so that a decode finishing now starts no other.
    std::lock_guard<std::mutex> lock(mutex_);
    cancel_->store(true);
    CancelPreviewLocked();
  }
  RealtimeConnection::Close();
}

void Cohere2RealtimeSession::CancelPreviewLocked() {
  if (preview_in_flight_) {
    preview_cancel_->store(true);
  } else {
  }
}

bool Cohere2RealtimeSession::Handle(const nlohmann::json &message) {
  const nlohmann::json type = message.value("type", nlohmann::json());
  if (type == "session.update") {
    const std::optional<nlohmann::json> session = ManualTurnSession(message);
    if (!session.has_value()) {
      return true;
    } else {
    }
    std::optional<std::string> language;
    if (session->contains("language")) {
      const nlohmann::json &value = session->at("language");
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
        return true;
      }
    } else {
    }
    const nlohmann::json mode =
        session->value("transcript_mode", nlohmann::json());
    if (session->contains("transcript_mode") &&
        (!mode.is_string() || (mode != "verbatim" && mode != "clean"))) {
      SendError("invalid_request_error", "invalid_transcript_mode",
                "transcript_mode must be verbatim or clean.");
      return true;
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
    return true;
  } else if (type == "input_audio_buffer.append") {
    Append(message.value("audio", nlohmann::json()));
    return true;
  } else if (type == "input_audio_buffer.commit") {
    Flush();
    return true;
  } else if (type == "transcription.done") {
    Flush();
    std::vector<std::string> committed;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      committed = committed_;
    }
    Send({{"type", "transcription.completed"},
          {"text", omni_common::JoinTranscriptParts(committed)}});
    return false;
  } else {
    SendError("invalid_request_error", "invalid_event", "Unknown event type.");
    return true;
  }
}

void Cohere2RealtimeSession::Append(const nlohmann::json &audio) {
  const std::optional<std::vector<float>> appended = AppendedSamples(audio);
  if (!appended.has_value()) {
    return;
  } else {
  }
  std::optional<Decode> decode;
  omni_server::CancelFlag flag;
  {
    std::unique_lock<std::mutex> lock(mutex_);
    if (received_samples_ + static_cast<int64_t>(appended->size()) >
        kMaxSessionSeconds * kSampleRate) {
      lock.unlock();
      SendError("invalid_request_error", "session_too_long",
                "A session takes at most 24 hours of audio.");
      return;
    } else {
    }
    received_samples_ += static_cast<int64_t>(appended->size());
    segment_.insert(segment_.end(), appended->begin(), appended->end());
    segment_is_audible_ = segment_is_audible_ || !IsSilent(*appended);
    decode = NextDecode();
    if (!decode.has_value()) {
      return;
    } else {
    }
    flag = decode->kind == Kind::kPreview ? preview_cancel_ : cancel_;
  }
  Submit(std::move(*decode), std::move(flag));
}

Cohere2RealtimeSession::Decode
Cohere2RealtimeSession::TakeFinal(size_t sample_count) {
  Decode decode;
  decode.options = DecodeOptions();
  decode.kind = Kind::kFinal;
  decode.segment_id = segment_id_++;
  decode.samples.assign(segment_.begin(), segment_.begin() + sample_count);
  segment_.erase(segment_.begin(), segment_.begin() + sample_count);
  previewed_samples_ = 0;
  segment_is_audible_ = !IsSilent(segment_);
  return decode;
}

std::optional<Cohere2RealtimeSession::Decode>
Cohere2RealtimeSession::NextDecode() {
  const size_t length = segment_.size();
  const bool is_full =
      length >= static_cast<size_t>(settings_.max_segment_samples);
  if (flushing_ || cancel_->load()) {
    return std::nullopt;
  } else if (decoding_) {
    // A full segment outranks the preview in flight: cancelling it starts the
    // final as soon as the worker is free.
    if (is_full) {
      CancelPreviewLocked();
    } else {
    }
    return std::nullopt;
  } else {
  }
  Decode decode;
  if (is_full) {
    decode = TakeFinal(LiveCut(segment_, settings_.max_segment_samples));
  } else if (!segment_is_audible_ ||
             length < static_cast<size_t>(settings_.first_decode_samples) ||
             (previewed_samples_ > 0 &&
              length <
                  previewed_samples_ +
                      static_cast<size_t>(settings_.decode_interval_samples))) {
    return std::nullopt;
  } else {
    decode.options = DecodeOptions();
    decode.kind = Kind::kPreview;
    decode.segment_id = segment_id_;
    decode.samples = segment_;
    previewed_samples_ = length;
  }
  preview_in_flight_ = decode.kind == Kind::kPreview;
  if (preview_in_flight_) {
    preview_cancel_ = omni_server::NewCancelFlag();
  } else {
  }
  decoding_ = true;
  return decode;
}

Cohere2Options Cohere2RealtimeSession::DecodeOptions() const {
  Cohere2Options options = options_;
  options.max_new_tokens = 0;
  options.stop_on_token_loop = true;
  return options;
}

omni_server::Transcription
Cohere2RealtimeSession::Job(const Decode &decode) const {
  return [transcribe = transcribe_, samples = decode.samples,
          options = decode.options](const std::atomic<bool> &cancel) {
    if (IsSilent(samples)) {
      return TranscriptionResult();
    } else {
      return transcribe(samples, options, cancel);
    }
  };
}

void Cohere2RealtimeSession::Submit(Decode decode,
                                    omni_server::CancelFlag flag) {
  omni_server::Transcription job = Job(decode);
  std::weak_ptr<Cohere2RealtimeSession> weak_self =
      std::static_pointer_cast<Cohere2RealtimeSession>(shared_from_this());
  const omni_server::CancelFlag callback_flag = flag;
  worker_.Submit(
      std::move(job), std::move(flag),
      [weak_self, decode = std::move(decode), flag = callback_flag](
          std::optional<TranscriptionResult> result, std::exception_ptr error) {
        const std::shared_ptr<Cohere2RealtimeSession> self = weak_self.lock();
        if (!self) {
          return;
        } else if (error) {
          self->ReportDecodeFailure(error);
        } else if (decode.kind == Kind::kPreview && flag->load()) {
          // Note (luwux): a cancelled preview that returned after its last
          // check: a final of the same audio replaces it.
        } else {
          self->Publish(decode, *result);
        }
        self->OnDecodeDone();
      });
}

void Cohere2RealtimeSession::OnDecodeDone() {
  std::optional<Decode> next;
  omni_server::CancelFlag flag;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    decoding_ = false;
    preview_in_flight_ = false;
    // Audio that arrived while this decode ran may have made the next one
    // due; it starts now rather than at the next append.
    next = NextDecode();
    if (next.has_value()) {
      flag = next->kind == Kind::kPreview ? preview_cancel_ : cancel_;
    } else {
    }
  }
  decode_done_.notify_all();
  if (next.has_value()) {
    Submit(std::move(*next), std::move(flag));
  } else {
  }
}

void Cohere2RealtimeSession::Publish(const Decode &decode,
                                     const TranscriptionResult &result) {
  const std::string text = omni_common::StripUnicodeWhitespace(result.text);
  if (decode.kind == Kind::kFinal) {
    std::lock_guard<std::mutex> lock(mutex_);
    committed_.push_back(text);
  } else {
  }
  // Note (Dayuxiaoshui): an empty preview is still sent, to clear the one on
  // screen.
  Send({{"type", "transcription.segment"},
        {"segment_id", decode.segment_id},
        {"text", text},
        {"is_final", decode.kind == Kind::kFinal}});
}

void Cohere2RealtimeSession::Flush() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    flushing_ = true;
    // The flush's final replaces the preview in flight.
    CancelPreviewLocked();
  }
  while (true) {
    Decode decode;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      decode_done_.wait(lock, [&] { return !decoding_; });
      const size_t length = segment_.size();
      if (length == 0) {
        flushing_ = false;
        return;
      } else if (length > static_cast<size_t>(settings_.max_segment_samples)) {
        decode = TakeFinal(
            CutChunks(segment_, settings_.max_segment_samples).front().second);
      } else {
        decode = TakeFinal(length);
      }
      decoding_ = true;
    }
    try {
      Publish(decode, worker_.Transcribe(Job(decode), cancel_));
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

} // namespace cohere2_transcribe
