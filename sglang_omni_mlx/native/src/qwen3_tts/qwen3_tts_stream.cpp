// SPDX-License-Identifier: Apache-2.0
#include "qwen3_tts/qwen3_tts_stream.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string_view>
#include <typeinfo>
#include <utility>

#include "common/audio.h"
#include "common/generation.h"
#include "qwen3_tts/qwen3_tts_codec.h"

namespace mx = mlx::core;

namespace qwen3_tts {

namespace {

// 48 seconds of speech.
constexpr int kMaxReplyFrames = 600;

SamplingConfig ReplySampling() {
  SamplingConfig sampling;
  sampling.talker = {0.7f, 50, 1.0f};
  sampling.code_predictor = {0.7f, 50, 1.0f};
  return sampling;
}

bool IsNotAscii(char c) { return static_cast<unsigned char>(c) >= 0x80; }

// Text starting with c cannot continue the word before it.
bool StartsWord(char c) {
  return std::string_view(" \t\r\n").find(c) != std::string_view::npos ||
         IsNotAscii(c);
}

// Text after c cannot continue the word c ends.
bool EndsWord(char c) {
  return std::string_view(" \n.,;:!?").find(c) != std::string_view::npos ||
         IsNotAscii(c);
}

std::vector<float> DoubleSampleRate(const std::vector<float> &samples) {
  std::vector<float> doubled(samples.size() * 2);
  for (size_t i = 0; i < samples.size(); ++i) {
    const float next = i + 1 < samples.size() ? samples[i + 1] : samples[i];
    doubled[2 * i] = samples[i];
    doubled[2 * i + 1] = 0.5f * (samples[i] + next);
  }
  return doubled;
}

} // namespace

StreamingTtsEngine::StreamingTtsEngine(const StreamingTtsConfig &config)
    : config_(config), model_(config.model_dir) {
  for (const char *language : {"en", "zh"}) {
    voices_.emplace(language, Voice(config_.speaker, language));
  }
}

StreamingVoice StreamingTtsEngine::Voice(const std::string &speaker,
                                         const std::string &language) const {
  const auto prepared = voices_.find(language);
  if (speaker.empty() && prepared != voices_.end()) {
    return prepared->second;
  } else {
    return model_.PrepareVoice(speaker.empty() ? config_.speaker : speaker,
                               language == "zh" ? "chinese" : "english");
  }
}

void StreamingTtsEngine::Warmup() const {
  const std::atomic<bool> cancel = false;
  const std::vector<int> tokens = model_.EncodeText("Hi.");
  size_t position = 0;
  SpeechDecoder::StreamState decoder = model_.speech_decoder().NewStreamState();
  model_.GenerateStreaming(
      Voice("", "en"), ReplySampling(), /*max_frames=*/3, cancel,
      [&]() -> std::optional<int> {
        return position < tokens.size() ? std::optional(tokens[position++])
                                        : std::nullopt;
      },
      [&](const mx::array &codes) {
        model_.speech_decoder().DecodeStep(mx::reshape(codes, {1, -1}),
                                           decoder);
      },
      [](const std::function<void()> &slice) { slice(); });
}

StreamingTtsSession::StreamingTtsSession(const StreamingTtsEngine &engine,
                                         StreamingVoice voice,
                                         AudioCallback on_audio,
                                         SpeakingCallback on_speaking,
                                         omni_common::GpuTurnGate *gpu_gate)
    : engine_(engine), voice_(std::move(voice)), on_audio_(std::move(on_audio)),
      on_speaking_(std::move(on_speaking)), gpu_gate_(gpu_gate),
      thread_(&StreamingTtsSession::Run, this) {}

StreamingTtsSession::~StreamingTtsSession() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    is_stopping_ = true;
  }
  Interrupt();
  thread_.join();
}

void StreamingTtsSession::SliceTime::Add(double measured_ms) {
  // One slow slice should not hold back the many after it for long.
  estimate_ms_ = std::max(measured_ms, 0.9 * estimate_ms_ + 0.1 * measured_ms);
}

void StreamingTtsSession::FlushPendingText() {
  const std::vector<int> tokens = engine_.model().EncodeText(pending_text_);
  written_->tokens.insert(written_->tokens.end(), tokens.begin(), tokens.end());
  pending_text_.clear();
}

void StreamingTtsSession::EndText() {
  if (written_ != nullptr) {
    FlushPendingText();
    written_->has_text_ended = true;
    written_.reset();
  } else {
  }
}

void StreamingTtsSession::StartReply(int reply_id) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    EndText();
    written_ = std::make_shared<Reply>(reply_id);
    waiting_.push_back(written_);
  }
  changed_.notify_all();
}

void StreamingTtsSession::PushText(int reply_id, const std::string &delta) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (written_ == nullptr || written_->id != reply_id || delta.empty()) {
      return;
    } else if (StartsWord(delta.front())) {
      FlushPendingText();
    } else {
    }
    pending_text_ += delta;
    if (EndsWord(delta.back())) {
      FlushPendingText();
    } else {
    }
  }
  changed_.notify_all();
}

void StreamingTtsSession::FinishReply(int reply_id) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (written_ != nullptr && written_->id == reply_id) {
      EndText();
    } else {
    }
  }
  changed_.notify_all();
}

void StreamingTtsSession::Interrupt() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (spoken_ != nullptr) {
      spoken_->cancelled = true;
    } else {
    }
    waiting_.clear();
    written_.reset();
    pending_text_.clear();
  }
  changed_.notify_all();
  if (gpu_gate_ != nullptr) {
    gpu_gate_->NotifyCancel();
  } else {
  }
}

void StreamingTtsSession::WaitIdle() {
  std::unique_lock<std::mutex> lock(mutex_);
  changed_.wait(lock, [&] { return spoken_ == nullptr && waiting_.empty(); });
}

std::optional<int> StreamingTtsSession::NextToken(Reply &reply) {
  std::unique_lock<std::mutex> lock(mutex_);
  changed_.wait(lock, [&] {
    return reply.cancelled || reply.has_text_ended || !reply.tokens.empty();
  });
  if (reply.cancelled || reply.tokens.empty()) {
    return std::nullopt;
  } else {
    const int token = reply.tokens.front();
    reply.tokens.pop_front();
    return token;
  }
}

void StreamingTtsSession::RunSlice(SliceTime &time,
                                   const std::atomic<bool> &cancelled,
                                   const std::function<void()> &slice) {
  const auto measured = [&] {
    const auto start = std::chrono::steady_clock::now();
    slice();
    time.Add(std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - start)
                 .count());
  };
  if (gpu_gate_ == nullptr) {
    measured();
  } else if (!gpu_gate_->RunBackgroundSlice(time.estimate_ms(), cancelled,
                                            measured)) {
    throw omni_common::GenerationCancelled();
  } else {
  }
}

SpeechEnd StreamingTtsSession::Speak(Reply &reply) {
  const SpeechDecoder &decoder = engine_.model().speech_decoder();
  SpeechDecoder::StreamState state = decoder.NewStreamState();
  const omni_common::FinishReason reason = engine_.model().GenerateStreaming(
      voice_, ReplySampling(), kMaxReplyFrames, reply.cancelled,
      [&] { return NextToken(reply); },
      [&](const mx::array &codes) {
        std::vector<float> samples;
        RunSlice(decoder_time_, reply.cancelled, [&] {
          const mx::array audio =
              decoder.DecodeStep(mx::reshape(codes, {1, -1}), state);
          samples.assign(audio.data<float>(),
                         audio.data<float>() + audio.size());
        });
        if (engine_.output_sample_rate() == 2 * decoder.sample_rate()) {
          samples = DoubleSampleRate(samples);
        } else {
        }
        on_audio_({reply.id, omni_common::Pcm16Bytes(samples), std::nullopt});
      },
      [&](const std::function<void()> &slice) {
        RunSlice(talker_time_, reply.cancelled, slice);
      });
  return reason == omni_common::FinishReason::kLength ? SpeechEnd::kTruncated
                                                      : SpeechEnd::kCompleted;
}

void StreamingTtsSession::Run() {
  while (true) {
    std::shared_ptr<Reply> reply;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      changed_.wait(lock, [&] { return is_stopping_ || !waiting_.empty(); });
      if (is_stopping_) {
        return;
      } else {
      }
      reply = std::move(waiting_.front());
      waiting_.pop_front();
      spoken_ = reply;
    }

    on_speaking_(true, reply->id);
    std::optional<SpeechEnd> end;
    try {
      end = Speak(*reply);
    } catch (const omni_common::GenerationCancelled &) {
    } catch (const std::exception &error) {
      // The message could quote the reply.
      std::cerr << "qwen3_tts: a reply's speech failed: "
                << typeid(error).name() << "\n";
      end = SpeechEnd::kFailed;
    }
    if (end.has_value() && !reply->cancelled) {
      on_audio_({reply->id, "", end});
    } else {
    }
    on_speaking_(false, reply->id);

    {
      std::lock_guard<std::mutex> lock(mutex_);
      spoken_.reset();
    }
    changed_.notify_all();
  }
}

} // namespace qwen3_tts
