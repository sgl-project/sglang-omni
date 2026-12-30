// SPDX-License-Identifier: Apache-2.0
// Speaks replies while their text is still being written, on a GPU shared
// with a loop that has a deadline.
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "common/gpu_turn_gate.h"
#include "qwen3_tts/qwen3_tts_model.h"

namespace qwen3_tts {

struct StreamingTtsConfig {
  std::filesystem::path model_dir;
  std::string speaker = "serena";
  // 24000, the model's own rate, or 48000.
  int output_sample_rate = 24000;
};

enum class SpeechEnd {
  kCompleted,
  kTruncated, // at the frame limit
  kFailed,
};

struct SpeechChunk {
  int reply_id = 0;
  std::string pcm16;
  // Set on a reply's last chunk, which holds no audio.
  std::optional<SpeechEnd> end;
};

// The model and its default speaker's voices, shared by the sessions.
class StreamingTtsEngine {
public:
  // Throws std::invalid_argument for an unknown speaker.
  explicit StreamingTtsEngine(const StreamingTtsConfig &config);

  const Qwen3TtsModel &model() const { return model_; }
  int output_sample_rate() const { return config_.output_sample_rate; }
  // speaker reading text in language, "en" or "zh"; an empty speaker is the
  // default one, whose voices are prepared in advance.
  StreamingVoice Voice(const std::string &speaker,
                       const std::string &language) const;
  // Runs every kind of step once, so that no session waits for Metal to
  // compile its kernels.
  void Warmup() const;

private:
  StreamingTtsConfig config_;
  Qwen3TtsModel model_;
  std::map<std::string, StreamingVoice> voices_; // by language
};

// Speaks one session's replies in order on a thread of its own. A reply that
// is interrupted sends no last chunk.
class StreamingTtsSession {
public:
  using AudioCallback = std::function<void(const SpeechChunk &)>;
  // Whether a reply's speech is being generated.
  using SpeakingCallback = std::function<void(bool speaking, int reply_id)>;

  // Both callbacks run on the session's thread. gpu_gate may be null.
  StreamingTtsSession(const StreamingTtsEngine &engine, StreamingVoice voice,
                      AudioCallback on_audio, SpeakingCallback on_speaking,
                      omni_common::GpuTurnGate *gpu_gate);
  ~StreamingTtsSession();

  StreamingTtsSession(const StreamingTtsSession &) = delete;
  StreamingTtsSession &operator=(const StreamingTtsSession &) = delete;

  // Ends the text of the reply before it, if that is still open.
  void StartReply(int reply_id);
  // Text for any reply but the one started last is dropped.
  void PushText(int reply_id, const std::string &delta);
  void FinishReply(int reply_id);
  // Drops every reply, spoken or waiting.
  void Interrupt();
  // Waits until every reply has been spoken; their text must have ended.
  void WaitIdle();

private:
  struct Reply {
    explicit Reply(int reply_id) : id(reply_id) {}

    const int id;
    std::atomic<bool> cancelled = false;
    // Guarded by the session's mutex.
    std::deque<int> tokens;
    bool has_text_ended = false;
  };

  // How long one kind of GPU slice takes, from those before it.
  class SliceTime {
  public:
    double estimate_ms() const { return estimate_ms_; }
    void Add(double measured_ms);

  private:
    // Until the first has been measured.
    double estimate_ms_ = 15.0;
  };

  void Run();
  SpeechEnd Speak(Reply &reply);
  void RunSlice(SliceTime &time, const std::atomic<bool> &cancelled,
                const std::function<void()> &slice);
  std::optional<int> NextToken(Reply &reply);
  void FlushPendingText();
  void EndText();

  const StreamingTtsEngine &engine_;
  const StreamingVoice voice_;
  const AudioCallback on_audio_;
  const SpeakingCallback on_speaking_;
  omni_common::GpuTurnGate *const gpu_gate_;

  // Only the session's thread uses these.
  SliceTime talker_time_;
  SliceTime decoder_time_;

  std::mutex mutex_;
  std::condition_variable changed_;
  bool is_stopping_ = false;
  std::shared_ptr<Reply> spoken_;
  std::deque<std::shared_ptr<Reply>> waiting_;
  // The reply whose text is still being written, and the end of that text
  // that may be part of a longer word.
  std::shared_ptr<Reply> written_;
  std::string pending_text_;
  std::thread thread_;
};

} // namespace qwen3_tts
