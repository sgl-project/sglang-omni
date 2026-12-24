// SPDX-License-Identifier: Apache-2.0
// Decoupled asynchronous Talker backends for AmphionLive-1.0 MLX:
// 1) "qwen3_tts": reuses existing native MLX Qwen3-TTS-12Hz-0.6B-CustomVoice
//    (0.6B, streaming 12 Hz frames, preset speakers including "serena")
// 2) "none": silent/text-only backend for transcripts and tool calls only
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "qwen3_tts/qwen3_tts_model.h"

namespace amphionlive {

// Deadline-aware Thinker-priority GPU scheduler for single-GPU Apple Silicon
// co-residency (Thinker 9B + Qwen3-TTS 0.6B sharing unified Metal stream).
// Ensures Thinker never blocks behind an unscheduled Talker frame, and Talker
// only admits a new GPU slice if it fits before Thinker's next 80 ms release.
class GpuTurnGate {
public:
  // RAII guard for Thinker GPU turns so exceptions never leak gpu_busy_.
  class ThinkerGuard {
  public:
    ThinkerGuard(GpuTurnGate *gate,
                 std::chrono::steady_clock::time_point next_release =
                     std::chrono::steady_clock::time_point::min())
        : gate_(gate), next_release_(next_release) {
      if (gate_) {
        gate_->BeginThinker();
      }
    }
    ~ThinkerGuard() {
      if (gate_) {
        gate_->EndThinker(next_release_);
      }
    }
    ThinkerGuard(const ThinkerGuard &) = delete;
    ThinkerGuard &operator=(const ThinkerGuard &) = delete;
    void SetNextRelease(std::chrono::steady_clock::time_point next_release) {
      next_release_ = next_release;
    }

  private:
    GpuTurnGate *gate_;
    std::chrono::steady_clock::time_point next_release_;
  };

  void BeginThinker();
  void EndThinker(std::chrono::steady_clock::time_point next_release);
  void ClearDeadline();
  void NotifyCancel();

  // Execute `fn` inside an exclusive Talker GPU slice once Thinker is idle AND
  // `now + est_ms + guard_ms < next_thinker_release` (if paced). Returns false
  // if `cancel` fired while waiting.
  bool RunTalkerSlice(double est_ms, const std::atomic<bool> &cancel,
                      const std::function<void()> &fn);

private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool thinker_waiting_ = false;
  bool gpu_busy_ = false;
  bool has_deadline_ = false;
  std::chrono::steady_clock::time_point next_release_{};
  double guard_ms_ = 1.0;
};

struct TalkerConfig {
  // "none" or "qwen3_tts"
  std::string backend = "none";

  // Output sample rate emitted to clients (24000 or 48000; Qwen3-TTS native
  // is 24000 Hz and upsamples 2x to 48000 Hz if requested).
  int output_sample_rate = 24000;

  // For backend == "qwen3_tts":
  std::filesystem::path qwen3_tts_dir;
  std::string speaker = "serena";
  std::string language = "auto";
  // Frames per stateful DecodeStep chunk for the first chunk (1 = ~83 ms
  // audio, lowest TTFA; 2 = ~167 ms).
  int first_chunk_frames = 1;
};

struct TalkerAudioChunk {
  int reply_id = 0;
  std::vector<uint8_t> pcm16_bytes;
  bool is_final = false;
  double ttfa_ms = -1.0;
};

// Shared model holder (holds loaded Qwen3-TTS weights once when
// backend == "qwen3_tts").
class TalkerEngine {
public:
  explicit TalkerEngine(const TalkerConfig &config);

  const TalkerConfig &config() const { return config_; }
  int output_sample_rate() const { return config_.output_sample_rate; }
  const qwen3_tts::Qwen3TtsModel *qwen3_tts() const {
    return qwen3_tts_model_.get();
  }
  const std::vector<std::string> &voices() const { return voices_; }
  const qwen3_tts::Qwen3TtsModel::StreamingPrefix *
  streaming_prefix(const std::string &language = "") const;
  // Maps short session language codes ("en", "zh") to Qwen3-TTS language names.
  static std::string ResolveTtsLanguage(const std::string &session_lang,
                                        const std::string &fallback_lang);
  // Pre-compile Qwen3-TTS Metal shaders (talker + code predictor + vocoder)
  // before serving so live replies hit low TTFA without stalling Thinker.
  void Warmup() const;

private:
  TalkerConfig config_;
  std::unique_ptr<qwen3_tts::Qwen3TtsModel> qwen3_tts_model_;
  std::vector<std::string> voices_;
  std::map<std::string, qwen3_tts::Qwen3TtsModel::StreamingPrefix>
      streaming_prefixes_;
};

// Per-session decoupled asynchronous Talker stream. Thinker pushes text deltas
// without ever blocking; audio chunks arrive via callback; Interrupt() cancels
// in-flight synthesis immediately on barge-in yield.
class TalkerStream {
public:
  using AudioCallback = std::function<void(const TalkerAudioChunk &)>;
  using SpeakingCallback = std::function<void(bool speaking, int reply_id)>;

  TalkerStream(const TalkerEngine &engine, AudioCallback on_audio,
               SpeakingCallback on_speaking = nullptr,
               GpuTurnGate *gpu_gate = nullptr,
               std::string session_language = "",
               std::string speaker_override = "");
  ~TalkerStream();

  TalkerStream(const TalkerStream &) = delete;
  TalkerStream &operator=(const TalkerStream &) = delete;

  void StartReply(int reply_id);
  void PushTextDelta(int reply_id, const std::string &delta);
  void FinishReply(int reply_id);
  void Interrupt(int reply_id);
  void WaitIdle();

private:
  struct ReplyTokenQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int> tokens;
    bool finished = false;
    bool cancelled = false;
  };

  struct ReplyJob {
    int reply_id = 0;
    std::shared_ptr<ReplyTokenQueue> token_stream;
  };

  void WorkerLoop();
  void FlushPendingTextToStreamLocked(
      const qwen3_tts::Qwen3TtsModel *tts,
      const std::shared_ptr<ReplyTokenQueue> &stream);
  void SynthesizeQwen3Tts(const ReplyJob &job, const std::atomic<bool> &cancel);
  void EmitPcmFloat(int reply_id, const std::vector<float> &samples,
                    int src_rate, bool is_final);

  const TalkerEngine &engine_;
  AudioCallback on_audio_;
  SpeakingCallback on_speaking_;
  GpuTurnGate *gpu_gate_ = nullptr;
  std::string tts_language_;
  std::string speaker_;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable idle_cv_;
  bool stop_ = false;
  bool busy_ = false;
  int active_reply_id_ = -1;
  std::string pending_text_;
  std::shared_ptr<ReplyTokenQueue> active_stream_;
  std::deque<ReplyJob> queue_;
  std::shared_ptr<std::atomic<bool>> current_cancel_;
  std::thread worker_;
};

} // namespace amphionlive
