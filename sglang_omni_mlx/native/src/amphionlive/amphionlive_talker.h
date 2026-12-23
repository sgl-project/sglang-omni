// SPDX-License-Identifier: Apache-2.0
// Decoupled asynchronous Talker backends for AmphionLive-1.0 MLX:
// 1) "qwen3_tts": reuses existing native MLX Qwen3-TTS-12Hz-0.6B-CustomVoice
//    (0.6B, streaming 12 Hz frames, preset speakers including "serena")
// 2) "http": calls OpenAI-compatible POST /v1/audio/speech (e.g., MOSS
//    https://api.mosi.cn/v1/audio/speech with moss-tts-2.0-flash-preview)
// 3) "none": silent/text-only backend for zero-overhead Thinker profiling
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "qwen3_tts/qwen3_tts_model.h"

namespace amphionlive {

// Deadline-aware Thinker-priority GPU scheduler for single-GPU Apple Silicon
// co-residency (Thinker 9B + Qwen3-TTS 0.6B sharing 10 GPU cores).
// Ensures Thinker never blocks behind an unscheduled Talker frame, and Talker
// only admits a new GPU slice if it fits before Thinker's next 80 ms release!
class GpuTurnGate {
public:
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
  // "none", "qwen3_tts", or "http"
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
  int min_clause_chars = 16;

  // For backend == "http":
  std::string http_url = "https://api.mosi.cn/v1/audio/speech";
  std::string http_api_key;
  std::string http_model = "moss-tts-2.0-flash-preview";
  int http_sample_rate = 24000;
};

struct TalkerAudioChunk {
  int reply_id = 0;
  std::vector<uint8_t> pcm16_bytes;
  bool is_final = false;
  double ttfa_ms = -1.0;
};

// Shared model holder (thread-safe across sessions; holds loaded Qwen3-TTS
// weights once if backend == "qwen3_tts").
class TalkerEngine {
public:
  explicit TalkerEngine(const TalkerConfig &config);

  const TalkerConfig &config() const { return config_; }
  int output_sample_rate() const { return config_.output_sample_rate; }
  const qwen3_tts::Qwen3TtsModel *qwen3_tts() const {
    return qwen3_tts_model_.get();
  }
  const qwen3_tts::Qwen3TtsModel::StreamingPrefix *
  streaming_prefix(const std::string &language = "") const;
  // Maps short session language codes ("en", "zh") to Qwen3-TTS language names.
  static std::string ResolveTtsLanguage(const std::string &session_lang,
                                        const std::string &fallback_lang);
  // Pre-compile Qwen3-TTS Metal shaders (talker + code predictor + vocoder)
  // before serving so live replies hit ~20-80ms TTFA without stalling Thinker.
  void Warmup() const;

private:
  TalkerConfig config_;
  std::unique_ptr<qwen3_tts::Qwen3TtsModel> qwen3_tts_model_;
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
               std::string session_language = "");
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

  struct ClauseJob {
    int reply_id = 0;
    std::string text;
    bool is_last_clause = false;
    std::shared_ptr<ReplyTokenQueue> token_stream;
  };

  void WorkerLoop();
  void FlushBufferLocked(bool force_final);
  void SynthesizeQwen3Tts(const ClauseJob &job,
                          const std::atomic<bool> &cancel);
  void SynthesizeHttp(const ClauseJob &job, const std::atomic<bool> &cancel);
  void EmitPcmFloat(int reply_id, const std::vector<float> &samples,
                    int src_rate, bool is_final);

  const TalkerEngine &engine_;
  AudioCallback on_audio_;
  SpeakingCallback on_speaking_;
  GpuTurnGate *gpu_gate_ = nullptr;
  std::string tts_language_;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable idle_cv_;
  bool stop_ = false;
  bool busy_ = false;
  int active_reply_id_ = -1;
  std::string text_buffer_;
  std::shared_ptr<ReplyTokenQueue> active_stream_;
  std::deque<ClauseJob> queue_;
  std::shared_ptr<std::atomic<bool>> current_cancel_;
  std::thread worker_;
};

} // namespace amphionlive
