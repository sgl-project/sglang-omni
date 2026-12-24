// SPDX-License-Identifier: Apache-2.0
// Asynchronous incremental text-to-speech streamer built on Qwen3TtsModel.
// Reusable by any decoupled full-duplex or streaming-reply host (AmphionLive,
// Sophon-Realtime, etc.) sharing an Apple Silicon GPU via GpuTurnGate.
#pragma once

#include <atomic>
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

#include "common/gpu_turn_gate.h"
#include "qwen3_tts/qwen3_tts_model.h"

namespace qwen3_tts {

struct StreamingTtsConfig {
  // "none" or "qwen3_tts"
  std::string backend = "none";
  // Output PCM sample rate (24000 native or 48000 via 2x upsampling).
  int output_sample_rate = 24000;
  std::filesystem::path model_dir;
  std::string speaker = "serena";
  std::string language = "auto";
  // Codec frames batched in the first stateful DecodeStep chunk (1 = ~83 ms).
  int first_chunk_frames = 1;
};

struct StreamingAudioChunk {
  int reply_id = 0;
  std::vector<uint8_t> pcm16_bytes;
  bool is_final = false;
};

// Shared immutable Qwen3-TTS model + prefilled (speaker, language) KV cache.
class StreamingTtsEngine {
public:
  explicit StreamingTtsEngine(const StreamingTtsConfig &config);

  const StreamingTtsConfig &config() const { return config_; }
  int output_sample_rate() const { return config_.output_sample_rate; }
  bool enabled() const { return config_.backend == "qwen3_tts"; }
  const Qwen3TtsModel *model() const { return model_.get(); }
  const std::vector<std::string> &voices() const { return voices_; }
  const Qwen3TtsModel::StreamingPrefix *
  streaming_prefix(const std::string &language = "") const;

  static std::string ResolveLanguage(const std::string &session_language,
                                     const std::string &fallback_language);
  void Warmup() const;

private:
  StreamingTtsConfig config_;
  std::unique_ptr<Qwen3TtsModel> model_;
  std::vector<std::string> voices_;
  std::map<std::string, Qwen3TtsModel::StreamingPrefix> streaming_prefixes_;
};

// Per-session asynchronous streaming TTS worker. Callers push text deltas
// without blocking; PCM chunks arrive via callback; Interrupt() cancels the
// active reply immediately on barge-in.
class StreamingTtsSession {
public:
  using AudioCallback = std::function<void(const StreamingAudioChunk &)>;
  using SpeakingCallback = std::function<void(bool speaking, int reply_id)>;

  StreamingTtsSession(const StreamingTtsEngine &engine, AudioCallback on_audio,
                      SpeakingCallback on_speaking = nullptr,
                      omni_common::GpuTurnGate *gpu_gate = nullptr,
                      std::string session_language = "",
                      std::string speaker_override = "");
  ~StreamingTtsSession();

  StreamingTtsSession(const StreamingTtsSession &) = delete;
  StreamingTtsSession &operator=(const StreamingTtsSession &) = delete;

  void StartReply(int reply_id);
  void PushTextDelta(int reply_id, const std::string &delta);
  void FinishReply(int reply_id);
  void Interrupt(int reply_id);
  void WaitIdle();

private:
  struct ReplyTokenQueue {
    std::mutex mutex;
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
  void FlushPendingTextLocked(const Qwen3TtsModel *tts,
                              const std::shared_ptr<ReplyTokenQueue> &stream);
  void SynthesizeReply(const ReplyJob &job, const std::atomic<bool> &cancel);
  void EmitPcmFloat(int reply_id, const std::vector<float> &samples,
                    int source_rate, bool is_final);

  const StreamingTtsEngine &engine_;
  AudioCallback on_audio_;
  SpeakingCallback on_speaking_;
  omni_common::GpuTurnGate *gpu_gate_ = nullptr;
  std::string language_;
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

} // namespace qwen3_tts
