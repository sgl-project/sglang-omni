// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_talker.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <typeinfo>

#include "common/audio.h"
#include "common/generation.h"
#include "qwen3_tts/qwen3_tts_codec.h"

namespace amphionlive {

namespace {

bool IsWordBoundaryStart(const std::string &s) {
  if (s.empty()) {
    return false;
  }
  const unsigned char c = static_cast<unsigned char>(s[0]);
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c >= 0x80;
}

bool EndsWithFlushBoundary(const std::string &s) {
  if (s.empty()) {
    return false;
  }
  const unsigned char last = static_cast<unsigned char>(s.back());
  if (last == '.' || last == '!' || last == '?' || last == ',' || last == ';' ||
      last == ':' || last == '\n' || last == ' ' || last >= 0x80) {
    return true;
  }
  return false;
}

std::vector<float> Upsample2xLinear(const std::vector<float> &in) {
  if (in.empty()) {
    return {};
  }
  std::vector<float> out(in.size() * 2);
  for (size_t i = 0; i < in.size(); ++i) {
    const float a = in[i];
    const float b = (i + 1 < in.size()) ? in[i + 1] : a;
    out[2 * i] = a;
    out[2 * i + 1] = 0.5f * (a + b);
  }
  return out;
}

std::vector<uint8_t> FloatToPcm16Bytes(const std::vector<float> &samples) {
  const std::string bytes = omni_common::Pcm16Bytes(samples);
  return std::vector<uint8_t>(bytes.begin(), bytes.end());
}

} // namespace

void GpuTurnGate::BeginThinker() {
  std::unique_lock<std::mutex> lk(mu_);
  thinker_waiting_ = true;
  cv_.wait(lk, [&] { return !gpu_busy_; });
  gpu_busy_ = true;
  thinker_waiting_ = false;
}

void GpuTurnGate::EndThinker(
    std::chrono::steady_clock::time_point next_release) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    gpu_busy_ = false;
    if (next_release != std::chrono::steady_clock::time_point::min()) {
      has_deadline_ = true;
      next_release_ = next_release;
    } else {
      has_deadline_ = false;
    }
  }
  cv_.notify_all();
}

void GpuTurnGate::ClearDeadline() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    has_deadline_ = false;
  }
  cv_.notify_all();
}

void GpuTurnGate::NotifyCancel() { cv_.notify_all(); }

bool GpuTurnGate::RunTalkerSlice(double est_ms, const std::atomic<bool> &cancel,
                                 const std::function<void()> &fn) {
  {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      if (cancel.load()) {
        return false;
      }
      if (!gpu_busy_ && !thinker_waiting_) {
        if (!has_deadline_) {
          gpu_busy_ = true;
          break;
        }
        const auto now = std::chrono::steady_clock::now();
        const double remain_ms =
            std::chrono::duration<double, std::milli>(next_release_ - now)
                .count();
        // Admit if slice fits before Thinker's next 80 ms release OR if
        // deadline passed >15 ms ago (Thinker paused/done).
        if (remain_ms >= (est_ms + guard_ms_) || remain_ms < -15.0) {
          gpu_busy_ = true;
          break;
        }
        // Sleep until just past next_release_ (or until Thinker wakes us).
        const auto wake_at = next_release_ + std::chrono::milliseconds(16);
        cv_.wait_until(lk, wake_at);
        continue;
      }
      cv_.wait(lk);
    }
  }
  try {
    fn();
  } catch (...) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      gpu_busy_ = false;
    }
    cv_.notify_all();
    throw;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    gpu_busy_ = false;
  }
  cv_.notify_all();
  return true;
}

std::string TalkerEngine::ResolveTtsLanguage(const std::string &session_lang,
                                             const std::string &fallback_lang) {
  if (session_lang == "en" || session_lang == "english") {
    return "english";
  }
  if (session_lang == "zh" || session_lang == "chinese") {
    return "chinese";
  }
  return fallback_lang.empty() ? "auto" : fallback_lang;
}

const qwen3_tts::Qwen3TtsModel::StreamingPrefix *
TalkerEngine::streaming_prefix(const std::string &language) const {
  const std::string key = language.empty() ? config_.language : language;
  const auto it = streaming_prefixes_.find(key);
  if (it != streaming_prefixes_.end()) {
    return &it->second;
  }
  const auto def_it = streaming_prefixes_.find(config_.language);
  return def_it != streaming_prefixes_.end() ? &def_it->second : nullptr;
}

TalkerEngine::TalkerEngine(const TalkerConfig &config) : config_(config) {
  if (config_.backend == "qwen3_tts") {
    if (config_.qwen3_tts_dir.empty() ||
        !std::filesystem::is_directory(config_.qwen3_tts_dir)) {
      throw std::runtime_error(
          "Talker backend 'qwen3_tts' requires --talker-model-path");
    }
    qwen3_tts_model_ =
        std::make_unique<qwen3_tts::Qwen3TtsModel>(config_.qwen3_tts_dir);
    voices_ = qwen3_tts_model_->speaker_names();
    for (const std::string &lang :
         {config_.language, std::string("english"), std::string("chinese")}) {
      if (streaming_prefixes_.contains(lang)) {
        continue;
      }
      if (lang != "auto" && !qwen3_tts_model_->language_ids().contains(lang)) {
        continue;
      }
      const qwen3_tts::SpeechPrompt prefix_prompt =
          qwen3_tts_model_->BuildStreamingPrompt(config_.speaker, lang, "");
      streaming_prefixes_.emplace(
          lang, qwen3_tts_model_->PrepareStreamingPrefix(prefix_prompt));
    }
  } else if (config_.backend != "none") {
    throw std::invalid_argument("Unsupported talker backend: " +
                                config_.backend);
  }
}

void TalkerEngine::Warmup() const {
  if (!qwen3_tts_model_) {
    return;
  }
  std::atomic<bool> cancel{false};
  const qwen3_tts::SpeechPrompt prompt = qwen3_tts_model_->BuildStreamingPrompt(
      config_.speaker, config_.language, "");
  const std::vector<int> hi_ids = qwen3_tts_model_->EncodeTextDelta("Hi.");
  size_t pos = 0;
  qwen3_tts::SamplingConfig sampling;
  sampling.talker = {0.7f, 50, 1.0f};
  sampling.code_predictor = {0.7f, 50, 1.0f};
  sampling.repetition_penalty = 1.05f;
  auto dec_state = qwen3_tts_model_->speech_decoder().NewStreamState();
  qwen3_tts_model_->GenerateStreaming(
      prompt, sampling, /*max_frames=*/3, cancel,
      [&]() -> qwen3_tts::StreamingTextToken {
        if (pos < hi_ids.size()) {
          return {qwen3_tts::StreamingTextToken::Kind::kToken, hi_ids[pos++]};
        }
        return {qwen3_tts::StreamingTextToken::Kind::kEndOfText, 0};
      },
      [&](const mlx::core::array &codes) {
        (void)qwen3_tts_model_->speech_decoder().DecodeStep(
            mlx::core::reshape(codes, {1, -1}), dec_state);
      },
      nullptr, streaming_prefix());
  mlx::core::clear_cache();
}

TalkerStream::TalkerStream(const TalkerEngine &engine, AudioCallback on_audio,
                           SpeakingCallback on_speaking, GpuTurnGate *gpu_gate,
                           std::string session_language,
                           std::string speaker_override)
    : engine_(engine), on_audio_(std::move(on_audio)),
      on_speaking_(std::move(on_speaking)), gpu_gate_(gpu_gate),
      tts_language_(TalkerEngine::ResolveTtsLanguage(session_language,
                                                     engine.config().language)),
      speaker_(speaker_override.empty() ? engine.config().speaker
                                        : std::move(speaker_override)) {
  if (engine_.config().backend != "none") {
    worker_ = std::thread(&TalkerStream::WorkerLoop, this);
  }
}

TalkerStream::~TalkerStream() {
  {
    std::lock_guard<std::mutex> lk(mutex_);
    stop_ = true;
    if (current_cancel_) {
      current_cancel_->store(true);
    }
    pending_text_.clear();
    if (active_stream_) {
      std::lock_guard<std::mutex> qlk(active_stream_->mu);
      active_stream_->cancelled = true;
      active_stream_->cv.notify_all();
      active_stream_.reset();
    }
    for (auto &job : queue_) {
      if (job.token_stream) {
        std::lock_guard<std::mutex> qlk(job.token_stream->mu);
        job.token_stream->cancelled = true;
        job.token_stream->cv.notify_all();
      }
    }
    queue_.clear();
  }
  if (gpu_gate_) {
    gpu_gate_->NotifyCancel();
  }
  cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

void TalkerStream::FlushPendingTextToStreamLocked(
    const qwen3_tts::Qwen3TtsModel *tts,
    const std::shared_ptr<ReplyTokenQueue> &stream) {
  if (!tts || !stream || pending_text_.empty()) {
    return;
  }
  const std::vector<int> ids = tts->EncodeTextDelta(pending_text_);
  pending_text_.clear();
  if (ids.empty()) {
    return;
  }
  {
    std::lock_guard<std::mutex> qlk(stream->mu);
    for (int id : ids) {
      stream->tokens.push_back(id);
    }
  }
  stream->cv.notify_one();
}

void TalkerStream::StartReply(int reply_id) {
  if (engine_.config().backend != "qwen3_tts") {
    return;
  }
  std::lock_guard<std::mutex> lk(mutex_);
  if (active_stream_) {
    FlushPendingTextToStreamLocked(engine_.qwen3_tts(), active_stream_);
    std::lock_guard<std::mutex> qlk(active_stream_->mu);
    active_stream_->finished = true;
    active_stream_->cv.notify_all();
    active_stream_.reset();
  }
  active_reply_id_ = reply_id;
  pending_text_.clear();
  active_stream_ = std::make_shared<ReplyTokenQueue>();
  queue_.push_back(ReplyJob{reply_id, active_stream_});
  cv_.notify_one();
}

void TalkerStream::PushTextDelta(int reply_id, const std::string &delta) {
  if (engine_.config().backend != "qwen3_tts" || delta.empty()) {
    return;
  }
  const auto *tts = engine_.qwen3_tts();
  if (!tts) {
    return;
  }
  std::lock_guard<std::mutex> lk(mutex_);
  if (active_reply_id_ != reply_id || !active_stream_) {
    if (active_stream_) {
      FlushPendingTextToStreamLocked(tts, active_stream_);
      std::lock_guard<std::mutex> qlk(active_stream_->mu);
      active_stream_->finished = true;
      active_stream_->cv.notify_all();
    }
    active_reply_id_ = reply_id;
    pending_text_.clear();
    active_stream_ = std::make_shared<ReplyTokenQueue>();
    queue_.push_back(ReplyJob{reply_id, active_stream_});
    cv_.notify_one();
  }
  // Buffer subword fragments across word boundaries so Qwen3-TTS's BPE
  // tokenizer sees intact words/contractions/numbers instead of split pieces.
  if (!pending_text_.empty() && IsWordBoundaryStart(delta)) {
    FlushPendingTextToStreamLocked(tts, active_stream_);
  }
  pending_text_ += delta;
  if (EndsWithFlushBoundary(pending_text_)) {
    FlushPendingTextToStreamLocked(tts, active_stream_);
  }
}

void TalkerStream::FinishReply(int reply_id) {
  if (engine_.config().backend != "qwen3_tts") {
    return;
  }
  std::lock_guard<std::mutex> lk(mutex_);
  if (active_reply_id_ != reply_id) {
    return;
  }
  if (active_stream_) {
    FlushPendingTextToStreamLocked(engine_.qwen3_tts(), active_stream_);
    {
      std::lock_guard<std::mutex> qlk(active_stream_->mu);
      active_stream_->finished = true;
    }
    active_stream_->cv.notify_all();
    active_stream_.reset();
  }
}

void TalkerStream::Interrupt(int reply_id) {
  if (engine_.config().backend == "none") {
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mutex_);
    if (reply_id < 0 || active_reply_id_ == reply_id) {
      pending_text_.clear();
      if (active_stream_) {
        std::lock_guard<std::mutex> qlk(active_stream_->mu);
        active_stream_->cancelled = true;
        active_stream_->cv.notify_all();
        active_stream_.reset();
      }
      for (auto &job : queue_) {
        if (job.token_stream) {
          std::lock_guard<std::mutex> qlk(job.token_stream->mu);
          job.token_stream->cancelled = true;
          job.token_stream->cv.notify_all();
        }
      }
      queue_.clear();
      if (current_cancel_) {
        current_cancel_->store(true);
      }
    }
  }
  if (gpu_gate_) {
    gpu_gate_->NotifyCancel();
  }
}

void TalkerStream::WaitIdle() {
  if (engine_.config().backend == "none") {
    return;
  }
  std::unique_lock<std::mutex> lk(mutex_);
  idle_cv_.wait(lk, [&] { return !busy_ && queue_.empty(); });
}

void TalkerStream::EmitPcmFloat(int reply_id, const std::vector<float> &samples,
                                int src_rate, bool is_final) {
  if (!on_audio_) {
    return;
  }
  TalkerAudioChunk chunk;
  chunk.reply_id = reply_id;
  chunk.is_final = is_final;
  if (!samples.empty()) {
    if (src_rate == 24000 && engine_.config().output_sample_rate == 48000) {
      chunk.pcm16_bytes = FloatToPcm16Bytes(Upsample2xLinear(samples));
    } else {
      chunk.pcm16_bytes = FloatToPcm16Bytes(samples);
    }
  }
  on_audio_(chunk);
}

void TalkerStream::SynthesizeQwen3Tts(const ReplyJob &job,
                                      const std::atomic<bool> &cancel) {
  const auto *tts = engine_.qwen3_tts();
  if (!tts || !job.token_stream) {
    return;
  }
  try {
    qwen3_tts::SamplingConfig sampling;
    sampling.talker = {0.7f, 50, 1.0f};
    sampling.code_predictor = {0.7f, 50, 1.0f};
    sampling.repetition_penalty = 1.05f;
    const int src_rate = tts->speech_decoder().sample_rate();
    const int first_chunk = std::max(1, engine_.config().first_chunk_frames);
    auto dec_state = tts->speech_decoder().NewStreamState();
    std::vector<mlx::core::array> pending_frames;
    bool emitted_first = false;

    auto decode_pending = [&]() {
      if (pending_frames.empty() || cancel.load()) {
        return;
      }
      const int n = static_cast<int>(pending_frames.size());
      // On the first 1-frame chunk of a reply, allow up to ~3 ms overlap into
      // the next open-slot Thinker frame (~40 ms out of 80 ms) so TTFA finishes
      // in the opening frame's slack instead of waiting for the next slot.
      const double est_ms = (!emitted_first && n == 1)
                                ? 2.0
                                : (5.0 + 1.0 * static_cast<double>(n));
      std::vector<float> pcm;
      auto run_dec = [&]() {
        const mlx::core::array stacked = mlx::core::stack(pending_frames, 0);
        const mlx::core::array audio =
            tts->speech_decoder().DecodeStep(stacked, dec_state);
        pcm.assign(audio.data<float>(), audio.data<float>() + audio.size());
      };
      if (gpu_gate_) {
        if (!gpu_gate_->RunTalkerSlice(est_ms, cancel, run_dec)) {
          throw omni_common::GenerationCancelled();
        }
      } else {
        run_dec();
      }
      pending_frames.clear();
      emitted_first = true;
      if (!pcm.empty()) {
        EmitPcmFloat(job.reply_id, pcm, src_rate, false);
      }
    };

    std::function<void(const std::function<void()> &)> step_wrapper = nullptr;
    if (gpu_gate_) {
      step_wrapper = [&](const std::function<void()> &gpu_fn) {
        if (!gpu_gate_->RunTalkerSlice(/*est_ms=*/13.0, cancel, gpu_fn)) {
          throw omni_common::GenerationCancelled();
        }
      };
    }

    auto on_frame = [&](const mlx::core::array &codes) {
      if (cancel.load()) {
        return;
      }
      pending_frames.push_back(codes);
      const int target = emitted_first ? 1 : first_chunk;
      if (static_cast<int>(pending_frames.size()) >= target) {
        decode_pending();
      }
    };

    const qwen3_tts::SpeechPrompt prefix_prompt =
        tts->BuildStreamingPrompt(speaker_, tts_language_, "");
    const qwen3_tts::Qwen3TtsModel::StreamingPrefix *cached_prefix =
        (speaker_ == engine_.config().speaker)
            ? engine_.streaming_prefix(tts_language_)
            : nullptr;
    auto next_token = [&]() -> qwen3_tts::StreamingTextToken {
      std::unique_lock<std::mutex> qlk(job.token_stream->mu);
      job.token_stream->cv.wait(qlk, [&] {
        return cancel.load() || job.token_stream->cancelled ||
               !job.token_stream->tokens.empty() || job.token_stream->finished;
      });
      if (cancel.load() || job.token_stream->cancelled) {
        return {qwen3_tts::StreamingTextToken::Kind::kCancelled, 0};
      }
      if (!job.token_stream->tokens.empty()) {
        const int id = job.token_stream->tokens.front();
        job.token_stream->tokens.pop_front();
        return {qwen3_tts::StreamingTextToken::Kind::kToken, id};
      }
      return {qwen3_tts::StreamingTextToken::Kind::kEndOfText, 0};
    };
    tts->GenerateStreaming(prefix_prompt, sampling, /*max_frames=*/600, cancel,
                           next_token, on_frame, step_wrapper, cached_prefix);
    decode_pending();
  } catch (const omni_common::GenerationCancelled &) {
    // Expected on barge-in interrupt
  } catch (const std::exception &e) {
    // Log exception type only, never generated text.
    std::cerr << "[amphionlive_talker] qwen3_tts failed: " << typeid(e).name()
              << "\n";
  }
}

void TalkerStream::WorkerLoop() {
  while (true) {
    ReplyJob job;
    std::shared_ptr<std::atomic<bool>> cancel;
    {
      std::unique_lock<std::mutex> lk(mutex_);
      cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
      if (stop_) {
        break;
      }
      job = std::move(queue_.front());
      queue_.pop_front();
      busy_ = true;
      cancel = std::make_shared<std::atomic<bool>>(false);
      current_cancel_ = cancel;
    }

    if (on_speaking_ && job.token_stream != nullptr) {
      on_speaking_(true, job.reply_id);
    }
    if (engine_.config().backend == "qwen3_tts") {
      SynthesizeQwen3Tts(job, *cancel);
    }
    if (!cancel->load()) {
      if (on_audio_) {
        TalkerAudioChunk done;
        done.reply_id = job.reply_id;
        done.is_final = true;
        on_audio_(done);
      }
      if (on_speaking_) {
        on_speaking_(false, job.reply_id);
      }
    }

    {
      std::lock_guard<std::mutex> lk(mutex_);
      busy_ = false;
      if (current_cancel_ == cancel) {
        current_cancel_.reset();
      }
      if (queue_.empty()) {
        idle_cv_.notify_all();
      }
    }
  }
}

} // namespace amphionlive
