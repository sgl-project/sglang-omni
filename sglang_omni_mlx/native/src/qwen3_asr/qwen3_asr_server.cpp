// SPDX-License-Identifier: Apache-2.0
// Native MLX server for Voxt, one model per process on asr_service:
// qwen3_asr (OpenAI-style transcriptions, with the realtime API on
// /v1/realtime), silero_vad (vad_service.h's API, no transcriptions) or
// sortformer (sortformer_service.h's API, no transcriptions).
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "common/asr_service.h"
#include "mlx/config.h"
#include "qwen3_asr/realtime.h"
#include "silero_vad/vad_service.h"
#include "sortformer/sortformer_service.h"

namespace {

using qwen3_asr::AudioLayout;
using qwen3_asr::TranscriptionOptions;

class Qwen3ASRModel : public asr_service::ServedModel {
public:
  Qwen3ASRModel(const std::filesystem::path &model_directory,
                qwen3_asr::RealtimeSettings realtime,
                const omni_common::DraftOptions &draft)
      : transcriber_(model_directory, draft), realtime_(realtime) {
    mlx::core::set_cache_limit(asr_service::kDecodeBufferCacheLimitBytes);
#if !defined(__APPLE__)
    // Note (Jiaxin Deng): MLX's CUDA backend compiles kernels on first use;
    // done at load, a first dictation does not wait about a minute for them.
    transcriber_.WarmKernels();
#endif
  }
  // Its transcriber warmed its own tiles and draft above.
  void WarmKernels() override {}

  asr_service::Transcription
  Prepare(std::vector<float> samples,
          const asr_service::FormFields &form) const override {
    // note (XXXXRT666): a request does not wait behind a session's shadow
    // Final, which is only background work.
    qwen3_asr::NoteForegroundRequest();
    CancelShadowFinals();
    TranscriptionOptions options;
    const auto language = asr_service::TextField(form, "language");
    options.language = language.has_value()
                           ? qwen3_asr::NormalizeLanguage(*language)
                           : std::nullopt;
    options.context = asr_service::TextField(form, "prompt");
    options.max_new_tokens = asr_service::IntegerField(form, "max_new_tokens");
    options.repetition_penalty =
        asr_service::NumberField(form, "repetition_penalty")
            .value_or(options.repetition_penalty);
    if (options.max_new_tokens.value_or(0) < 0) {
      throw std::invalid_argument("max_new_tokens must not be negative");
    } else if (options.repetition_penalty <= 0) {
      throw std::invalid_argument("repetition_penalty must be positive");
    } else {
    }
    const auto guessed_text = asr_service::TextField(form, "guessed_text");
    if (guessed_text.has_value()) {
      // note (XXXXRT666): a live preview already has most of the text; only
      // the part greedy decoding also writes is kept.
      options.guessed_token_ids =
          transcriber_.RetainedPrefix(*guessed_text, 0).prefix_ids;
    } else {
    }
    options.stop_at_end_of_text = omni_common::FormFlag(
        asr_service::TextField(form, "stop_at_end_of_text"));
    const auto stop_on_token_loop =
        asr_service::TextField(form, "stop_on_token_loop");
    // Note (Minyi Tang): greedy decoding loops on audio with little speech, so
    // the guard is on unless a request turns it off.
    if (stop_on_token_loop.has_value()) {
      options.stop_on_token_loop = omni_common::FormFlag(stop_on_token_loop);
    } else {
      options.stop_on_token_loop = true;
    }
    const std::string layout =
        asr_service::TextField(form, "audio_layout").value_or("");
    if (layout.empty() || layout == "reference") {
      options.layout = AudioLayout::kReference;
    } else if (layout == "voxt_swift") {
      options.layout = AudioLayout::kVoxtSwift;
    } else {
      throw std::invalid_argument(
          "audio_layout must be reference or voxt_swift");
    }
    // note (chenye): the caller opts in when the request covers the whole
    // recording. Other requests retain their existing behavior, including
    // explicit guessed_text.
    const bool guess_auto_language =
        omni_common::FormFlag(
            asr_service::TextField(form, "guess_auto_language")) &&
        !options.language.has_value() && !guessed_text.has_value() &&
        options.repetition_penalty == 1.0f &&
        !omni_common::FormFlag(asr_service::TextField(form, "preview"));
    // note (XXXXRT666): a session holds one prompt's windows, and longer audio
    // is decoded in chunks.
    // A piece of a live session's recording, from the Final's start to this
    // sample: the session's Final then starts there.
    const std::optional<int> piece_end_sample =
        asr_service::IntegerField(form, "realtime_piece_end");
    const qwen3_asr::FinalReuse final_reuse =
        samples.size() <= qwen3_asr::kMaxChunkSamples
            ? TakeFinalReuse(
                  asr_service::TextField(form, "realtime_session").value_or(""),
                  options.context, guess_auto_language,
                  piece_end_sample.has_value()
                      ? std::optional<long>(*piece_end_sample)
                      : std::nullopt)
            : qwen3_asr::FinalReuse();
    if (final_reuse.reuse != nullptr || final_reuse.piece.has_value()) {
      // note (chenye): auto-language decoding generates a language header
      // before the transcript. Propose both from the session's preview and
      // verify them through the existing guessed-token path. Leave
      // options.language unset so the decoder still detects the language.
      if (guess_auto_language && final_reuse.auto_language_guess.has_value()) {
        const auto &guess = *final_reuse.auto_language_guess;
        options.guessed_token_ids =
            transcriber_.AutoLanguageGuesses(guess.language, guess.text);
      }
      // note (XXXXRT666): the session's shadow Final decided the early text on
      // more audio than the preview did.
      if (final_reuse.shadow_guess.has_value() &&
          options.repetition_penalty == 1.0f) {
        const auto guesses = [&](const qwen3_asr::FinalPreviewGuess &guess) {
          return options.language.has_value()
                     ? transcriber_.RetainedPrefix(guess.text, 0).prefix_ids
                     : transcriber_.AutoLanguageGuesses(guess.language,
                                                        guess.text);
        };
        const bool preview_starts_before =
            final_reuse.recording_preview.has_value();
        options.guessed_token_ids = qwen3_asr::MergedGuesses(
            guesses(*final_reuse.shadow_guess),
            preview_starts_before ? guesses(*final_reuse.recording_preview)
                                  : options.guessed_token_ids,
            preview_starts_before);
      } else {
      }
      return [this, final_reuse, samples = std::move(samples),
              options = std::move(options)](const std::atomic<bool> &cancel) {
        // note (XXXXRT666): a copy the refreshes keep using shares the
        // buffers, so the decode copies them; one taken for the Final does
        // not.
        qwen3_asr::RefreshReuse reuse;
        if (!final_reuse.piece.has_value()) {
          reuse = final_reuse.is_taken ? std::move(*final_reuse.reuse)
                                       : *final_reuse.reuse;
        } else if (const auto session = final_reuse.piece->session.lock()) {
          reuse = session->TakePieceReuse(final_reuse.piece->context,
                                          final_reuse.piece->end_sample);
        } else {
        }
        return transcriber_.Transcribe(samples, options, cancel, &reuse);
      };
    } else if (transcriber_.CanBatch(samples.size(), options)) {
      return qwen3_asr::BatchableTranscription{
          &transcriber_, std::move(samples), std::move(options)};
    } else {
      return [this, samples = std::move(samples),
              options = std::move(options)](const std::atomic<bool> &cancel) {
        return transcriber_.Transcribe(samples, options, cancel);
      };
    }
  }

  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &worker) override {
    realtime_sessions_ = [this,
                          &worker](qwen3_asr::RealtimeSession::Sender sender) {
      const auto session = std::make_shared<qwen3_asr::RealtimeSession>(
          worker, transcriber_, realtime_, std::move(sender));
      std::lock_guard<std::mutex> lock(live_sessions_mutex_);
      std::erase_if(live_sessions_,
                    [](const auto &entry) { return entry.second.expired(); });
      live_sessions_[session->session_id()] = session;
      return session;
    };
    asr_service::AddRealtimeHandler(context, realtime_sessions_);
  }

private:
  void CancelShadowFinals() const {
    std::lock_guard<std::mutex> lock(live_sessions_mutex_);
    for (const auto &[session_id, session] : live_sessions_) {
      if (const auto live = session.lock()) {
        live->CancelShadowFinal();
      } else {
      }
    }
  }

  // What the live session of this id holds for a Final with this prompt, null
  // when it is not open.
  qwen3_asr::FinalReuse TakeFinalReuse(
      const std::string &session_id, const std::optional<std::string> &context,
      bool guess_auto_language, std::optional<long> piece_end_sample) const {
    std::lock_guard<std::mutex> lock(live_sessions_mutex_);
    const auto entry = live_sessions_.find(session_id);
    const std::shared_ptr<qwen3_asr::RealtimeSession> session =
        entry != live_sessions_.end() ? entry->second.lock() : nullptr;
    return session != nullptr
               ? session->TakeFinalReuse(context, guess_auto_language,
                                         piece_end_sample)
               : qwen3_asr::FinalReuse();
  }

  qwen3_asr::Qwen3ASRTranscriber transcriber_;
  const qwen3_asr::RealtimeSettings realtime_;
  asr_service::RealtimeFactory realtime_sessions_;
  mutable std::mutex live_sessions_mutex_;
  std::map<std::string, std::weak_ptr<qwen3_asr::RealtimeSession>>
      live_sessions_;
};

class SileroVADModel : public asr_service::ServedModel {
public:
  explicit SileroVADModel(const std::filesystem::path &model_directory)
      : service_(model_directory) {
    // Note (Jiaxin Deng): freed MLX buffers go back to the system, so an idle
    // server holds only the model.
    mlx::core::set_cache_limit(0);
#if !defined(__APPLE__)
    // Note (Jiaxin Deng): as Qwen3-ASR's WarmKernels; a cold first VAD call
    // otherwise takes 16 s of NVRTC.
    const std::vector<float> second(omni_common::kSampleRate);
    service_.SpeechTimestamps(second, service_.defaults());
    silero_vad::StreamState state;
    service_.FeedSamples(second, state);
#endif
  }

  asr_service::Transcription
  Prepare(std::vector<float>, const asr_service::FormFields &) const override {
    throw std::logic_error("silero_vad serves no transcriptions");
  }
  bool Transcribes() const override { return false; }
  std::map<std::string, int>
  RequestStates(const omni_server::TranscriptionWorker &) const override {
    return service_.RequestStates();
  }
  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &) override {
    service_.Register(context);
  }

private:
  silero_vad::VADService service_;
};

class SortformerModel : public asr_service::ServedModel {
public:
  explicit SortformerModel(const std::filesystem::path &model_directory)
      : service_(model_directory) {
    mlx::core::set_cache_limit(0);
  }

  asr_service::Transcription
  Prepare(std::vector<float>, const asr_service::FormFields &) const override {
    throw std::logic_error("sortformer serves no transcriptions");
  }
  bool Transcribes() const override { return false; }
  std::map<std::string, int>
  RequestStates(const omni_server::TranscriptionWorker &) const override {
    return service_.RequestStates();
  }
  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &) override {
    service_.Register(context);
  }

private:
  sortformer::SortformerService service_;
};

} // namespace

int main(int argc, char **argv) {
  int decode_interval_ms = 1000;
  int first_decode_ms = 100;
  double max_segment_seconds = 30.0;
  long long cache_limit_mb = -1;
  int max_batch = 1;
  std::string keep_weights_resident = "off";
  omni_common::DraftOptions draft;
  draft.policy = omni_common::DraftPolicy::kAdaptive;
  asr_service::ServedKind qwen3_asr;
  qwen3_asr.model_kind = "qwen3_asr";
  qwen3_asr.flags = draft.Flags();
  qwen3_asr.flags.insert({
      {"--decode-interval-ms",
       [&](const std::string &value) {
         decode_interval_ms = std::stoi(value);
       }},
      {"--first-decode-ms",
       [&](const std::string &value) { first_decode_ms = std::stoi(value); }},
      {"--max-segment-seconds",
       [&](const std::string &value) {
         max_segment_seconds = std::stod(value);
       }},
      {"--cache-limit-mb",
       [&](const std::string &value) { cache_limit_mb = std::stoll(value); }},
      {"--max-batch",
       [&](const std::string &value) { max_batch = std::stoi(value); }},
      {"--keep-weights-resident",
       [&](const std::string &value) { keep_weights_resident = value; }},
  });
  qwen3_asr.check_flags = [&]() {
    const double max_segment_samples =
        max_segment_seconds * omni_common::kSampleRate;
    if (decode_interval_ms <= 0) {
      throw std::invalid_argument("--decode-interval-ms must be positive");
    } else if (first_decode_ms < 0) {
      throw std::invalid_argument("--first-decode-ms must not be negative");
    } else if (!(max_segment_samples >= 1 &&
                 max_segment_samples <= std::numeric_limits<int>::max())) {
      throw std::invalid_argument(
          "--max-segment-seconds must span one sample to 134217 s");
    } else if (cache_limit_mb < -1 || cache_limit_mb > (1LL << 30)) {
      throw std::invalid_argument(
          "--cache-limit-mb must be 0 to 1073741824, or -1 for MLX's limit");
    } else if (max_batch < 1) {
      throw std::invalid_argument("--max-batch must be at least 1");
    } else if (keep_weights_resident != "on" &&
               keep_weights_resident != "off") {
      throw std::invalid_argument("--keep-weights-resident must be on or off");
    } else {
    }
    draft.Check();
  };
  qwen3_asr.max_batch = [&]() { return max_batch; };
  qwen3_asr.batch_runner = qwen3_asr::BatchableTranscriptionRunner();
  qwen3_asr.load = [&](const std::filesystem::path &model_directory) {
#if defined(__APPLE__)
    // note (Jiaxuan Huang): macOS lets wired weights go once the GPU is idle
    // unless they are asked for again; MLX reads this when it opens the GPU.
    if (keep_weights_resident == "on") {
      mlx::core::config::update("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", 500);
    } else {
    }
#endif
    auto model = std::make_unique<Qwen3ASRModel>(
        model_directory,
        qwen3_asr::MakeRealtimeSettings(decode_interval_ms, first_decode_ms,
                                        max_segment_seconds),
        draft);
    // Note (hehehai): within one long Final MLX keeps every freed buffer
    // for reuse (the growing KV cache, the encoder's activations), several
    // GB beside the weights; a client can bound it. Decoding reuses buffers
    // of a few sizes, so a few hundred MB keep its speed.
    // Note (cosekii): set after construction so the flag overrides the
    // model's default cap.
    if (cache_limit_mb >= 0) {
      mlx::core::set_cache_limit(static_cast<size_t>(cache_limit_mb) << 20);
    } else {
    }
#if defined(__APPLE__)
    // note (Jiaxuan Huang): on a Mac short of memory macOS swaps the weights
    // out within seconds of a request, and the next one waits for them. They
    // stay in memory until the process ends, which Voxt does when it is idle.
    // The buffers loading left in the cache go first, or they would take up
    // part of a limit that has room for the weights only.
    if (keep_weights_resident == "on") {
      mlx::core::synchronize();
      mlx::core::clear_cache();
      mlx::core::set_wired_limit(mlx::core::get_active_memory());
    } else {
    }
#endif
    return model;
  };
  // Note (khazic): Voxt passes the realtime flags to every kind.
  asr_service::ServedKind silero_vad = qwen3_asr;
  silero_vad.model_kind = "silero_vad";
  silero_vad.load = [](const std::filesystem::path &model_directory) {
    return std::make_unique<SileroVADModel>(model_directory);
  };
  asr_service::ServedKind sortformer = qwen3_asr;
  sortformer.model_kind = "sortformer";
  sortformer.load = [](const std::filesystem::path &model_directory) {
    return std::make_unique<SortformerModel>(model_directory);
  };
  return asr_service::Serve(argc, argv, {qwen3_asr, silero_vad, sortformer});
}
