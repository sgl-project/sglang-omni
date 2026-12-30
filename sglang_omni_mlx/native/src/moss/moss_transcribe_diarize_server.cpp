// SPDX-License-Identifier: Apache-2.0
// Native MOSS-Transcribe-Diarize server: asr_service's transcription API (JSON
// or SSE, with timestamped speaker segments) and supervisor protocol, plus
// the realtime API on /v1/realtime.
//
//   moss_transcribe_diarize_server --model-path DIR [--model-name NAME]
//     [--host H] [--port P] [--max-batch N]
//   moss_transcribe_diarize_server --supervised
//     --model-kind moss_transcribe_diarize --model-directory DIR
//
// Request fields beside the audio: prompt (the task instruction; blank is the
// model's diarization prompt), max_new_tokens, stop_at_end_of_text,
// stop_on_token_loop, independent_chunks (cut audio over 65 s into chunks that
// number their speakers separately, which is faster), guessed_text (text the
// audio likely holds, which only saves time), prefill_only (transcribe nothing;
// the 30 s window the audio begins with is kept for the next request that
// begins with it), preview (the request may be given up, and leaves that window
// for the next one too), prime_plain_text (prefills [S01] for short
// plain-text dictation with tag-aware speculation), stream and
// include_generation_metadata.
#include <memory>
#include <stdexcept>

#include "common/asr_service.h"
#include "moss/moss_realtime.h"
#include "moss/moss_transcriber.h"

namespace {

class MossModelService : public asr_service::ServedModel {
public:
  MossModelService(const std::filesystem::path &model_directory,
                   const omni_common::DraftOptions &draft)
      : transcriber_(model_directory, draft) {
    mlx::core::set_cache_limit(asr_service::kDecodeBufferCacheLimitBytes);
  }
  void WarmKernels() override {
    asr_service::ServedModel::WarmKernels();
#if !defined(__APPLE__)
    transcriber_.WarmKernels();
#endif
  }

  asr_service::Transcription
  Prepare(std::vector<float> samples,
          const asr_service::FormFields &form) const override {
    moss::MossOptions options;
    options.prompt = asr_service::TextField(form, "prompt");
    moss::ValidatePrompt(options.prompt);
    if (omni_common::FormFlag(asr_service::TextField(form, "prefill_only"))) {
      return [this, samples = std::move(samples),
              prompt = options.prompt](const std::atomic<bool> &cancel) {
        transcriber_.PrefillWindow(samples, prompt, cancel);
        omni_common::TranscriptionResult nothing;
        nothing.finish_reason = omni_common::FinishReason::kStop;
        return nothing;
      };
    } else {
    }
    options.max_new_tokens = asr_service::IntegerField(form, "max_new_tokens");
    if (options.max_new_tokens.value_or(0) < 0) {
      throw std::invalid_argument("max_new_tokens must not be negative");
    } else {
    }
    options.stop_at_end_of_text = omni_common::FormFlag(
        asr_service::TextField(form, "stop_at_end_of_text"));
    options.stop_on_token_loop = omni_common::FormFlag(
        asr_service::TextField(form, "stop_on_token_loop"));
    options.independent_chunks = omni_common::FormFlag(
        asr_service::TextField(form, "independent_chunks"));
    options.guessed_text =
        asr_service::TextField(form, "guessed_text").value_or("");
    options.keeps_prefilled_window =
        omni_common::FormFlag(asr_service::TextField(form, "preview"));
    options.prime_plain_text =
        omni_common::FormFlag(asr_service::TextField(form, "prime_plain_text"));
    if (transcriber_.CanBatch(samples, options)) {
      return moss::BatchableTranscription{&transcriber_, std::move(samples),
                                          std::move(options)};
    } else {
    }
    return [this, samples = std::move(samples),
            options = std::move(options)](const std::atomic<bool> &cancel) {
      return transcriber_.Transcribe(samples, options, cancel);
    };
  }

  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &worker) override {
    realtime_sessions_ = [this,
                          &worker](moss::MossRealtimeSession::Sender sender) {
      return std::make_shared<moss::MossRealtimeSession>(
          worker,
          [&transcriber = transcriber_](const std::vector<float> &samples,
                                        const moss::MossOptions &options,
                                        const std::atomic<bool> &cancel) {
            return transcriber.Transcribe(samples, options, cancel);
          },
          std::move(sender));
    };
    asr_service::AddRealtimeHandler(context, realtime_sessions_);
  }

private:
  moss::MossTranscriber transcriber_;
  asr_service::RealtimeFactory realtime_sessions_;
};

} // namespace

int main(int argc, char **argv) {
  omni_common::DraftOptions draft;
  draft.policy = omni_common::DraftPolicy::kAdaptive;
  int max_batch = 1;
  asr_service::ServedKind kind;
  kind.model_kind = "moss_transcribe_diarize";
  kind.flags = draft.Flags();
  kind.flags.emplace("--max-batch", [&](const std::string &value) {
    max_batch = std::stoi(value);
  });
  kind.check_flags = [&]() {
    draft.Check();
    if (max_batch < 1) {
      throw std::invalid_argument("--max-batch must be at least 1");
    } else {
    }
  };
  kind.max_batch = [&]() { return max_batch; };
  kind.batch_runner = moss::BatchableTranscriptionRunner();
  kind.load = [&](const std::filesystem::path &model_directory) {
    return std::make_unique<MossModelService>(model_directory, draft);
  };
  return asr_service::Serve(argc, argv, kind);
}
