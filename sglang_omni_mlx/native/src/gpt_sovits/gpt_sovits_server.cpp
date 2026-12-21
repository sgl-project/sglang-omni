// SPDX-License-Identifier: Apache-2.0
// Native GPT-SoVITS server (v2Pro, v2ProPlus, v5dev and v5turbo): POST
// /v1/audio/speech with the CUDA server's request fields, answering a WAV or
// PCM file, or 16-bit PCM streamed sentence by sentence, and Voxt's supervisor
// protocol.
//
//   gpt_sovits_server --model-path DIR [--model-name NAME] [--host H]
//       [--port P] [--max-queued-requests N] [--request-timeout-s S]
//       [--allowed-local-media-path DIR] [--text-data DIR]
//       [--max-semantic-batch N] [--max-decode-batch N]
//       [--semantic-bits 6|16] [--full-precision]
//   gpt_sovits_server --supervised --model-kind gpt_sovits
//       --model-directory DIR [the flags above]
//
// Request fields: input (at most 10000 characters), model (the served name,
// when given), voice (or speaker; only "default"), language (Chinese, the
// default, or Auto, reading Latin letters as English, or English),
// response_format (wav or pcm), stream (pcm only, and its default), speed (0.25
// to 4), top_k, top_p, temperature, repetition_penalty, seed, max_new_tokens
// (semantic tokens, 25 a second, at most 90000) and stage_params:
// preprocessing.split_sentences, and vocoder.noise_scale for v2Pro and
// v2ProPlus or vocoder.sample_steps and vocoder.cfg_rate for V5. Every request
// clones the voice of ref_audio, whose transcript is ref_text, or of one
// references item (audio_path, ref_audio, audio or data, and text): 3 to 10 s
// of WAV as a data URL or base64, or a path or file URL inside
// --allowed-local-media-path.
//
// A long input's sentences are generated and decoded in batches of at most
// --max-semantic-batch and --max-decode-batch. --text-data is the directory of
// the Chinese dictionaries, gpt_sovits_text_data beside the server by default.
// --semantic-bits 16 keeps the text-to-semantic layers in float16, rather than
// in 6 bits, and --full-precision computes everything in float32. One request
// runs at a time and N more (2 by default) may wait; the rest get 503. A
// request not done S seconds (600 by default) after it arrives is cancelled,
// with 504 or an early end to its stream, and so is a request whose client
// disconnects. A request body over 32 MiB gets 413.
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/asr_service.h"
#include "common/generation.h"
#include "common/layers.h"
#include "common/reference_audio.h"
#include "common/speech_service.h"
#include "gpt_sovits/gpt_sovits_model.h"
#include "gpt_sovits/gpt_sovits_request.h"
#include "mlx/mlx.h"

namespace {

using speech_service::Json;

class GptSovitsService : public speech_service::SpeechServedModel {
public:
  GptSovitsService(const std::filesystem::path &model_directory,
                   const gpt_sovits::ModelOptions &options,
                   int max_queued_requests, double request_timeout_seconds,
                   std::optional<std::filesystem::path> allowed_directory)
      : SpeechServedModel(gpt_sovits::kMaxRequestBodyBytes, max_queued_requests,
                          request_timeout_seconds),
        model_(model_directory, options),
        allowed_directory_(std::move(allowed_directory)) {}

private:
  int SampleRate() const override { return model_.sample_rate(); }

  speech_service::SpeechJob ParseSpeech(const Json &body) override {
    const auto request = std::make_shared<gpt_sovits::ParsedSpeechRequest>(
        gpt_sovits::ParseSpeechRequest(body, model_.version(),
                                       model_.default_decode_options()));
    speech_service::SpeechJob job = request->job;
    job.prepare = [this, request]() {
      request->synthesis.reference_wav = omni_common::ReferenceFileBytes(
          *request->reference.text, request->reference.is_base64,
          allowed_directory_);
    };
    job.synthesize = [this,
                      request](const speech_service::SpeechContext &context) {
      const gpt_sovits::SynthesisResult result =
          model_.Synthesize(request->synthesis, context.send, [&context]() {
            if (context.cancel.load()) {
              throw omni_common::GenerationCancelled();
            } else {
              context.check_deadline();
            }
          });
      return speech_service::SpeechResult{result.finish_reason,
                                          result.prompt_token_count,
                                          result.completion_token_count};
    };
    return job;
  }

  const gpt_sovits::GptSovitsModel model_;
  const std::optional<std::filesystem::path> allowed_directory_;
};

int BatchSize(const std::string &flag, const std::string &value) {
  const int size = std::stoi(value);
  if (size < 1) {
    throw std::invalid_argument(flag + " must be at least 1");
  } else {
    return size;
  }
}

} // namespace

int main(int argc, char **argv) {
  gpt_sovits::ModelOptions options;
  std::optional<std::filesystem::path> allowed_directory;
  asr_service::ServedKind kind;
  kind.model_kind = "gpt_sovits";
  speech_service::AddSpeechFlags(
      kind, [&options, &allowed_directory](
                const std::filesystem::path &model_directory,
                int max_queued_requests, double request_timeout_seconds) {
        // Note (XXXXRT666): --full-precision is read once every flag is.
        options.use_half_precision = omni_common::LoadTimeQuantization();
        mlx::core::set_cache_limit(gpt_sovits::kCacheLimitBytes);
        return std::make_unique<GptSovitsService>(
            model_directory, options, max_queued_requests,
            request_timeout_seconds, allowed_directory);
      });
  speech_service::AddLocalMediaFlag(kind, allowed_directory);
  kind.flags["--text-data"] = [&options](const std::string &value) {
    options.text_data_directory = value;
  };
  kind.flags["--max-semantic-batch"] = [&options](const std::string &value) {
    options.max_semantic_batch = BatchSize("--max-semantic-batch", value);
  };
  kind.flags["--max-decode-batch"] = [&options](const std::string &value) {
    options.max_decode_batch = BatchSize("--max-decode-batch", value);
  };
  kind.flags["--semantic-bits"] = [&options](const std::string &value) {
    options.semantic_bits = gpt_sovits::ParseSemanticBits(value);
  };
  return asr_service::Serve(argc, argv, kind);
}
