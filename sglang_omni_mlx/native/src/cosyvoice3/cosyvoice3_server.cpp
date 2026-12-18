// SPDX-License-Identifier: Apache-2.0
// Native Fun-CosyVoice3 server: POST /v1/audio/speech with the CUDA server's
// request fields, answering a WAV or PCM file, or 16-bit PCM as a stream, and
// Voxt's supervisor protocol.
//
//   cosyvoice3_server --model-path DIR [--model-name NAME] [--host H]
//       [--port P] [--max-queued-requests N] [--request-timeout-s S]
//       [--allowed-local-media-path DIR]
//       [--draft-model-path DIR [--draft-bits 4|6|8] [--draft-policy P]]
//   cosyvoice3_server --supervised --model-kind cosyvoice3
//       --model-directory DIR [--max-queued-requests N]
//       [--request-timeout-s S] [--allowed-local-media-path DIR]
//       [--draft-model-path DIR [--draft-bits 4|6|8] [--draft-policy P]]
//
// Request fields: input, model (the served name, when given), voice (or
// speaker; only "default"), instructions, language (accepted, unused, as on
// CUDA), response_format (wav or pcm), stream (pcm only), speed (1 only),
// temperature, top_p, top_k, repetition_penalty, seed and max_new_tokens
// (speech tokens, 25 a second). A voice is cloned from ref_audio with its
// transcript ref_text, or from one references item (audio_path, ref_audio,
// audio or data, and text): 0.5 to 30 s of WAV as a data URL or base64, or a
// path or file URL inside --allowed-local-media-path. Without a transcript
// the reference conditions only the flow, as on CUDA. A stream sends the whole
// utterance's PCM once it is vocoded, since the flow decodes it at once. One
// request runs at a time and N more (2 by default) may wait; the rest get
// 503. A request not done S seconds (600 by default) after it arrives is
// cancelled, with 504 or an early end to its stream, and so is a request whose
// client disconnects. A request body over 32 MiB gets 413.
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "common/asr_service.h"
#include "common/dflash_draft.h"
#include "common/generation.h"
#include "common/reference_audio.h"
#include "common/reference_cache.h"
#include "common/speech_service.h"
#include "common/text.h"
#include "cosyvoice3/cosyvoice3_model.h"

namespace {

using speech_service::FieldOr;
using speech_service::Json;
using speech_service::NumberField;
using speech_service::PresentFieldOr;
using speech_service::ReferenceSource;

constexpr size_t kMaxInputCharacters = 4096;
// Room for 30 s of base64 WAV at 48 kHz in stereo float32 (15 MiB) and
// kMaxInputCharacters characters of text in every text field.
constexpr size_t kMaxRequestBodyBytes = 32 * 1024 * 1024;
// The reference speech tokens a prompt can hold: 30 s at 25 a second.
constexpr size_t kMaxReferenceSpeechTokens = 750;
// Voices kept encoded; 30 s of reference audio takes 0.5 MB.
constexpr size_t kReferenceCacheSize = 16;
// The most a repetition penalty may be, as SGLang's sampler allows.
constexpr double kMaxRepetitionPenalty = 2.0;
// Note (Minyi Tang): fields this server does not serve, each counted as
// given by the CUDA request model's rule: text and flag fields when not null
// or "", and collections when not empty. CUDA's request model first rejects a
// collection of another type, even an empty one.
const speech_service::UnsupportedFields kUnsupportedFields = {
    {},
    {"duration_tokens", "initial_codec_chunk_frames", "stream_codec_output",
     "suppress_bootstrap_silence", "task_type", "token_count",
     "x_vector_only_mode"},
    {
        {"stage_params", Json::value_t::object, "an object"},
    },
};

struct SpeechRequest {
  cosyvoice3::SpeechText text;
  // The reference recording to clone, decoded and resampled.
  std::optional<cosyvoice3::ReferenceAudio> reference_audio;
  // The prompt's text ids and the target text's, from EncodeText.
  std::vector<int> prompt_ids;
  std::vector<int> target_ids;
  cosyvoice3::SamplingOptions sampling;
  std::optional<std::string> model;
  std::string response_format;
  bool stream = false;
};

// value as an integer when it is one, or a float with an integral value, as
// CUDA's request model takes 5.0 for an int field.
std::optional<int64_t> IntegralValue(const Json &value) {
  if (value.is_number_unsigned()) {
    return value.get<uint64_t>() >
                   static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
               ? std::nullopt
               : std::optional<int64_t>(value.get<int64_t>());
  } else if (value.is_number_integer()) {
    return value.get<int64_t>();
  } else if (value.is_number_float()) {
    const double number = value.get<double>();
    return std::isfinite(number) && std::trunc(number) == number &&
                   std::fabs(number) < 9.0e18
               ? std::optional<int64_t>(static_cast<int64_t>(number))
               : std::nullopt;
  } else {
    return std::nullopt;
  }
}

// The request body's fields; the reference audio is only located, and
// decoded once the request is admitted.
SpeechRequest ParseRequest(const Json &body,
                           std::optional<ReferenceSource> &reference_source) {
  if (!body.is_object()) {
    throw std::invalid_argument("speech request body must be a JSON object");
  } else {
  }
  speech_service::RejectUnsupportedFields(
      body, kUnsupportedFields, "Fun-CosyVoice3 on this server",
      "ref_audio, ref_text, references, instructions, temperature, top_p, "
      "top_k, repetition_penalty, seed and max_new_tokens");
  const std::string input =
      speech_service::ParseInput(body, kMaxInputCharacters);

  SpeechRequest request;
  request.text.text = input;
  const Json instructions = FieldOr(body, "instructions", Json());
  if (instructions.is_string()) {
    // Note (Jiaxin Deng): as CUDA, blank instructions are none.
    const std::string stripped =
        omni_common::StripUnicodeWhitespace(instructions.get<std::string>());
    if (omni_common::CodePointCount(stripped) > kMaxInputCharacters) {
      throw std::invalid_argument("instructions must be at most " +
                                  std::to_string(kMaxInputCharacters) +
                                  " characters");
    } else if (!stripped.empty()) {
      request.text.instructions = stripped;
    } else {
    }
  } else if (!instructions.is_null()) {
    throw std::invalid_argument("instructions must be a string");
  } else {
  }
  const speech_service::RequestReference reference =
      speech_service::ParseReference(body, "Fun-CosyVoice3",
                                     kMaxInputCharacters);
  if (reference.text.has_value() && request.text.instructions.has_value()) {
    throw std::invalid_argument(
        "Fun-CosyVoice3 accepts either ref_text or instructions, not both");
  } else {
  }
  request.text.reference_text = reference.text;
  reference_source = reference.audio;
  const Json language = FieldOr(body, "language", Json());
  if (!language.is_null() && !language.is_string()) {
    throw std::invalid_argument("language must be a string");
  } else {
  }
  const Json model = FieldOr(body, "model", Json());
  if (model.is_string()) {
    request.model = model.get<std::string>();
  } else if (!model.is_null()) {
    throw std::invalid_argument("model must be a string");
  } else {
  }
  speech_service::RequireDefaultVoice(body);

  const Json response_format =
      PresentFieldOr(body, "response_format", Json("wav"));
  if (!response_format.is_string()) {
    throw std::invalid_argument("response_format must be a string");
  } else {
  }
  // Note (Minyi Tang): as CUDA's response_format.strip().lower().
  for (const char character : omni_common::StripUnicodeWhitespace(
           response_format.get<std::string>())) {
    request.response_format.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
  }
  if (request.response_format != "pcm" && request.response_format != "wav") {
    throw std::invalid_argument("response_format must be one of: pcm, wav");
  } else {
  }

  const Json stream = PresentFieldOr(body, "stream", Json(false));
  if (!stream.is_boolean()) {
    throw std::invalid_argument("stream must be a boolean");
  } else {
  }
  request.stream = stream.get<bool>();
  if (PresentFieldOr(body, "stream_format", Json("audio")) != "audio") {
    throw std::invalid_argument("stream_format must be audio");
  } else {
  }
  if (request.stream && request.response_format != "pcm") {
    throw std::invalid_argument("stream=true requires response_format='pcm'");
  } else {
  }

  const Json speed = PresentFieldOr(body, "speed", Json(1.0));
  if (!speed.is_number() || speed.get<double>() != 1.0) {
    throw std::invalid_argument("speed must be 1.0 on this model");
  } else {
  }
  cosyvoice3::SamplingOptions &sampling = request.sampling;
  sampling.temperature =
      NumberField(body, "temperature", sampling.temperature, 0.0,
                  std::numeric_limits<double>::max(), "of at least 0");
  sampling.top_p =
      NumberField(body, "top_p", sampling.top_p, 0.0, 1.0, "in (0, 1]");
  if (sampling.top_p == 0.0f) {
    throw std::invalid_argument("top_p must be a number in (0, 1]");
  } else {
  }
  sampling.repetition_penalty =
      NumberField(body, "repetition_penalty", sampling.repetition_penalty, 0.0,
                  kMaxRepetitionPenalty, "in (0, 2]");
  if (sampling.repetition_penalty == 0.0f) {
    throw std::invalid_argument(
        "repetition_penalty must be a number in (0, 2]");
  } else {
  }
  const std::optional<int64_t> top_k =
      IntegralValue(FieldOr(body, "top_k", Json(sampling.top_k)));
  if (!top_k.has_value() || (*top_k != -1 && *top_k < 1) ||
      *top_k > cosyvoice3::kTotalSpeechVocabularySize) {
    throw std::invalid_argument(
        "top_k must be -1 or an integer from 1 to " +
        std::to_string(cosyvoice3::kTotalSpeechVocabularySize));
  } else {
  }
  sampling.top_k = static_cast<int>(*top_k);
  const Json seed = FieldOr(body, "seed", Json());
  if (IntegralValue(seed).has_value()) {
    sampling.seed = static_cast<uint64_t>(*IntegralValue(seed));
  } else if (seed.is_null()) {
    static thread_local std::mt19937_64 generator{std::random_device{}()};
    sampling.seed = generator();
  } else {
    throw std::invalid_argument("seed must be an integer");
  }
  const Json max_new_tokens = FieldOr(body, "max_new_tokens", Json());
  const std::optional<int64_t> token_limit = IntegralValue(max_new_tokens);
  if (max_new_tokens.is_null()) {
  } else if (!token_limit.has_value()) {
    throw std::invalid_argument("max_new_tokens must be an integer");
  } else if (*token_limit <= 0) {
    throw std::invalid_argument("max_new_tokens must be greater than 0");
  } else if (*token_limit > cosyvoice3::kMaxSpeechTokens) {
    throw std::invalid_argument("max_new_tokens must be at most " +
                                std::to_string(cosyvoice3::kMaxSpeechTokens));
  } else {
    sampling.max_new_tokens = static_cast<int>(*token_limit);
  }
  return request;
}

class CosyVoice3Service : public speech_service::SpeechServedModel {
public:
  CosyVoice3Service(const std::filesystem::path &model_directory,
                    int max_queued_requests, double request_timeout_seconds,
                    std::optional<std::filesystem::path> allowed_directory,
                    const omni_common::DraftOptions &draft)
      : SpeechServedModel(kMaxRequestBodyBytes, max_queued_requests,
                          request_timeout_seconds),
        model_(model_directory, draft),
        allowed_directory_(std::move(allowed_directory)) {}

private:
  int SampleRate() const override { return cosyvoice3::kSampleRate; }

  speech_service::SpeechJob ParseSpeech(const Json &body) override {
    std::optional<ReferenceSource> reference_source;
    auto request =
        std::make_shared<SpeechRequest>(ParseRequest(body, reference_source));
    speech_service::SpeechJob job;
    job.model = request->model;
    job.response_format = request->response_format;
    job.stream = request->stream;
    job.starts_stream_at_admission = true;
    // Note (Jiaxin Deng): the text is tokenized and the reference audio read
    // and resampled only once the request holds a slot, so a burst of long
    // texts or large references cannot hold more than the queue allows.
    job.prepare = [this, request, reference_source]() {
      std::tie(request->prompt_ids, request->target_ids) =
          model_.EncodeText(request->text);
      // Note (Jiaxin Deng): SOS, the text, TASK and every speech token must
      // fit the decoder's context, which text of unmerged bytes can overflow.
      if (request->prompt_ids.size() + request->target_ids.size() + 2 +
              kMaxReferenceSpeechTokens + cosyvoice3::kMaxSpeechTokens >
          static_cast<size_t>(cosyvoice3::kMaxContextTokens)) {
        throw std::invalid_argument(
            "input and instructions take too many text tokens");
      } else if (reference_source.has_value()) {
        request->reference_audio =
            cosyvoice3::ReadReferenceAudio(omni_common::ReferenceFileBytes(
                *reference_source->text, reference_source->is_base64,
                allowed_directory_));
      } else {
      }
    };
    job.synthesize = [this,
                      request](const speech_service::SpeechContext &context) {
      return Synthesize(*request, context);
    };
    return job;
  }

  speech_service::SpeechResult
  Synthesize(const SpeechRequest &request,
             const speech_service::SpeechContext &context) {
    const auto check = [&] {
      if (context.cancel.load()) {
        throw omni_common::GenerationCancelled();
      } else {
        context.check_deadline();
      }
    };
    const std::vector<int> &prompt_ids = request.prompt_ids;
    const std::vector<int> &target_ids = request.target_ids;
    std::optional<cosyvoice3::Reference> reference;
    if (request.reference_audio.has_value()) {
      const cosyvoice3::ReferenceAudio &audio = *request.reference_audio;
      reference = references_.Get(
          omni_common::ReferenceKey({omni_common::BytesOf(audio.samples_16k),
                                     omni_common::BytesOf(audio.samples_24k)}),
          [&] { return model_.EncodeReference(audio); });
    } else {
    }
    // Note (Jiaxin Deng): as on CUDA, the LLM's speech prompt is the
    // reference's tokens only when its transcript is given.
    const std::vector<int> prompt_speech_tokens =
        reference.has_value() && request.text.reference_text.has_value()
            ? reference->speech_tokens
            : std::vector<int>();
    check();
    const cosyvoice3::GeneratedSpeech generated = model_.Generate(
        prompt_ids, target_ids, prompt_speech_tokens, request.sampling,
        context.cancel, [&](int) { check(); });
    const std::vector<int> kept =
        cosyvoice3::TrimSilentRuns(generated.speech_tokens);
    if (kept.empty()) {
      // Note (Minyi Tang): the CUDA vocoder raises on no speech tokens
      // rather than answer silence.
      throw std::runtime_error("Fun-CosyVoice3 generated no speech tokens");
    } else {
    }
    const mlx::core::array samples = model_.Vocode(kept, reference, check);
    context.send(std::vector<float>(samples.data<float>(),
                                    samples.data<float>() + samples.size()));
    // Note (Jiaxin Deng): the prompt counts SOS and TASK around the text, and
    // the speech prompt after them.
    return {generated.finish_reason,
            prompt_ids.size() + target_ids.size() +
                prompt_speech_tokens.size() + 2,
            static_cast<int>(generated.speech_tokens.size())};
  }

  cosyvoice3::CosyVoice3Model model_;
  omni_common::ReferenceCache<cosyvoice3::Reference> references_{
      kReferenceCacheSize};
  const std::optional<std::filesystem::path> allowed_directory_;
};

} // namespace

int main(int argc, char **argv) {
  std::optional<std::filesystem::path> allowed_directory;
  omni_common::DraftOptions draft;
  asr_service::ServedKind kind;
  kind.model_kind = "cosyvoice3";
  speech_service::AddSpeechFlags(
      kind, [&allowed_directory,
             &draft](const std::filesystem::path &model_directory,
                     int max_queued_requests, double request_timeout_seconds) {
        return std::make_unique<CosyVoice3Service>(
            model_directory, max_queued_requests, request_timeout_seconds,
            allowed_directory, draft);
      });
  for (auto &[flag, handler] : draft.Flags()) {
    kind.flags[flag] = std::move(handler);
  }
  const auto check_speech_flags = std::move(kind.check_flags);
  kind.check_flags = [check_speech_flags, &draft]() {
    if (check_speech_flags) {
      check_speech_flags();
    } else {
    }
    draft.Check();
  };
  speech_service::AddLocalMediaFlag(kind, allowed_directory);
  return asr_service::Serve(argc, argv, kind);
}
