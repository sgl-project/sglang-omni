// SPDX-License-Identifier: Apache-2.0
// Native FireRedTTS3 server: POST /v1/audio/speech with WAV/PCM file output or
// incremental 16-bit PCM streaming as RedAE decodes each generated patch chunk,
// plus Voxt's supervisor protocol.
//
//   firered_tts3_server --model-path DIR [--model-name NAME] [--host H]
//       [--port P] [--max-queued-requests N] [--request-timeout-s S]
//       [--allowed-local-media-path DIR] [--full-precision]
//   firered_tts3_server --supervised --model-kind firered_tts3
//       --model-directory DIR [--max-queued-requests N]
//       [--request-timeout-s S] [--allowed-local-media-path DIR]
//       [--full-precision]
#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/asr_service.h"
#include "common/generation.h"
#include "common/reference_audio.h"
#include "common/reference_cache.h"
#include "common/speech_service.h"
#include "common/text.h"
#include "firered_tts3/firered_tts3_model.h"

namespace {

using speech_service::FieldOr;
using speech_service::Json;
using speech_service::NumberField;
using speech_service::PresentFieldOr;
using speech_service::ReferenceSource;

constexpr size_t kMaxInputCharacters = 4096;
constexpr size_t kMaxRequestBodyBytes = 32 * 1024 * 1024;
constexpr size_t kReferenceCacheCapacity = 16;
constexpr double kMaxEditSeconds = 20.0;

const speech_service::UnsupportedFields kUnsupportedFields = {
    {"duration_tokens", "initial_codec_chunk_frames", "max_new_tokens",
     "repetition_penalty", "stream_codec_output", "suppress_bootstrap_silence",
     "token_count", "x_vector_only_mode"},
    {},
    {},
};

int PositiveIntField(const Json &object, const char *name, int fallback) {
  const Json value = FieldOr(object, name, Json());
  if (value.is_null()) {
    return fallback;
  } else if (!value.is_number_integer() || value.is_boolean()) {
    throw std::invalid_argument(std::string(name) + " must be an integer");
  } else {
  }
  const int64_t parsed = value.get<int64_t>();
  if (parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  } else {
    return static_cast<int>(parsed);
  }
}

int NonNegativeIntField(const Json &object, const char *name, int fallback) {
  const Json value = FieldOr(object, name, Json());
  if (value.is_null()) {
    return fallback;
  } else if (!value.is_number_integer() || value.is_boolean()) {
    throw std::invalid_argument(std::string(name) + " must be an integer");
  } else {
  }
  const int64_t parsed = value.get<int64_t>();
  if (parsed < 0 || parsed > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string(name) + " must be non-negative");
  } else {
    return static_cast<int>(parsed);
  }
}

struct ParsedSpeechRequest {
  firered_tts3::GenerationOptions options;
  std::optional<std::string> model;
  std::string response_format;
  bool stream = false;
  std::optional<ReferenceSource> reference_source;
  std::optional<std::string> reference_wav_bytes;
};

ParsedSpeechRequest ParseRequest(const Json &body,
                                 const firered_tts3::FireRedTTS3Config &cfg) {
  if (!body.is_object()) {
    throw std::invalid_argument("speech request body must be a JSON object");
  } else {
  }
  speech_service::RejectUnsupportedFields(
      body, kUnsupportedFields, "FireRedTTS3",
      "task_type, language, instructions, ref_audio, ref_text, references, "
      "speed, temperature, top_p, top_k, seed and stage_params");
  const speech_service::SpeechJob common =
      speech_service::ParseCommonFields(body);
  speech_service::RequireDefaultVoice(body);

  ParsedSpeechRequest request;
  request.model = speech_service::ParseModel(body);
  request.response_format = common.response_format;
  request.stream = common.stream;

  const Json task_field = FieldOr(body, "task_type", Json());
  if (task_field.is_string()) {
    request.options.task_type = firered_tts3::ParseTaskType(
        task_field.get<std::string>(), /*allow_tts_alias=*/false);
  } else if (!task_field.is_null()) {
    throw std::invalid_argument("task_type must be a string");
  } else {
  }

  const bool allow_empty_input =
      cfg.variant == firered_tts3::Variant::kInstruct &&
      (request.options.task_type == firered_tts3::TaskType::kSemanticEdit ||
       request.options.task_type == firered_tts3::TaskType::kAcousticEdit);
  const Json input_field = FieldOr(body, "input", Json());
  if (allow_empty_input &&
      (input_field.is_null() ||
       (input_field.is_string() &&
        omni_common::StripUnicodeWhitespace(input_field.get<std::string>())
            .empty()))) {
    request.options.text.clear();
  } else {
    request.options.text =
        speech_service::ParseInput(body, kMaxInputCharacters);
  }

  const Json instructions_field = FieldOr(body, "instructions", Json());
  if (instructions_field.is_string()) {
    const std::string stripped = omni_common::StripUnicodeWhitespace(
        instructions_field.get<std::string>());
    if (omni_common::CodePointCount(stripped) > kMaxInputCharacters) {
      throw std::invalid_argument("instructions must be at most " +
                                  std::to_string(kMaxInputCharacters) +
                                  " characters");
    } else if (!stripped.empty()) {
      request.options.instructions = stripped;
    } else {
    }
  } else if (!instructions_field.is_null()) {
    throw std::invalid_argument("instructions must be a string");
  } else {
  }

  const Json language_field = FieldOr(body, "language", Json());
  if (language_field.is_string()) {
    const std::string lang =
        omni_common::StripUnicodeWhitespace(language_field.get<std::string>());
    if (!lang.empty()) {
      request.options.language = lang;
    } else {
    }
  } else if (!language_field.is_null()) {
    throw std::invalid_argument("language must be a string");
  } else {
  }

  const speech_service::RequestReference ref =
      speech_service::ParseReference(body, "FireRedTTS3", kMaxInputCharacters);
  request.reference_source = ref.audio;
  request.options.reference_text = ref.text;

  const Json stage_params = FieldOr(body, "stage_params", Json::object());
  if (!stage_params.is_object()) {
    throw std::invalid_argument("stage_params must be an object");
  } else {
  }
  const Json talker = FieldOr(stage_params, "talker", Json::object());
  if (!talker.is_object()) {
    throw std::invalid_argument("stage_params.talker must be an object");
  } else {
  }
  const Json preprocessing =
      FieldOr(stage_params, "preprocessing", Json::object());
  if (!preprocessing.is_object()) {
    throw std::invalid_argument("stage_params.preprocessing must be an object");
  } else {
  }

  // AcousticEdit falls back to speed / stage_params.preprocessing attributes
  // when explicit instructions are omitted.
  if (request.options.task_type == firered_tts3::TaskType::kAcousticEdit &&
      !request.options.instructions.has_value()) {
    std::string attribute = "Speed";
    const Json attr_field =
        FieldOr(preprocessing, "acoustic_attribute", Json());
    if (attr_field.is_string()) {
      attribute = attr_field.get<std::string>();
    } else if (!attr_field.is_null()) {
      throw std::invalid_argument(
          "stage_params.preprocessing.acoustic_attribute must be a string");
    } else {
    }
    const double speed =
        NumberField(body, "speed", 1.0f, 0.25, 4.0, "between 0.25 and 4.0");
    const Json val_field = FieldOr(preprocessing, "acoustic_value", Json());
    double value = speed;
    if (!val_field.is_null()) {
      if (!val_field.is_number() || val_field.is_boolean()) {
        throw std::invalid_argument(
            "stage_params.preprocessing.acoustic_value must be a number");
      } else {
      }
      value = val_field.get<double>();
    } else {
    }
    request.options.instructions =
        firered_tts3::FormatAcousticInstruction(attribute, value);
  } else {
    const Json speed = PresentFieldOr(body, "speed", Json(1.0));
    if (!speed.is_number() || speed.get<double>() != 1.0) {
      throw std::invalid_argument(
          "speed must be 1.0 unless task_type is AcousticEdit without "
          "instructions");
    } else {
    }
  }

  request.options.n_timesteps =
      PositiveIntField(talker, "n_timesteps", cfg.default_n_timesteps);
  const float default_cfg = firered_tts3::DefaultGuidanceScale(
      cfg.variant, request.options.task_type, cfg.default_inference_cfg);
  request.options.inference_cfg = NumberField(
      talker, "inference_cfg", default_cfg, 0.0, 20.0, "between 0.0 and 20.0");
  request.options.stop_threshold =
      NumberField(talker, "stop_threshold", cfg.default_stop_threshold, 0.0,
                  1.0, "between 0.0 and 1.0");
  request.options.min_patches =
      NonNegativeIntField(talker, "min_patches", cfg.default_min_patches);
  // As CUDA, a request may shorten the model's limit but not raise it.
  request.options.max_patches =
      std::min(PositiveIntField(talker, "max_patches", cfg.default_max_patches),
               cfg.default_max_patches);

  const Json seed_field =
      FieldOr(body, "seed", FieldOr(talker, "seed", Json()));
  if (!seed_field.is_null()) {
    if (!seed_field.is_number_integer() || seed_field.is_boolean() ||
        (!seed_field.is_number_unsigned() && seed_field.get<int64_t>() < 0)) {
      throw std::invalid_argument("seed must be a non-negative integer");
    } else {
    }
    request.options.seed = seed_field.get<uint64_t>();
  } else {
  }

  const firered_tts3::TextSamplingOptions default_sampling =
      firered_tts3::DefaultTextSampling(request.options.task_type);
  request.options.text_sampling.temperature =
      NumberField(body, "temperature", default_sampling.temperature, 0.0, 5.0,
                  "between 0.0 and 5.0");
  request.options.text_sampling.top_p = NumberField(
      body, "top_p", default_sampling.top_p, 0.0, 1.0, "in [0.0, 1.0]");
  request.options.text_sampling.top_k =
      NonNegativeIntField(body, "top_k", default_sampling.top_k);

  // Validate variant/task requirements before admitting the request into the
  // worker queue so invalid inputs fail immediately with HTTP 400.
  const bool has_ref_audio = request.reference_source.has_value();
  const bool has_ref_text =
      request.options.reference_text.has_value() &&
      !omni_common::StripUnicodeWhitespace(*request.options.reference_text)
           .empty();
  const bool has_instructions =
      request.options.instructions.has_value() &&
      !omni_common::StripUnicodeWhitespace(*request.options.instructions)
           .empty();
  if (cfg.variant == firered_tts3::Variant::kBase) {
    if (request.options.task_type != firered_tts3::TaskType::kTts) {
      throw std::invalid_argument(
          "FireRedTTS3-Base supports only task_type=Base");
    } else if (!has_ref_audio) {
      throw std::invalid_argument("FireRedTTS3-Base requires reference audio");
    } else if (!has_ref_text) {
      throw std::invalid_argument(
          "FireRedTTS3-Base requires reference_text transcript");
    } else if (!firered_tts3::IsSupportedLanguage(request.options.language)) {
      throw std::invalid_argument("unsupported FireRedTTS3 language: " +
                                  request.options.language);
    } else {
    }
  } else {
    switch (request.options.task_type) {
    case firered_tts3::TaskType::kTts:
      if (!has_ref_audio) {
        throw std::invalid_argument(
            "FireRedTTS3-Instruct cloning requires reference audio");
      } else if (!has_ref_text) {
        throw std::invalid_argument(
            "FireRedTTS3-Instruct cloning requires reference_text transcript");
      } else {
      }
      break;
    case firered_tts3::TaskType::kVoiceDesign:
      if (!has_instructions) {
        throw std::invalid_argument(
            "FireRedTTS3 voice_design requires instructions");
      } else if (has_ref_audio) {
        throw std::invalid_argument(
            "FireRedTTS3 voice_design does not accept reference audio");
      } else {
      }
      break;
    case firered_tts3::TaskType::kSemanticEdit:
      if (!has_instructions) {
        throw std::invalid_argument(
            "FireRedTTS3 semantic_edit requires instructions");
      } else if (!has_ref_audio) {
        throw std::invalid_argument(
            "FireRedTTS3 semantic_edit requires source reference audio");
      } else {
      }
      break;
    case firered_tts3::TaskType::kAcousticEdit:
      if (!has_ref_audio) {
        throw std::invalid_argument(
            "FireRedTTS3 acoustic_edit requires source reference audio");
      } else {
      }
      break;
    }
  }

  return request;
}

struct ScopedMlxCacheClear {
  ~ScopedMlxCacheClear() { mlx::core::clear_cache(); }
};

class FireRedTTS3Service : public speech_service::SpeechServedModel {
public:
  FireRedTTS3Service(
      const std::filesystem::path &model_directory, int max_queued_requests,
      double request_timeout_seconds,
      std::optional<std::filesystem::path> allowed_local_media_path)
      : SpeechServedModel(kMaxRequestBodyBytes, max_queued_requests,
                          request_timeout_seconds),
        model_(model_directory),
        allowed_local_media_path_(std::move(allowed_local_media_path)),
        reference_cache_(kReferenceCacheCapacity) {}

private:
  int SampleRate() const override { return model_.SampleRate(); }

  speech_service::SpeechJob ParseSpeech(const Json &body) override {
    auto request = std::make_shared<ParsedSpeechRequest>(
        ParseRequest(body, model_.config()));
    std::optional<std::string> source_text;
    bool source_is_base64 = false;
    if (request->reference_source.has_value()) {
      source_text = *request->reference_source->text;
      source_is_base64 = request->reference_source->is_base64;
    } else {
    }

    speech_service::SpeechJob job;
    job.model = request->model;
    job.response_format = request->response_format;
    job.stream = request->stream;
    job.prepare = [this, request, source_text, source_is_base64]() {
      if (source_text.has_value()) {
        request->reference_wav_bytes = omni_common::ReferenceFileBytes(
            *source_text, source_is_base64, allowed_local_media_path_);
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
  Synthesize(const ParsedSpeechRequest &request,
             const speech_service::SpeechContext &context) {
    const ScopedMlxCacheClear clear_cache_on_exit;
    std::optional<firered_tts3::ReferenceConditioning> reference;
    if (request.reference_wav_bytes.has_value()) {
      const bool is_edit =
          request.options.task_type == firered_tts3::TaskType::kSemanticEdit ||
          request.options.task_type == firered_tts3::TaskType::kAcousticEdit;
      const std::optional<double> max_seconds =
          is_edit ? std::optional<double>(kMaxEditSeconds) : std::nullopt;
      const std::string cap_tag = is_edit ? "cap20" : "full";
      const std::string cache_key =
          omni_common::ReferenceKey({*request.reference_wav_bytes, cap_tag});
      reference = reference_cache_.Get(cache_key, [&] {
        return model_.EncodeReferenceWav(*request.reference_wav_bytes,
                                         max_seconds);
      });
    } else {
    }

    std::vector<float> file_samples;
    const firered_tts3::SynthesisResult result = model_.Synthesize(
        request.options, reference, context.cancel,
        [&](std::vector<float> chunk) {
          if (request.stream) {
            context.send(std::move(chunk));
          } else {
            file_samples.insert(file_samples.end(), chunk.begin(), chunk.end());
          }
        },
        context.check_deadline);

    if (result.patch_count == 0) {
      throw std::runtime_error("FireRedTTS3 generated no audio patches");
    } else if (context.cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else if (!request.stream) {
      context.send(std::move(file_samples));
    } else {
    }
    return {result.finish_reason, result.prompt_token_count,
            result.patch_count};
  }

  firered_tts3::FireRedTTS3Model model_;
  std::optional<std::filesystem::path> allowed_local_media_path_;
  omni_common::ReferenceCache<firered_tts3::ReferenceConditioning>
      reference_cache_;
};

} // namespace

int main(int argc, char **argv) {
  asr_service::ServedKind kind;
  kind.model_kind = "firered_tts3";
  std::optional<std::filesystem::path> allowed_local_media_path;
  speech_service::AddLocalMediaFlag(kind, allowed_local_media_path);
  speech_service::AddSpeechFlags(
      kind, [&allowed_local_media_path](
                const std::filesystem::path &model_directory,
                int max_queued_requests, double request_timeout_seconds) {
        mlx::core::set_cache_limit(asr_service::kDecodeBufferCacheLimitBytes);
        return std::make_unique<FireRedTTS3Service>(
            model_directory, max_queued_requests, request_timeout_seconds,
            allowed_local_media_path);
      });
  return asr_service::Serve(argc, argv, kind);
}
