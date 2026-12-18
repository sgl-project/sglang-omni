// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_request.h"

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>

#include "common/text.h"
#include "gpt_sovits/gpt_sovits_text.h"

namespace gpt_sovits {

namespace {

using speech_service::FieldOr;
using speech_service::Json;
using speech_service::NumberField;
using speech_service::PresentFieldOr;

// The speeds CUDA's speech API takes.
constexpr double kMinSpeed = 0.25;
constexpr double kMaxSpeed = 4.0;
constexpr uint64_t kMaxFlowSteps = 128;
// A request's sentences count up from its seed, which CUDA keeps below 2^63.
constexpr uint64_t kMaxSeed = std::numeric_limits<int64_t>::max();
constexpr double kMaxNumber = std::numeric_limits<double>::max();
// The smallest number that is above zero as a float32 too.
constexpr double kAboveZero = std::numeric_limits<float>::min();
const speech_service::UnsupportedFields kUnsupportedFields = {
    {"duration_tokens", "epsilon_cutoff", "initial_codec_chunk_frames",
     "prepend_silence", "sample_rate", "stream_codec_output",
     "suppress_bootstrap_silence", "token_count", "x_vector_only_mode"},
    {"instructions", "task_type"},
    {{"condition_buckets", Json::value_t::object, "an object"},
     {"condition_values", Json::value_t::object, "an object"}},
};

// An integer field within [low, high], or nothing when it is missing or null.
std::optional<uint64_t> IntegerField(const Json &object, const char *name,
                                     uint64_t low, uint64_t high) {
  const Json value = FieldOr(object, name, Json());
  if (value.is_null()) {
    return std::nullopt;
  } else if (!value.is_number_unsigned() || value.get<uint64_t>() < low ||
             value.get<uint64_t>() > high) {
    // Note (XXXXRT666): a parsed integer is unsigned unless it is negative,
    // which no field takes.
    throw std::invalid_argument(
        std::string(name) + " must be an integer from " + std::to_string(low) +
        " to " + std::to_string(high));
  } else {
    return value.get<uint64_t>();
  }
}

TextLanguage ParseLanguage(const Json &body) {
  static const std::map<std::string, TextLanguage> languages{
      {"auto", TextLanguage::kChinese},
      {"chinese", TextLanguage::kChinese},
      {"english", TextLanguage::kEnglish}};
  const Json language = FieldOr(body, "language", Json("Chinese"));
  if (!language.is_string()) {
    throw std::invalid_argument("language must be a string");
  } else {
  }
  const auto found = languages.find(omni_common::AsciiLowercase(
      omni_common::StripUnicodeWhitespace(language.get<std::string>())));
  if (found == languages.end()) {
    throw std::invalid_argument(
        "language must be one of: Auto, Chinese, English");
  } else {
    return found->second;
  }
}

// stage_params, every stage an object holding only settings version takes.
Json ParseStages(const Json &body, SoVITSVersion version) {
  const std::map<std::string, std::set<std::string>> supported{
      {"preprocessing", {"split_sentences"}},
      {"vocoder", IsFlowMatching(version)
                      ? std::set<std::string>{"cfg_rate", "sample_steps"}
                      : std::set<std::string>{"noise_scale"}}};
  Json stages = FieldOr(body, "stage_params", Json::object());
  if (!stages.is_object()) {
    throw std::invalid_argument("stage_params must be an object");
  } else {
  }
  for (const auto &[stage, settings] : stages.items()) {
    if (!settings.is_object()) {
      throw std::invalid_argument("stage_params." + stage +
                                  " must be an object");
    } else {
    }
    const auto found = supported.find(stage);
    for (const auto &[name, value] : settings.items()) {
      if (!value.is_null() &&
          (found == supported.end() || !found->second.contains(name))) {
        throw std::invalid_argument(
            std::string("GPT-SoVITS ") + VersionName(version) +
            " does not take stage_params." + stage + "." + name);
      } else {
      }
    }
  }
  return stages;
}

// The response's fields. As on CUDA, a stream is PCM unless the request names
// a format.
speech_service::SpeechJob ParseResponse(const Json &body) {
  if (body.contains("response_format") ||
      PresentFieldOr(body, "stream", Json(false)) != true) {
    return speech_service::ParseCommonFields(body);
  } else {
    return speech_service::ParseCommonFields(
        {{"response_format", "pcm"},
         {"stream", true},
         {"stream_format",
          PresentFieldOr(body, "stream_format", Json("audio"))}});
  }
}

} // namespace

ParsedSpeechRequest ParseSpeechRequest(const Json &body, SoVITSVersion version,
                                       const DecodeOptions &default_decode) {
  speech_service::RejectUnsupportedFields(
      body, kUnsupportedFields, "GPT-SoVITS on this server",
      "ref_audio, ref_text, references, language, speed, top_k, top_p, "
      "temperature, repetition_penalty, seed, max_new_tokens and "
      "stage_params");
  ParsedSpeechRequest request;
  request.job = ParseResponse(body);
  request.job.model = speech_service::ParseModel(body);
  SynthesisRequest &synthesis = request.synthesis;
  synthesis.stream = request.job.stream;
  synthesis.text = speech_service::ParseInput(body, kMaxRequestCharacters);
  synthesis.language = ParseLanguage(body);
  speech_service::RequireDefaultVoice(body);

  const speech_service::RequestReference reference =
      speech_service::ParseReference(body, "GPT-SoVITS", kMaxRequestCharacters);
  if (!reference.audio.has_value()) {
    throw std::invalid_argument(
        "GPT-SoVITS needs a reference recording: give ref_audio with "
        "ref_text, or one references item");
  } else if (!reference.text.has_value()) {
    throw std::invalid_argument(
        "GPT-SoVITS needs the reference recording's transcript: give "
        "ref_text, or the references item's text");
  } else {
  }
  request.reference = *reference.audio;
  synthesis.reference_text = *reference.text;

  SemanticSampling &sampling = synthesis.sampling;
  sampling.top_k = static_cast<int>(
      IntegerField(body, "top_k", 1, std::numeric_limits<int>::max())
          .value_or(sampling.top_k));
  sampling.top_p = NumberField(body, "top_p", sampling.top_p, kAboveZero, 1.0,
                               "above 0 and at most 1");
  sampling.temperature = NumberField(body, "temperature", sampling.temperature,
                                     0.0, kMaxNumber, "of at least 0");
  sampling.repetition_penalty =
      NumberField(body, "repetition_penalty", sampling.repetition_penalty,
                  kAboveZero, kMaxNumber, "above 0");
  synthesis.max_new_tokens = static_cast<int>(
      IntegerField(body, "max_new_tokens", 1, kMaxRequestSemanticTokens)
          .value_or(synthesis.max_new_tokens));
  const std::optional<uint64_t> seed = IntegerField(body, "seed", 0, kMaxSeed);
  if (seed.has_value()) {
    synthesis.seed = *seed;
  } else {
    static thread_local std::mt19937_64 generator{std::random_device{}()};
    synthesis.seed = generator() & kMaxSeed;
  }

  const Json stages = ParseStages(body, version);
  const Json split_sentences =
      PresentFieldOr(FieldOr(stages, "preprocessing", Json::object()),
                     "split_sentences", Json(synthesis.split_sentences));
  if (!split_sentences.is_boolean()) {
    throw std::invalid_argument("split_sentences must be a boolean");
  } else {
    synthesis.split_sentences = split_sentences.get<bool>();
  }
  DecodeOptions &decode = synthesis.decode;
  decode = default_decode;
  const Json speed = PresentFieldOr(body, "speed", Json(decode.speed));
  if (!speed.is_number() || speed.get<double>() < kMinSpeed ||
      speed.get<double>() > kMaxSpeed) {
    throw std::invalid_argument("speed must be a number from 0.25 to 4");
  } else {
    decode.speed = speed.get<float>();
  }
  // Note (XXXXRT666): ParseStages left only the settings this version takes.
  const Json vocoder = FieldOr(stages, "vocoder", Json::object());
  decode.noise_scale = NumberField(vocoder, "noise_scale", decode.noise_scale,
                                   0.0, kMaxNumber, "of at least 0");
  decode.flow_steps =
      static_cast<int>(IntegerField(vocoder, "sample_steps", 1, kMaxFlowSteps)
                           .value_or(decode.flow_steps));
  decode.guidance_rate = NumberField(vocoder, "cfg_rate", decode.guidance_rate,
                                     0.0, kMaxNumber, "of at least 0");
  PrepareText(synthesis);
  return request;
}

} // namespace gpt_sovits
