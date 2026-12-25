// SPDX-License-Identifier: Apache-2.0
// The /v1/audio/speech body GPT-SoVITS takes, with the CUDA server's fields,
// defaults and limits.
#pragma once

#include <cstddef>

#include "common/speech_service.h"
#include "gpt_sovits/gpt_sovits_checkpoint.h"
#include "gpt_sovits/gpt_sovits_model.h"

namespace gpt_sovits {

// Room for a 10 s reference as base64 stereo float32 WAV at up to 192 kHz
// (20 MiB) and the longest input.
inline constexpr size_t kMaxRequestBodyBytes = 32 * 1024 * 1024;

// A body's fields, with the reference audio still to be read from where
// reference, which points into the body, says it is.
struct ParsedSpeechRequest {
  speech_service::SpeechJob job;
  SynthesisRequest synthesis;
  speech_service::ReferenceSource reference;
};

// default_decode holds the model's decode settings. Throws
// std::invalid_argument for a body to answer with 400.
ParsedSpeechRequest ParseSpeechRequest(const speech_service::Json &body,
                                       SoVITSVersion version,
                                       const DecodeOptions &default_decode);

} // namespace gpt_sovits
