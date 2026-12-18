// SPDX-License-Identifier: Apache-2.0
// SoVITS: semantic ids and phones to a waveform in a reference voice. The v2
// family is a VITS decoder at 32 kHz (gpt_sovits_vits.cpp); V5 generates mels
// by flow matching and vocodes them at 48 kHz (gpt_sovits_v5.cpp).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "gpt_sovits/gpt_sovits_checkpoint.h"
#include "gpt_sovits/gpt_sovits_reference.h"
#include "mlx/mlx.h"

namespace gpt_sovits {

// One sentence to decode.
struct SpeechRow {
  std::vector<int> semantic_ids;
  std::vector<int> phone_ids;
  uint64_t seed = 0;
};

struct DecodeOptions {
  float speed = 1.0f;
  // The v2 family's prior noise.
  float noise_scale = 0.5f;
  // V5's Euler steps and classifier-free guidance.
  int flow_steps = 0;
  float guidance_rate = 0.0f;
};

// A reference voice projected for a decoder; the arrays are the decoder's.
struct Voice {
  std::vector<mlx::core::array> arrays;
};

class SpeechDecoder {
public:
  virtual ~SpeechDecoder() = default;
  // The settings a request starts from.
  virtual DecodeOptions default_options() const = 0;
  // The projections a voice's sentences share, evaluated. prompt_phone_ids
  // are the reference transcript's.
  virtual Voice
  PrepareVoice(const ReferenceFeatures &reference,
               const std::vector<int> &prompt_phone_ids) const = 0;
  // One evaluated float32 waveform per row, in order. Every row has at least
  // one semantic id and one phone. check runs between stages and may throw to
  // cancel.
  virtual std::vector<mlx::core::array>
  Decode(const std::vector<SpeechRow> &rows, const Voice &voice,
         const DecodeOptions &options,
         const std::function<void()> &check) const = 0;
};

// The decoder of a checkpoint; dtype is the waveform generator's and V5's flow
// model's, and the other parts run in float32.
std::unique_ptr<SpeechDecoder> LoadSpeechDecoder(const CheckpointPaths &paths,
                                                 const SoVITSConfig &config,
                                                 mlx::core::Dtype dtype);
std::unique_ptr<SpeechDecoder> LoadVitsDecoder(const CheckpointPaths &paths,
                                               const SoVITSConfig &config,
                                               mlx::core::Dtype dtype);
std::unique_ptr<SpeechDecoder> LoadV5Decoder(const CheckpointPaths &paths,
                                             const SoVITSConfig &config,
                                             mlx::core::Dtype dtype);

} // namespace gpt_sovits
