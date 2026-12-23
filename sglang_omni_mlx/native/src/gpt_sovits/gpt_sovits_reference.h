// SPDX-License-Identifier: Apache-2.0
// What a reference recording conditions synthesis with: HuBERT features
// quantized to prompt semantic ids, SoVITS's spectrogram, v2Pro's
// speaker-verification embedding and V5's mel.
#pragma once

#include <filesystem>
#include <optional>
#include <vector>

#include "common/layers.h"
#include "common/reference_audio.h"
#include "gpt_sovits/gpt_sovits_checkpoint.h"
#include "mlx/mlx.h"

namespace gpt_sovits {

// V5's mels: natural logs in this range map linearly onto the flow model's
// [-1, 1].
inline constexpr int kMelChannels = 100;
inline constexpr float kLogMelMinimum = -12.0f;
inline constexpr float kLogMelMaximum = 2.0f;

struct ReferenceFeatures {
  std::vector<int> prompt_semantic_ids;
  // Linear magnitudes [1, frames, filter_length / 2 + 1], float32.
  mlx::core::array spectrogram;
  // v2Pro and v2ProPlus: [1, 20480], float32.
  std::optional<mlx::core::array> speaker_embedding;
  // V5: mels in the flow model's [-1, 1] range, [1, frames, 100], float32.
  std::optional<mlx::core::array> mel;
};

// The ERes2NetV2 speaker encoder (gpt_sovits_speaker.cpp): 16 kHz audio to
// the embedding SoVITS v2Pro projects into its timbre.
class SpeakerEncoder {
public:
  SpeakerEncoder(const std::filesystem::path &directory,
                 mlx::core::Dtype dtype);
  // [1, 20480], float32.
  mlx::core::array Embed(const std::vector<float> &samples_16k) const;

private:
  omni_common::Checkpoint checkpoint_;
  std::vector<int> blocks_per_stage_;
  int scale_ = 0;
  int mel_bin_count_ = 0;
};

class ReferenceEncoder {
public:
  ReferenceEncoder(const CheckpointPaths &paths, const SoVITSConfig &config,
                   mlx::core::Dtype dtype);

  // Features of a 3 to 10 second recording, evaluated; throws
  // std::invalid_argument for another length.
  ReferenceFeatures Encode(const omni_common::DecodedAudio &audio) const;

private:
  SoVITSConfig config_;
  omni_common::Checkpoint hubert_;
  // ssl_proj and the quantizer's codebook, in float32.
  omni_common::Checkpoint semantic_codec_;
  std::optional<SpeakerEncoder> speaker_encoder_;
};

} // namespace gpt_sovits
