// SPDX-License-Identifier: Apache-2.0
// Where a GPT-SoVITS model's parts are on disk, and its SoVITS
// hyperparameters. A model is a complete directory (the text-to-semantic model
// at its root beside bert/, hubert/, g2pw/, frontend/, sovits/ and
// speaker_verification/ or vocoder/), or a released entry repository, whose
// config.json maps each shared part to <owner>/<name>@<revision> under
// gpt_sovits_components.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "common/layers.h"

namespace gpt_sovits {

enum class SoVITSVersion { kV2, kV2Pro, kV2ProPlus, kV5Dev, kV5Turbo };

const char *VersionName(SoVITSVersion version);
// V5 generates mels by flow matching; the v2 family decodes with VITS.
bool IsFlowMatching(SoVITSVersion version);
// v2Pro and v2ProPlus add a speaker-verification embedding to the timbre.
bool UsesSpeakerEmbedding(SoVITSVersion version);

struct CheckpointPaths {
  std::filesystem::path text_to_semantic;
  std::filesystem::path sovits;
  std::filesystem::path bert;
  std::filesystem::path hubert;
  std::filesystem::path g2pw;
  std::filesystem::path frontend;
  // v2Pro and v2ProPlus.
  std::optional<std::filesystem::path> speaker_verification;
  // V5.
  std::optional<std::filesystem::path> vocoder;
};

// Finds a model's parts. An entry repository's components are looked up, in
// order, as snapshots of the Hugging Face cache the entry itself is in, then
// as directories beside the entry named like their repositories; a linked
// entry's place is tried before the place it links to. Throws
// std::runtime_error naming the repository and revision of a missing one.
CheckpointPaths ResolveCheckpoint(const std::filesystem::path &model_directory);

// A waveform generator's (HiFi-GAN) shape.
struct GeneratorConfig {
  std::vector<int> resblock_kernel_sizes;
  std::vector<std::vector<int>> resblock_dilation_sizes;
  std::vector<int> upsample_rates;
  std::vector<int> upsample_kernel_sizes;

  int SamplesPerFrame() const;
};

// sovits/config.json, and for V5 the output rate and generator of
// vocoder/config.json.
struct SoVITSConfig {
  SoVITSVersion version = SoVITSVersion::kV2ProPlus;
  // The reference audio's rate and spectrogram.
  int reference_sample_rate = 32000;
  int filter_length = 2048;
  int hop_length = 640;
  int win_length = 2048;
  int inter_channels = 192;
  int hidden_channels = 192;
  int head_count = 2;
  int layer_count = 6;
  int output_sample_rate = 0;
  GeneratorConfig generator;
};

SoVITSConfig LoadSoVITSConfig(const CheckpointPaths &paths);

// PyTorch convolution weights in MLX's layout: [out, in / groups, kernel...]
// to [out, kernel..., in / groups]. Leaves the weights named in
// transposed_prefixes (ConvTranspose1d, [in, out, kernel]) as
// [out, kernel, in]. Only arrays of three or four dimensions whose name ends
// in .weight change.
omni_common::WeightMap
MlxConvolutionLayout(omni_common::WeightMap weights,
                     const std::vector<std::string> &transposed_prefixes = {});

} // namespace gpt_sovits
