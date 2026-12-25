// SPDX-License-Identifier: Apache-2.0
#include "ming_tts/ming_tts_reference.h"

#include <algorithm>

namespace ming_tts {
namespace mx = mlx::core;

namespace {

constexpr const char *kCamPlusSafetensors = "campplus.safetensors";
constexpr const char *kCamPlusOnnx = "campplus.onnx";

// CampPlus in a model directory, an ONNX export in PyTorch layout, as
// CamPlusEncoder names its weights: campplus.safetensors, which the
// mlx-community checkpoints carry, else the official campplus.onnx, whose
// initializers it holds.
omni_common::WeightMap CamPlusWeights(const std::filesystem::path &directory) {
  const std::filesystem::path safetensors = directory / kCamPlusSafetensors;
  const bool has_safetensors = std::filesystem::is_regular_file(safetensors);
  const std::filesystem::path source =
      has_safetensors ? safetensors : directory / kCamPlusOnnx;
  return omni_common::MingCamPlusWeights(source, has_safetensors);
}

} // namespace

bool HasCamPlusWeights(const std::filesystem::path &directory) {
  return std::filesystem::is_regular_file(directory / kCamPlusSafetensors) ||
         std::filesystem::is_regular_file(directory / kCamPlusOnnx);
}

MingReferenceEncoder::MingReferenceEncoder(
    const std::filesystem::path &directory)
    : speaker_(CamPlusWeights(directory)), audio_(directory) {
  const auto config = omni_common::ReadJson(directory / "config.json");
  const auto &audio = config.at("audio_tokenizer_config");
  // Note (altale): Pad to complete acoustic patches after both encoder
  // reductions.
  alignment_samples_ = config.at("ditar_config").at("patch_size").get<int>() *
                       audio.at("enc_kwargs").value("hop_size", 320) *
                       std::max(1, audio.at("patch_size").get<int>());
}

ReferenceConditioning
MingReferenceEncoder::Encode(const ReferenceAudio &audio) const {
  std::vector<float> padded = audio.samples_44k;
  padded.resize(static_cast<size_t>(PatchCount(padded.size())) *
                    alignment_samples_,
                0.0f);
  const auto latents =
      mx::astype(audio_.Encode(mx::array(padded.data(),
                                         {1, static_cast<int>(padded.size())})),
                 mx::float32);
  const auto speaker = speaker_.Embed(audio.samples_16k);
  mx::async_eval(latents, speaker);
  return {latents, speaker};
}

int MingReferenceEncoder::PatchCount(size_t sample_count) const {
  return static_cast<int>((sample_count + alignment_samples_ - 1) /
                          alignment_samples_);
}

} // namespace ming_tts
