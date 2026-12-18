// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/kaldi_fbank.h"
#include "gpt_sovits/gpt_sovits_reference.h"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

constexpr int kFrameSamples = 400;
constexpr int kHopSamples = 160;
constexpr double kPoveyExponent = 0.85;
// The scale the shared fbank gives its samples, which this model's lack.
constexpr float kFbankSampleScale = 32768.0f;
constexpr float kBatchNormEps = 1e-5f;
// The blocks clip their activations here instead of using a plain ReLU.
constexpr float kActivationCeiling = 20.0f;
// The stages from this one on merge their branches by attentional fusion.
constexpr size_t kFirstFusionStage = 2;

// The convolution a batch norm follows: bn1 and bns.0 name theirs conv1 and
// convs.0, and a norm inside a sequence comes one place after its own.
std::string ConvolutionBefore(const std::string &norm) {
  std::string convolution = norm;
  const size_t position = norm.rfind("bn");
  if (position != std::string::npos) {
    convolution.replace(position, 2, "conv");
  } else {
    --convolution.back();
  }
  return convolution;
}

omni_common::WeightMap SpeakerWeights(const std::filesystem::path &directory,
                                      mx::Dtype dtype) {
  const omni_common::WeightMap stored =
      MlxConvolutionLayout(omni_common::LoadSafetensors(directory));
  const auto float_weight = [&](const std::string &name) {
    return mx::astype(stored.at(name), mx::float32);
  };
  // Every convolution, then those a batch norm follows with it folded in.
  omni_common::WeightMap weights;
  for (const auto &[name, weight] : stored) {
    if (weight.ndim() == 4) {
      weights.insert_or_assign(name, weight);
    } else {
    }
  }
  const std::string suffix = ".running_mean";
  for (const auto &[name, running_mean] : stored) {
    if (name.ends_with(suffix)) {
      const std::string norm = name.substr(0, name.size() - suffix.size());
      const std::string convolution = ConvolutionBefore(norm);
      const mx::array scale =
          mx::multiply(float_weight(norm + ".weight"),
                       mx::rsqrt(mx::add(float_weight(norm + ".running_var"),
                                         mx::array(kBatchNormEps))));
      const mx::array offset =
          mx::subtract(stored.contains(convolution + ".bias")
                           ? float_weight(convolution + ".bias")
                           : mx::array(0.0f),
                       float_weight(name));
      weights.insert_or_assign(
          convolution + ".weight",
          mx::multiply(float_weight(convolution + ".weight"),
                       mx::reshape(scale, {-1, 1, 1, 1})));
      weights.insert_or_assign(
          convolution + ".bias",
          mx::add(mx::multiply(offset, scale), float_weight(norm + ".bias")));
    } else {
    }
  }
  for (auto &[name, weight] : weights) {
    // Note (XXXXRT666): a 1x1 convolution is a matrix product, which MLX runs
    // about twice as fast as its convolution.
    const bool is_pointwise =
        weight.ndim() == 4 && weight.shape(1) == 1 && weight.shape(2) == 1;
    weight =
        mx::astype(is_pointwise ? mx::squeeze(weight, {1, 2}) : weight, dtype);
  }
  return weights;
}

mx::array ClippedRelu(const mx::array &x) {
  static const auto compiled = mx::compile(
      [](const std::vector<mx::array> &inputs) {
        const mx::array &hidden = inputs[0];
        return std::vector<mx::array>{
            mx::clip(hidden, omni_common::Scalar(0.0f, hidden),
                     omni_common::Scalar(kActivationCeiling, hidden))};
      },
      true);
  return compiled({x})[0];
}

// Blends two feature maps [1, mel bins, frames, channels] with a learned gate
// in [0, 2].
mx::array Fuse(const omni_common::Checkpoint &checkpoint,
               const std::string &prefix, const mx::array &x,
               const mx::array &y) {
  const std::string layers = prefix + ".local_att.";
  const mx::array hidden = omni_common::Silu(
      checkpoint.Linear(mx::concatenate({x, y}, -1), layers + "0"));
  static const auto blend = mx::compile(
      [](const std::vector<mx::array> &inputs) {
        const mx::array gate = mx::tanh(inputs[2]);
        const mx::array one = omni_common::Scalar(1.0f, gate);
        return std::vector<mx::array>{
            mx::add(mx::multiply(inputs[0], mx::add(one, gate)),
                    mx::multiply(inputs[1], mx::subtract(one, gate)))};
      },
      true);
  return blend({x, y, checkpoint.Linear(hidden, layers + "3")})[0];
}

// A Res2Net block: each of scale branches also sees the branch before it.
mx::array ResidualBlock(const omni_common::Checkpoint &checkpoint,
                        const std::string &prefix, const mx::array &x,
                        int stride, int scale, bool uses_fusion) {
  // The strided convolutions have 1x1 kernels, so they read every stride-th
  // bin and frame.
  const mx::array input = stride == 1 ? x
                                      : mx::slice(x, {0, 0, 0, 0}, x.shape(),
                                                  {1, stride, stride, 1});
  const std::vector<mx::array> splits = mx::split(
      ClippedRelu(checkpoint.Linear(input, prefix + ".conv1")), scale, -1);
  std::vector<mx::array> branches;
  for (int i = 0; i < scale; ++i) {
    mx::array branch = splits[i];
    if (i > 0 && uses_fusion) {
      branch =
          Fuse(checkpoint, prefix + ".fuse_models." + std::to_string(i - 1),
               branches.back(), branch);
    } else if (i > 0) {
      branch = mx::add(branches.back(), branch);
    } else {
    }
    branches.push_back(ClippedRelu(checkpoint.Conv2d(
        branch, prefix + ".convs." + std::to_string(i), 1, 1)));
  }
  const mx::array hidden =
      checkpoint.Linear(mx::concatenate(branches, -1), prefix + ".conv3");
  const std::string shortcut = prefix + ".shortcut.0";
  return ClippedRelu(mx::add(hidden, checkpoint.Has(shortcut + ".weight")
                                         ? checkpoint.Linear(input, shortcut)
                                         : input));
}

// Log mel energies [frames, mel_bin_count] as Kaldi computes them, under a
// Povey window.
mx::array SpeakerFbank(const std::vector<float> &samples, int mel_bin_count) {
  std::vector<float> window(kFrameSamples);
  for (int i = 0; i < kFrameSamples; ++i) {
    window[i] = static_cast<float>(
        std::pow(0.5 - 0.5 * std::cos(2 * M_PI * i / (kFrameSamples - 1)),
                 kPoveyExponent));
  }
  const int fft_size = omni_common::PaddedFftSize(kFrameSamples);
  const std::vector<double> banks =
      omni_common::KaldiMelBanks(fft_size, mel_bin_count);
  const mx::array mel_filters = mx::transpose(
      mx::array(banks.begin(), {mel_bin_count, fft_size / 2 + 1}, mx::float32));
  constexpr float power_scale = kFbankSampleScale * kFbankSampleScale;
  return mx::subtract(omni_common::KaldiFbank(
                          samples, window, kHopSamples, mel_filters,
                          std::numeric_limits<float>::epsilon() * power_scale),
                      mx::array(std::log(power_scale)));
}

} // namespace

SpeakerEncoder::SpeakerEncoder(const std::filesystem::path &directory,
                               mx::Dtype dtype)
    : checkpoint_(SpeakerWeights(directory, dtype), nlohmann::json::object()) {
  const nlohmann::json config =
      omni_common::ReadJson(directory / "config.json");
  blocks_per_stage_ = config.at("blocks_per_stage").get<std::vector<int>>();
  scale_ = config.at("scale").get<int>();
  mel_bin_count_ = config.at("mel_bins").get<int>();
  if (blocks_per_stage_.size() != 4) {
    throw std::runtime_error("the speaker encoder must have four stages");
  } else {
  }
}

mx::array SpeakerEncoder::Embed(const std::vector<float> &samples_16k) const {
  const mx::array fbank =
      mx::astype(SpeakerFbank(samples_16k, mel_bin_count_),
                 checkpoint_.Weight("conv1.weight").dtype());
  // [1, mel bins, frames, channels].
  mx::array x = mx::expand_dims(mx::transpose(fbank), {0, 3});
  const mx::array stem = checkpoint_.Conv2d(x, "conv1", 1, 1);
  x = mx::maximum(stem, omni_common::Scalar(0.0f, stem));
  std::vector<mx::array> stages;
  for (size_t stage = 0; stage < blocks_per_stage_.size(); ++stage) {
    for (int block = 0; block < blocks_per_stage_[stage]; ++block) {
      x = ResidualBlock(
          checkpoint_,
          "layer" + std::to_string(stage + 1) + "." + std::to_string(block), x,
          stage > 0 && block == 0 ? 2 : 1, scale_, stage >= kFirstFusionStage);
    }
    stages.push_back(x);
  }
  const mx::array fused =
      Fuse(checkpoint_, "fuse34", stages[3],
           checkpoint_.Conv2d(stages[2], "layer3_ds", 2, 1));
  // Averaged over frames, then flattened with the channels outermost.
  return mx::reshape(
      mx::transpose(mx::mean(mx::astype(fused, mx::float32), 2), {0, 2, 1}),
      {1, -1});
}

} // namespace gpt_sovits
