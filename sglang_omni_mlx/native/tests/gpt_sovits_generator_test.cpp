// SPDX-License-Identifier: Apache-2.0
// The GPT-SoVITS waveform generator with random weights: its spectral
// convolutions against mx::conv1d, and rows generated together against each
// row alone.
#include "gpt_sovits/gpt_sovits_modules.h"

#include <cmath>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gpt_sovits/gpt_sovits_spectral_convolution.h"
#include "mlx/mlx.h"

namespace {

namespace mx = mlx::core;

constexpr float kTolerance = 1e-3f;
constexpr int kFrameChannels = 8;

int failures = 0;

void ExpectClose(const mx::array &actual, const mx::array &expected,
                 const std::string &what) {
  if (actual.shape() != expected.shape()) {
    std::cerr << what << ": wrong shape\n";
    ++failures;
  } else {
    mx::array difference = mx::max(mx::abs(mx::subtract(actual, expected)));
    const float largest = difference.item<float>();
    if (std::isnan(largest) || largest > kTolerance) {
      std::cerr << what << ": differs by " << largest << "\n";
      ++failures;
    } else {
    }
  }
}

// Random weights in PyTorch's layout, scaled to keep the signal's size.
mx::array RandomWeight(const mx::Shape &shape) {
  return mx::divide(
      mx::random::normal(shape),
      mx::array(std::sqrt(static_cast<float>(shape[1] * shape[2]))));
}

void TestSpectralConvolution() {
  constexpr int channels = 12;
  for (const int kernel_size : {7, 11}) {
    const gpt_sovits::SpectralConvolution convolution(kernel_size, mx::float32);
    const mx::array weight = RandomWeight({channels, kernel_size, channels});
    const mx::array transformed = convolution.TransformWeight(weight);
    for (const int dilation : {1, 3, 5}) {
      for (const int frames : {1, 5, 64, 333}) {
        const mx::array x = mx::random::normal({1, frames, channels});
        ExpectClose(
            convolution.Convolve(x, transformed, dilation),
            mx::conv1d(x, weight, 1, kernel_size / 2 * dilation, dilation),
            "kernel " + std::to_string(kernel_size) + ", dilation " +
                std::to_string(dilation) + ", " + std::to_string(frames) +
                " frames");
      }
    }
  }
}

// Two stages, the first wide enough for spectral convolutions.
gpt_sovits::WaveformGenerator RandomGenerator() {
  const gpt_sovits::GeneratorConfig config{
      .resblock_kernel_sizes = {3, 7, 11},
      .resblock_dilation_sizes = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}},
      .upsample_rates = {4, 2},
      .upsample_kernel_sizes = {8, 4}};
  int channels = 192;
  omni_common::WeightMap weights;
  const auto add = [&](const std::string &name, const mx::Shape &shape,
                       int bias_channels) {
    weights.emplace(name + ".weight", RandomWeight(shape));
    weights.emplace(name + ".bias", mx::random::normal({bias_channels}));
  };
  add("conv_pre", {channels, kFrameChannels, 7}, channels);
  int block_index = 0;
  for (size_t stage = 0; stage < config.upsample_rates.size(); ++stage) {
    add("ups." + std::to_string(stage),
        {channels, channels / 2, config.upsample_kernel_sizes[stage]},
        channels / 2);
    channels /= 2;
    for (const int kernel_size : config.resblock_kernel_sizes) {
      const std::string block = "resblocks." + std::to_string(block_index++);
      for (const char *convolutions : {".convs1.", ".convs2."}) {
        for (int pair = 0; pair < 3; ++pair) {
          add(block + convolutions + std::to_string(pair),
              {channels, channels, kernel_size}, channels);
        }
      }
    }
  }
  add("conv_post", {1, channels, 7}, 1);
  return gpt_sovits::WaveformGenerator(std::move(weights), config, mx::float32);
}

void TestRowsTogether() {
  const gpt_sovits::WaveformGenerator generator = RandomGenerator();
  const auto no_check = [] {};
  for (const std::vector<int> &lengths :
       {std::vector<int>{30, 30}, std::vector<int>{30, 17, 17}}) {
    const int rows = static_cast<int>(lengths.size());
    const mx::array frames =
        mx::random::normal({rows, lengths.front(), kFrameChannels});
    const std::vector<mx::array> together =
        generator.Generate(frames, std::nullopt, lengths, 100, no_check);
    for (int row = 0; row < rows; ++row) {
      const mx::array alone = mx::slice(
          frames, {row, 0, 0}, {row + 1, lengths[row], kFrameChannels});
      ExpectClose(together[row],
                  generator.Generate(alone, std::nullopt, {lengths[row]}, 100,
                                     no_check)[0],
                  "row " + std::to_string(row) + " of " + std::to_string(rows));
    }
  }
}

} // namespace

int main() {
  mx::random::seed(0);
  TestSpectralConvolution();
  TestRowsTogether();
  if (failures > 0) {
    std::cerr << failures << " GPT-SoVITS generator checks failed\n";
    return 1;
  } else {
    std::cout << "GPT-SoVITS generator tests passed\n";
    return 0;
  }
}
