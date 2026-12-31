// SPDX-License-Identifier: Apache-2.0
// The blocks the v2 family and V5 share: the semantic codebook, the content
// encoder, the timbre encoder, WaveNet and the HiFi-GAN waveform generator.
// Arrays are [rows, frames, channels]; masks are [rows, frames, 1] with one
// for real frames, absent when no row is padded.
#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "common/layers.h"
#include "gpt_sovits/gpt_sovits_checkpoint.h"
#include "gpt_sovits/gpt_sovits_spectral_convolution.h"
#include "mlx/mlx.h"

namespace gpt_sovits {

// Semantic ids come at 25 Hz and content frames at 50 Hz.
inline constexpr int kSemanticFrameStride = 2;

// The mask of rows of lengths in frames frames, or nothing when every row
// fills them.
std::optional<mlx::core::array> FrameMask(const std::vector<int> &lengths,
                                          int frames, mlx::core::Dtype dtype);

// 50 Hz frames left after speeding speech up by speed.
std::vector<int> SpeedAdjustedLengths(const std::vector<int> &lengths,
                                      float speed);

// Standard normal [rows, longest, channels] float32, each row drawn from its
// own key so its values do not depend on the rest of the batch.
mlx::core::array SampleNoise(const std::vector<uint64_t> &seeds,
                             const std::vector<int> &lengths, int channels,
                             int draw);

// A convolution of kernel size one under prefix in checkpoint, with its bias,
// as one matrix product.
mlx::core::array PointwiseConvolution(const omni_common::Checkpoint &checkpoint,
                                      const mlx::core::array &x,
                                      const std::string &prefix);

// The timbre vector [rows, 1, timbre_channels] of reference spectrograms,
// under ref_enc in checkpoint.
mlx::core::array EncodeTimbre(const omni_common::Checkpoint &checkpoint,
                              const mlx::core::array &spectrogram);

// Semantic ids and phones to content frames [rows, frames, hidden_channels]
// at 50 Hz, under quantizer and enc_p in checkpoint: the codewords repeated to
// 50 Hz, the codeword and phone encoders, cross-attention with the timbre
// [1, 1, width], speed's interpolation and the final encoder.
class ContentEncoder {
public:
  ContentEncoder(const omni_common::Checkpoint &checkpoint,
                 const SoVITSConfig &config);
  mlx::core::array Encode(const std::vector<std::vector<int>> &semantic_ids,
                          const std::vector<std::vector<int>> &phone_ids,
                          const mlx::core::array &timbre, float speed) const;

private:
  const omni_common::Checkpoint &checkpoint_;
  int head_count_;
  int layer_count_;
  // The codebook after the encoder's input projection, [codes, hidden].
  mlx::core::array projected_codebook_;
};

// Gated dilated convolutions with a timbre bias, under prefix in checkpoint.
class WaveNet {
public:
  WaveNet(const omni_common::Checkpoint &checkpoint, std::string prefix,
          int hidden_channels, int layer_count);
  // The bias of every layer's gates, the timbre's and the convolution's own,
  // [1, 1, 2 * hidden * layers].
  mlx::core::array Condition(const mlx::core::array &timbre) const;
  mlx::core::array Forward(const mlx::core::array &x,
                           const mlx::core::array &condition,
                           const std::optional<mlx::core::array> &mask) const;

private:
  const omni_common::Checkpoint &checkpoint_;
  std::string prefix_;
  int hidden_channels_;
  int layer_count_;
};

// HiFi-GAN: latent or mel frames to a waveform.
class WaveformGenerator {
public:
  // weights hold conv_pre, ups, resblocks, conv_post and, for a generator
  // conditioned on timbre, cond, in PyTorch's layout without a prefix.
  WaveformGenerator(omni_common::WeightMap weights, GeneratorConfig config,
                    mlx::core::Dtype dtype);
  // The timbre's bias on the first hidden states.
  mlx::core::array StyleBias(const mlx::core::array &timbre) const;
  // One evaluated float32 waveform of lengths[row] * SamplesPerFrame() samples
  // per row of frames. Rows are generated together while their lengths sum to
  // at most max_group_frames; a longer row is generated alone. check runs
  // before each group and may throw.
  std::vector<mlx::core::array>
  Generate(const mlx::core::array &frames,
           const std::optional<mlx::core::array> &style_bias,
           const std::vector<int> &lengths, int max_group_frames,
           const std::function<void()> &check) const;

private:
  // A residual block's same-padded convolution under name, without its bias.
  mlx::core::array Convolve(const mlx::core::array &x, const std::string &name,
                            int kernel_size, int dilation) const;
  // Generate's waveforms of one group, not evaluated.
  std::vector<mlx::core::array>
  GenerateGroup(const mlx::core::array &frames,
                const std::optional<mlx::core::array> &style_bias,
                const std::vector<int> &lengths) const;

  GeneratorConfig config_;
  mlx::core::Dtype dtype_;
  // By kernel size.
  std::map<int, SpectralConvolution> spectral_convolutions_;
  omni_common::Checkpoint checkpoint_;
};

} // namespace gpt_sovits
