// SPDX-License-Identifier: Apache-2.0
// Fish Audio's DAC codec, which Drama 3 and S2-Pro share: 44.1 kHz audio to ten
// codebooks of codes per 2048-sample frame, and codes back to audio, whole or
// streamed frame by frame.
#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/layers.h"
#include "mlx/mlx.h"

namespace fish_dac {

inline constexpr int kSampleRate = 44100;
inline constexpr int kFrameSamples = 2048;

// A convolution's kernel with its weight norm folded, in MLX layout (a
// transposed convolution's as its stride-1 phases).
struct ConvolutionWeights {
  mlx::core::array kernel;
  std::optional<mlx::core::array> bias;
};

// The layers the decoder and the encoder are both built from, over the weights
// of one of them.
class CodecLayers {
protected:
  explicit CodecLayers(omni_common::WeightMap weights);

  static constexpr int kDecoderStrides[] = {8, 8, 4, 2};
  static constexpr int kResidualDilations[] = {1, 3, 9};
  static constexpr int kDownsampleCount = 2;
  static constexpr int kResidualCodebookCount = 9;
  static constexpr int kQuantizerWindow = 128;
  static constexpr const char *kPostModule = "quantizer.post_module";

  static std::string Index(const std::string &prefix, int index);
  // The checkpoint's weights but those under skipped_prefixes, each
  // convolution's as one MLX kernel.
  static omni_common::WeightMap
  LoadWeights(const std::filesystem::path &model_directory,
              std::span<const std::string_view> skipped_prefixes);
  static mlx::core::array Snake(const mlx::core::array &x,
                                const mlx::core::array &alpha);
  static mlx::core::array TransformerNorm(const mlx::core::array &x,
                                          const mlx::core::array &weight);
  // Conv1d on NCL input, as PyTorch lays it out.
  static mlx::core::array Convolve(const mlx::core::array &x,
                                   const ConvolutionWeights &weights,
                                   int stride, int dilation, int groups);
  static mlx::core::array ConvolveTransposed(const mlx::core::array &x,
                                             const ConvolutionWeights &weights,
                                             int stride);
  static mlx::core::array SliceTime(const mlx::core::array &x, int begin,
                                    int end);
  // The additive mask of queries [query_begin, total) over keys [0, total)
  // within window positions.
  static mlx::core::array WindowMask(int query_begin, int total, int window,
                                     mlx::core::Dtype dtype);

  // The layers of the transformer under prefix, as the checkpoint stores them.
  int LayerCount(const std::string &prefix) const;
  const ConvolutionWeights &Convolution(const std::string &prefix) const;
  // A whole-sequence causal convolution, NCL in and out.
  mlx::core::array CausalConvolve(const mlx::core::array &x,
                                  const std::string &prefix, int kernel_size,
                                  int stride, int dilation, int groups) const;
  mlx::core::array ResidualUnit(const mlx::core::array &x,
                                const std::string &prefix, int dilation) const;
  mlx::core::array ConvNeXtPointwise(const mlx::core::array &input,
                                     const mlx::core::array &convolved,
                                     const std::string &prefix) const;
  // A transformer layer over x [batch, time, dim], with keys and values
  // (before rotation) prepended from cache when given; returns the new
  // keys and values through cache.
  mlx::core::array TransformerLayer(
      const mlx::core::array &x, const std::string &prefix,
      const mlx::core::array &freqs_cis, const mlx::core::array &mask,
      std::optional<std::pair<mlx::core::array, mlx::core::array>> &cache)
      const;
  // The transformer under prefix over a whole sequence, NCL in and out.
  mlx::core::array Transformer(const mlx::core::array &x,
                               const std::string &prefix, int window) const;
  mlx::core::array DecodeCode(const mlx::core::array &codes,
                              const std::string &prefix) const;

  omni_common::Checkpoint checkpoint_;
  // Each convolution's weights by prefix, sharing checkpoint_'s arrays.
  std::unordered_map<std::string, ConvolutionWeights> convolutions_;
};

// The decoding half.
class AudioCodec : private CodecLayers {
public:
  explicit AudioCodec(const std::filesystem::path &model_directory);

  // Float32 samples [frames * kFrameSamples] of codes [codebooks, frames].
  mlx::core::array Decode(const mlx::core::array &codes) const;

private:
  friend class CodecStream;

  // The summed quantizer outputs [1, dim, frames] of codes [codebooks, frames],
  // in the decoder's dtype.
  mlx::core::array QuantizedFeatures(const mlx::core::array &codes) const;
};

// The encoding half. The first Encode loads its weights, about 0.8 GB, and
// they are freed with it, so a server holds them only while it encodes voices.
class AudioEncoder {
public:
  explicit AudioEncoder(std::filesystem::path model_directory);
  ~AudioEncoder();

  // Codes [codebooks, frames] int32 of mono samples at kSampleRate.
  mlx::core::array Encode(const std::vector<float> &samples);

private:
  class Layers;

  const std::filesystem::path model_directory_;
  std::unique_ptr<const Layers> layers_;
};

// Decodes codes into audio as they arrive; concatenating the audio of
// successive pushes matches decoding all codes at once.
class CodecStream {
public:
  explicit CodecStream(const AudioCodec &codec) : codec_(codec) {}
  // Audio [frames * kFrameSamples] of codes [codebooks, frames], lazy.
  mlx::core::array Push(const mlx::core::array &codes);

  // The native worker serializes MLX jobs; the idle-cache budget is
  // process-wide.
  std::vector<float>
  Decode(const std::vector<mlx::core::array> &codes, size_t begin, size_t end,
         bool limit_idle_cache, bool synchronize,
         const std::function<void(const char *, size_t, size_t)> &profile);

private:
  mlx::core::array CausalStep(const mlx::core::array &x,
                              const std::string &prefix, int kernel_size,
                              int dilation, int groups);
  mlx::core::array TransposedStep(const mlx::core::array &x,
                                  const std::string &prefix, int stride);
  mlx::core::array ResidualUnitStep(const mlx::core::array &x,
                                    const std::string &prefix, int dilation);
  mlx::core::array TransformerStep(const mlx::core::array &x,
                                   const std::string &prefix);

  const AudioCodec &codec_;
  // Each causal convolution's left context, by its prefix.
  std::map<std::string, mlx::core::array> left_contexts_;
  // Each transposed convolution's tail into the next frames.
  std::map<std::string, mlx::core::array> overlaps_;
  std::vector<std::optional<std::pair<mlx::core::array, mlx::core::array>>>
      transformer_caches_;
  int transformer_position_ = 0;
};

} // namespace fish_dac
