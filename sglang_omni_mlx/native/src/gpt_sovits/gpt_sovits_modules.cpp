// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_modules.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace gpt_sovits {

namespace mx = mlx::core;
using omni_common::SplitHeads;

namespace {

constexpr float kLayerNormEpsilon = 1e-5f;
// Relative-position attention learns an offset for the keys up to this many
// frames away.
constexpr int kRelativeWindow = 4;
constexpr int kFeedForwardPadding = 1;
constexpr int kTimbreFusionHeads = 4;

// The timbre encoder sees the bins below 11 kHz of 32 kHz audio.
constexpr int kStyleFrequencyBins = 704;
constexpr int kStylePadding = 2;
constexpr int kStyleHeads = 2;

constexpr int kWaveNetPadding = 2;

constexpr float kGeneratorSlope = 0.1f;
constexpr float kGeneratorFinalSlope = 0.01f;
constexpr int kGeneratorEdgePadding = 3;
// MLX's convolution kernels take channels in whole multiples of this; others
// unfold the input first.
constexpr int kConvolutionChannelMultiple = 16;
// Convolutions this narrow run faster computing two frames per step.
constexpr int kPairedFrameChannels = 16;
// Convolutions at least this wide over kernels at least this long run faster
// through their spectrum.
constexpr int kMinSpectralChannels = 96;
constexpr int kMinSpectralKernelSize = 7;

mx::array MergeHeads(const mx::array &x) {
  return mx::flatten(mx::transpose(x, {0, 2, 1, 3}), 2, 3);
}

// A frame mask as the attention scores' bias, [rows, 1, 1, frames]: zero for
// real frames and minus infinity for padding.
std::optional<mx::array> KeyBias(const std::optional<mx::array> &mask) {
  if (mask.has_value()) {
    return mx::expand_dims(mx::swapaxes(mx::log(mask.value()), 1, 2), 1);
  } else {
    return std::nullopt;
  }
}

// Self-attention with a learned key and value for each offset in the window.
mx::array RelativeAttention(const omni_common::Checkpoint &checkpoint,
                            const std::string &prefix, const mx::array &x,
                            int head_count,
                            const std::optional<mx::array> &key_bias) {
  const int frames = x.shape(1);
  const mx::array queries = SplitHeads(
      PointwiseConvolution(checkpoint, x, prefix + ".conv_q"), head_count);
  const mx::array keys = SplitHeads(
      PointwiseConvolution(checkpoint, x, prefix + ".conv_k"), head_count);
  const mx::array values = SplitHeads(
      PointwiseConvolution(checkpoint, x, prefix + ".conv_v"), head_count);
  const float scale = 1.0f / std::sqrt(static_cast<float>(queries.shape(-1)));

  mx::array offset_scores = mx::matmul(
      queries,
      mx::transpose(mx::squeeze(checkpoint.Weight(prefix + ".emb_rel_k"), 0)));
  const int padding = frames - 1 - kRelativeWindow;
  if (padding >= 0) {
    offset_scores =
        mx::pad(offset_scores, {{0, 0}, {0, 0}, {0, 0}, {padding, padding}});
  } else {
    offset_scores = mx::slice(offset_scores, {0, 0, 0, -padding},
                              {offset_scores.shape(0), head_count, frames,
                               2 * kRelativeWindow + 1 + padding});
  }
  mx::array scores =
      mx::addmm(omni_common::RelativeShift(offset_scores, frames), queries,
                mx::swapaxes(keys, -1, -2), scale, scale);
  if (key_bias.has_value()) {
    scores = mx::add(scores, key_bias.value());
  } else {
  }
  const mx::array weights = mx::softmax(scores, -1);

  // Query i reads only the diagonal band of weights from i - window to
  // i + window.
  const int64_t padded_frames = frames + 2 * kRelativeWindow;
  const mx::array band = mx::as_strided(
      mx::pad(weights,
              {{0, 0}, {0, 0}, {0, 0}, {kRelativeWindow, kRelativeWindow}}),
      {x.shape(0), head_count, frames, 2 * kRelativeWindow + 1},
      {head_count * frames * padded_frames, frames * padded_frames,
       padded_frames + 1, 1},
      0);
  const mx::array offset_values = mx::matmul(
      band, mx::squeeze(checkpoint.Weight(prefix + ".emb_rel_v"), 0));
  return PointwiseConvolution(
      checkpoint, MergeHeads(mx::addmm(offset_values, weights, values)),
      prefix + ".conv_o");
}

mx::array ChannelLayerNorm(const omni_common::Checkpoint &checkpoint,
                           const mx::array &x, const std::string &prefix) {
  return mx::fast::layer_norm(x, checkpoint.Weight(prefix + ".gamma"),
                              checkpoint.Weight(prefix + ".beta"),
                              kLayerNormEpsilon);
}

mx::array RelativeTransformer(const omni_common::Checkpoint &checkpoint,
                              const std::string &prefix, mx::array x,
                              int layer_count, int head_count,
                              const std::optional<mx::array> &mask) {
  const std::optional<mx::array> key_bias = KeyBias(mask);
  const auto masked = [&](const mx::array &hidden) {
    return mask.has_value() ? mx::multiply(hidden, mask.value()) : hidden;
  };
  for (int layer = 0; layer < layer_count; ++layer) {
    const std::string index = "." + std::to_string(layer);
    x = ChannelLayerNorm(
        checkpoint,
        mx::add(x,
                RelativeAttention(checkpoint, prefix + ".attn_layers" + index,
                                  x, head_count, key_bias)),
        prefix + ".norm_layers_1" + index);
    const std::string feed_forward = prefix + ".ffn_layers" + index;
    const mx::array expanded =
        mx::maximum(checkpoint.Conv1d(masked(x), feed_forward + ".conv_1", 1,
                                      kFeedForwardPadding),
                    omni_common::Scalar(0.0f, x));
    x = ChannelLayerNorm(
        checkpoint,
        mx::add(x, checkpoint.Conv1d(masked(expanded), feed_forward + ".conv_2",
                                     1, kFeedForwardPadding)),
        prefix + ".norm_layers_2" + index);
  }
  return x;
}

// Rows of ids as one [rows, longest] array, short rows padded with id zero.
mx::array PadIds(const std::vector<std::vector<int>> &rows) {
  size_t longest = 0;
  for (const std::vector<int> &row : rows) {
    longest = std::max(longest, row.size());
  }
  std::vector<int> ids(rows.size() * longest, 0);
  for (size_t row = 0; row < rows.size(); ++row) {
    std::copy(rows[row].begin(), rows[row].end(),
              ids.begin() + static_cast<std::ptrdiff_t>(row * longest));
  }
  return mx::array(ids.data(),
                   {static_cast<int>(rows.size()), static_cast<int>(longest)});
}

std::vector<int> RowLengths(const std::vector<std::vector<int>> &rows,
                            int frames_per_id) {
  std::vector<int> lengths;
  lengths.reserve(rows.size());
  for (const std::vector<int> &row : rows) {
    lengths.push_back(static_cast<int>(row.size()) * frames_per_id);
  }
  return lengths;
}

// Linear interpolation of each row's lengths[row] frames to its own
// output_lengths[row], whose rounding sets the row's grid.
mx::array Interpolate(const mx::array &x, const std::vector<int> &lengths,
                      const std::vector<int> &output_lengths) {
  const int rows = x.shape(0), frames = x.shape(1);
  const int longest =
      *std::max_element(output_lengths.begin(), output_lengths.end());
  std::vector<int> lower(static_cast<size_t>(rows) * longest);
  std::vector<int> upper(lower.size());
  std::vector<float> fraction(lower.size());
  for (int row = 0; row < rows; ++row) {
    const double step = static_cast<double>(lengths[row]) / output_lengths[row];
    for (int frame = 0; frame < longest; ++frame) {
      const double position =
          std::clamp((frame + 0.5) * step - 0.5, 0.0, lengths[row] - 1.0);
      const int before = static_cast<int>(position);
      const size_t index = static_cast<size_t>(row) * longest + frame;
      lower[index] = row * frames + before;
      upper[index] = row * frames + std::min(before + 1, lengths[row] - 1);
      fraction[index] = static_cast<float>(position - before);
    }
  }
  const mx::array flat = mx::flatten(x, 0, 1);
  const mx::Shape grid = {rows, longest};
  const mx::array before = mx::take(flat, mx::array(lower.data(), grid), 0);
  const mx::array after = mx::take(flat, mx::array(upper.data(), grid), 0);
  return mx::add(before,
                 mx::multiply(mx::subtract(after, before),
                              mx::array(fraction.data(), {rows, longest, 1})));
}

// tanh(values + bias) * sigmoid(gates + bias) of inputs {values, gates,
// value_bias, gate_bias}.
std::vector<mx::array> GateGraph(const std::vector<mx::array> &inputs) {
  return {mx::multiply(mx::tanh(mx::add(inputs[0], inputs[2])),
                       mx::sigmoid(mx::add(inputs[1], inputs[3])))};
}

// The generator's elementwise steps between convolutions. Each adds the
// convolution's bias, zeroes the frames outside mask and activates in one
// kernel; a full-rate pass over memory costs about as much as a small
// convolution.

// {convolved, bias, mask} to the next convolution's input.
std::vector<mx::array> ActivateGraph(const std::vector<mx::array> &inputs) {
  return {omni_common::LeakyRelu(
      mx::multiply(mx::add(inputs[0], inputs[1]), inputs[2]), kGeneratorSlope)};
}

// {upsampled, bias, mask} to the hidden states and the next convolution's
// input.
std::vector<mx::array> UpsampledGraph(const std::vector<mx::array> &inputs) {
  const mx::array hidden =
      mx::multiply(mx::add(inputs[0], inputs[1]), inputs[2]);
  return {hidden, omni_common::LeakyRelu(hidden, kGeneratorSlope)};
}

// {hidden, convolved, bias, mask} to the same after a residual update.
std::vector<mx::array> ResidualGraph(const std::vector<mx::array> &inputs) {
  const mx::array hidden = mx::add(
      inputs[0], mx::multiply(mx::add(inputs[1], inputs[2]), inputs[3]));
  return {hidden, omni_common::LeakyRelu(hidden, kGeneratorSlope)};
}

// {bias, mask, hidden and convolved of every block} to the activated mean of
// the blocks' last residual updates; bias is the sum of their biases.
template <bool kIsLastStage>
std::vector<mx::array> BlockMeanGraph(const std::vector<mx::array> &inputs) {
  mx::array sum = inputs[2];
  for (size_t index = 3; index < inputs.size(); ++index) {
    sum = mx::add(sum, inputs[index]);
  }
  const float blocks = static_cast<float>((inputs.size() - 2) / 2);
  const mx::array mean =
      mx::multiply(mx::multiply(mx::add(sum, inputs[0]), inputs[1]),
                   omni_common::Scalar(1.0f / blocks, sum));
  return {omni_common::LeakyRelu(mean, kIsLastStage ? kGeneratorFinalSlope
                                                    : kGeneratorSlope)};
}

// {convolved, bias, mask} to float32 samples.
std::vector<mx::array> SampleGraph(const std::vector<mx::array> &inputs) {
  return {mx::astype(
      mx::multiply(mx::tanh(mx::add(inputs[0], inputs[1])), inputs[2]),
      mx::float32)};
}

int ConvolutionChannels(int channels) {
  return channels <= kConvolutionChannelMultiple
             ? channels
             : (channels + kConvolutionChannelMultiple - 1) /
                   kConvolutionChannelMultiple * kConvolutionChannelMultiple;
}

// The generator's convolutions over latent frames, before the first upsampling
// multiplies their rate. They cost about a hundredth of the whole, and
// float16 here would take 3 to 10 dB off the waveform's accuracy.
bool IsLatentRateWeight(const std::string &name) {
  return name.starts_with("conv_pre.") || name.starts_with("cond.") ||
         name == "ups.0.weight";
}

bool UsesSpectrum(int channels, int kernel_size) {
  return channels >= kMinSpectralChannels &&
         kernel_size >= kMinSpectralKernelSize;
}

std::map<int, SpectralConvolution>
SpectralConvolutions(const GeneratorConfig &config, mx::Dtype dtype) {
  std::map<int, SpectralConvolution> convolutions;
  for (const int kernel_size : config.resblock_kernel_sizes) {
    if (kernel_size >= kMinSpectralKernelSize) {
      convolutions.try_emplace(kernel_size, kernel_size, dtype);
    } else {
    }
  }
  return convolutions;
}

// The checkpoint's name of a residual block's dilated convolution, or of the
// one after it.
std::string ResidualConvolution(const GeneratorConfig &config, size_t stage,
                                size_t block, size_t pair, bool is_dilated) {
  return "resblocks." +
         std::to_string(stage * config.resblock_kernel_sizes.size() + block) +
         (is_dilated ? ".convs1." : ".convs2.") + std::to_string(pair);
}

// Generator weights in MLX's layout and their dtypes: transposed convolutions
// as their phases, narrow stages widened with zero channels to a width MLX
// convolves without unfolding, the widest convolutions as their spectra, and
// the narrowest ones computing two frames per step.
omni_common::WeightMap GeneratorWeights(
    omni_common::WeightMap weights, const GeneratorConfig &config,
    const std::map<int, SpectralConvolution> &spectral_convolutions,
    mx::Dtype dtype) {
  weights = MlxConvolutionLayout(std::move(weights), {"ups."});
  for (auto &[name, weight] : weights) {
    const auto widening = [&](int axis) {
      const int channels = weight.shape(axis);
      return std::pair<int, int>(0, ConvolutionChannels(channels) - channels);
    };
    if (name.starts_with("conv_post.")) {
      weight = weight.ndim() == 3
                   ? mx::pad(weight, {{0, 0}, {0, 0}, widening(2)})
                   : weight;
    } else if (weight.ndim() == 1) {
      weight = mx::pad(weight, {widening(0)});
    } else if (name == "conv_pre.weight" || name == "cond.weight") {
      weight = mx::pad(weight, {widening(0), {0, 0}, {0, 0}});
    } else {
      weight = mx::pad(weight, {widening(0), {0, 0}, widening(2)});
    }
    weight = mx::astype(weight, IsLatentRateWeight(name) ? mx::float32 : dtype);
  }
  for (size_t stage = 0; stage < config.upsample_rates.size(); ++stage) {
    const std::string name = "ups." + std::to_string(stage) + ".weight";
    const auto found = weights.find(name);
    if (found == weights.end() ||
        found->second.shape(1) != config.upsample_kernel_sizes[stage]) {
      throw std::runtime_error("waveform generator has no " + name +
                               " of the configured kernel size");
    } else {
      found->second = mx::contiguous(omni_common::TransposedConvolutionPhases(
          found->second, config.upsample_rates[stage]));
    }
  }
  for (size_t stage = 0; stage < config.upsample_rates.size(); ++stage) {
    for (size_t block = 0; block < config.resblock_dilation_sizes.size();
         ++block) {
      const std::vector<int> &dilations = config.resblock_dilation_sizes[block];
      for (size_t pair = 0; pair < dilations.size(); ++pair) {
        for (const bool is_dilated : {true, false}) {
          const auto found = weights.find(
              ResidualConvolution(config, stage, block, pair, is_dilated) +
              ".weight");
          if (found == weights.end()) {
          } else if (UsesSpectrum(found->second.shape(0),
                                  found->second.shape(1))) {
            // Evaluated here, so only one weight at a time is held twice.
            found->second = spectral_convolutions.at(found->second.shape(1))
                                .TransformWeight(found->second);
            mx::eval(found->second);
          } else if (found->second.shape(0) <= kPairedFrameChannels &&
                     (!is_dilated || dilations[pair] == 1)) {
            found->second = mx::contiguous(mx::concatenate(
                {mx::pad(found->second, {{0, 0}, {0, 1}, {0, 0}}),
                 mx::pad(found->second, {{0, 0}, {1, 0}, {0, 0}})},
                0));
          } else {
          }
        }
      }
    }
  }
  return weights;
}

// Frames the generator's widest convolution reaches to either side, at the
// rate of its input.
int RowGap(const GeneratorConfig &config) {
  int reach = 0;
  for (size_t block = 0; block < config.resblock_kernel_sizes.size(); ++block) {
    const std::vector<int> &dilations = config.resblock_dilation_sizes[block];
    reach = std::max(reach,
                     config.resblock_kernel_sizes[block] / 2 *
                         *std::max_element(dilations.begin(), dilations.end()));
  }
  const int first_rate = config.upsample_rates.front();
  return std::max(kGeneratorEdgePadding, (reach + first_rate - 1) / first_rate);
}

// Rows laid end to end as one, with a gap of zero frames
// between them no convolution reaches across, so padding costs nothing.
struct PackedRows {
  std::vector<int> starts;
  // For every packed frame, its index in the flattened [rows * frames] input,
  // and one, or zero in a gap.
  std::vector<int> frame_indices;
  std::vector<float> mask;
};

PackedRows PackRows(const std::vector<int> &lengths, int frames, int gap) {
  PackedRows packed;
  for (size_t row = 0; row < lengths.size(); ++row) {
    const int row_index = static_cast<int>(row);
    const int spacing = row + 1 < lengths.size() ? gap : 0;
    packed.starts.push_back(static_cast<int>(packed.mask.size()));
    for (int frame = 0; frame < lengths[row] + spacing; ++frame) {
      packed.frame_indices.push_back(row_index * frames +
                                     std::min(frame, lengths[row] - 1));
      packed.mask.push_back(frame < lengths[row] ? 1.0f : 0.0f);
    }
  }
  return packed;
}

mx::array IndexArray(const std::vector<int> &indices) {
  return mx::array(indices.data(), {static_cast<int>(indices.size())});
}

} // namespace

std::optional<mx::array> FrameMask(const std::vector<int> &lengths, int frames,
                                   mx::Dtype dtype) {
  if (std::all_of(lengths.begin(), lengths.end(),
                  [&](int length) { return length == frames; })) {
    return std::nullopt;
  } else {
    const int rows = static_cast<int>(lengths.size());
    return mx::expand_dims(
        mx::astype(mx::less(mx::arange(frames, mx::int32),
                            mx::array(lengths.data(), {rows, 1})),
                   dtype),
        -1);
  }
}

std::vector<int> SpeedAdjustedLengths(const std::vector<int> &lengths,
                                      float speed) {
  if (speed == 1.0f) {
    return lengths;
  } else {
    std::vector<int> adjusted;
    adjusted.reserve(lengths.size());
    for (const int length : lengths) {
      adjusted.push_back(static_cast<int>(length / speed) + 1);
    }
    return adjusted;
  }
}

mx::array SampleNoise(const std::vector<uint64_t> &seeds,
                      const std::vector<int> &lengths, int channels, int draw) {
  const int longest = *std::max_element(lengths.begin(), lengths.end());
  std::vector<mx::array> rows;
  rows.reserve(seeds.size());
  for (size_t row = 0; row < seeds.size(); ++row) {
    mx::array key = mx::random::key(seeds[row]);
    for (int skipped = 0; skipped < draw; ++skipped) {
      key = mx::random::split(key).first;
    }
    const mx::array noise = mx::random::normal(
        {lengths[row], channels}, mx::float32, mx::random::split(key).second);
    rows.push_back(mx::pad(noise, {{0, longest - lengths[row]}, {0, 0}}));
  }
  return mx::stack(rows);
}

mx::array PointwiseConvolution(const omni_common::Checkpoint &checkpoint,
                               const mx::array &x, const std::string &prefix) {
  return mx::addmm(
      checkpoint.Weight(prefix + ".bias"), x,
      mx::transpose(mx::squeeze(checkpoint.Weight(prefix + ".weight"), 1)));
}

mx::array EncodeTimbre(const omni_common::Checkpoint &checkpoint,
                       const mx::array &spectrogram) {
  mx::array x = mx::slice(
      spectrogram, {0, 0, 0},
      {spectrogram.shape(0), spectrogram.shape(1), kStyleFrequencyBins});
  for (const char *layer : {"ref_enc.spectral.0.fc", "ref_enc.spectral.3.fc"}) {
    x = omni_common::Mish(checkpoint.Linear(x, layer));
  }
  for (const char *layer :
       {"ref_enc.temporal.0.conv1.conv", "ref_enc.temporal.1.conv1.conv"}) {
    const std::vector<mx::array> halves =
        mx::split(checkpoint.Conv1d(x, layer, 1, kStylePadding), 2, -1);
    x = mx::add(x, mx::multiply(halves[0], mx::sigmoid(halves[1])));
  }
  const auto project = [&](const char *name) {
    return SplitHeads(
        checkpoint.Linear(x, std::string("ref_enc.slf_attn.") + name),
        kStyleHeads);
  };
  // The scores are scaled by the model's width, not the head's, as trained.
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      project("w_qs"), project("w_ks"), project("w_vs"),
      1.0f / std::sqrt(static_cast<float>(x.shape(-1))));
  x = mx::add(checkpoint.Linear(MergeHeads(attended), "ref_enc.slf_attn.fc"),
              x);
  return checkpoint.Linear(mx::mean(x, 1, true), "ref_enc.fc.fc");
}

ContentEncoder::ContentEncoder(const omni_common::Checkpoint &checkpoint,
                               const SoVITSConfig &config)
    : checkpoint_(checkpoint), head_count_(config.head_count),
      layer_count_(config.layer_count),
      projected_codebook_(PointwiseConvolution(
          checkpoint,
          checkpoint.Weight("quantizer.vq.layers.0._codebook.embed"),
          "enc_p.ssl_proj")) {
  mx::async_eval(projected_codebook_);
}

mx::array
ContentEncoder::Encode(const std::vector<std::vector<int>> &semantic_ids,
                       const std::vector<std::vector<int>> &phone_ids,
                       const mx::array &timbre, float speed) const {
  const std::vector<int> content_lengths =
      RowLengths(semantic_ids, kSemanticFrameStride);
  const mx::array content =
      mx::repeat(mx::take(projected_codebook_, PadIds(semantic_ids), 0),
                 kSemanticFrameStride, 1);
  const mx::array phones =
      checkpoint_.Embed(PadIds(phone_ids), "enc_p.text_embedding");
  const std::optional<mx::array> content_mask =
      FrameMask(content_lengths, content.shape(1), content.dtype());
  const std::optional<mx::array> phone_mask =
      FrameMask(RowLengths(phone_ids, 1), phones.shape(1), phones.dtype());

  const mx::array encoded_content = PointwiseConvolution(
      checkpoint_,
      RelativeTransformer(checkpoint_, "enc_p.encoder_ssl", content,
                          layer_count_ / 2, head_count_, content_mask),
      "enc_p.mrte.c_pre");
  const mx::array encoded_phones = PointwiseConvolution(
      checkpoint_,
      RelativeTransformer(checkpoint_, "enc_p.encoder_text", phones,
                          layer_count_, head_count_, phone_mask),
      "enc_p.mrte.text_pre");

  const auto project = [&](const mx::array &x, const char *name) {
    return SplitHeads(
        PointwiseConvolution(checkpoint_, x,
                             std::string("enc_p.mrte.cross_attention.") + name),
        kTimbreFusionHeads);
  };
  const mx::array queries = project(encoded_content, "conv_q");
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      queries, project(encoded_phones, "conv_k"),
      project(encoded_phones, "conv_v"),
      1.0f / std::sqrt(static_cast<float>(queries.shape(-1))), -1, "",
      KeyBias(phone_mask));
  const mx::array fused =
      mx::add(mx::add(PointwiseConvolution(checkpoint_, MergeHeads(attended),
                                           "enc_p.mrte.cross_attention.conv_o"),
                      encoded_content),
              timbre);
  const mx::array hidden = RelativeTransformer(
      checkpoint_, "enc_p.encoder2",
      PointwiseConvolution(checkpoint_, fused, "enc_p.mrte.c_post"),
      layer_count_ / 2, head_count_, content_mask);
  if (speed == 1.0f) {
    return hidden;
  } else {
    return Interpolate(hidden, content_lengths,
                       SpeedAdjustedLengths(content_lengths, speed));
  }
}

WaveNet::WaveNet(const omni_common::Checkpoint &checkpoint, std::string prefix,
                 int hidden_channels, int layer_count)
    : checkpoint_(checkpoint), prefix_(std::move(prefix)),
      hidden_channels_(hidden_channels), layer_count_(layer_count) {}

mx::array WaveNet::Condition(const mx::array &timbre) const {
  std::vector<mx::array> biases;
  biases.reserve(layer_count_);
  for (int layer = 0; layer < layer_count_; ++layer) {
    biases.push_back(checkpoint_.Weight(prefix_ + ".in_layers." +
                                        std::to_string(layer) + ".bias"));
  }
  return mx::add(
      PointwiseConvolution(checkpoint_, timbre, prefix_ + ".cond_layer"),
      mx::concatenate(biases));
}

mx::array WaveNet::Forward(const mx::array &x, const mx::array &condition,
                           const std::optional<mx::array> &mask) const {
  static const auto gate = mx::compile(GateGraph, true);
  const std::vector<mx::array> biases =
      mx::split(condition, 2 * layer_count_, -1);
  mx::array hidden = x;
  std::optional<mx::array> output;
  for (int layer = 0; layer < layer_count_; ++layer) {
    const std::string index = "." + std::to_string(layer);
    const std::vector<mx::array> halves = mx::split(
        mx::conv1d(
            mask.has_value() ? mx::multiply(hidden, mask.value()) : hidden,
            checkpoint_.Weight(prefix_ + ".in_layers" + index + ".weight"), 1,
            kWaveNetPadding),
        2, -1);
    const mx::array update =
        PointwiseConvolution(checkpoint_,
                             gate({halves[0], halves[1], biases[2 * layer],
                                   biases[2 * layer + 1]})[0],
                             prefix_ + ".res_skip_layers" + index);
    const bool is_last = layer + 1 == layer_count_;
    const mx::array skip =
        is_last ? update
                : mx::slice(update, {0, 0, hidden_channels_}, update.shape());
    output = output.has_value() ? mx::add(output.value(), skip) : skip;
    if (is_last) {
    } else {
      hidden = mx::add(hidden, mx::slice(update, {0, 0, 0},
                                         {update.shape(0), update.shape(1),
                                          hidden_channels_}));
    }
  }
  return output.value();
}

WaveformGenerator::WaveformGenerator(omni_common::WeightMap weights,
                                     GeneratorConfig config, mx::Dtype dtype)
    : config_(std::move(config)), dtype_(dtype),
      spectral_convolutions_(SpectralConvolutions(config_, dtype)),
      checkpoint_(GeneratorWeights(std::move(weights), config_,
                                   spectral_convolutions_, dtype),
                  nlohmann::json::object()) {}

mx::array WaveformGenerator::Convolve(const mx::array &x,
                                      const std::string &name, int kernel_size,
                                      int dilation) const {
  const mx::array &weight = checkpoint_.Weight(name + ".weight");
  if (UsesSpectrum(x.shape(2), kernel_size)) {
    return spectral_convolutions_.at(kernel_size).Convolve(x, weight, dilation);
  } else {
    // The weight [steps * channels, kernel, channels] computes steps output
    // frames per stride.
    const int steps = weight.shape(0) / weight.shape(2);
    const mx::array y =
        mx::conv1d(x, weight, steps, kernel_size / 2 * dilation, dilation);
    return steps == 1 ? y : mx::reshape(y, x.shape());
  }
}

mx::array WaveformGenerator::StyleBias(const mx::array &timbre) const {
  return PointwiseConvolution(checkpoint_, timbre, "cond");
}

std::vector<mx::array> WaveformGenerator::Generate(
    const mx::array &frames, const std::optional<mx::array> &style_bias,
    const std::vector<int> &lengths, int max_group_frames,
    const std::function<void()> &check) const {
  std::vector<mx::array> waveforms;
  for (auto first = lengths.begin(); first != lengths.end();) {
    check();
    auto last = first;
    int group_frames = 0;
    do {
      group_frames += *last;
      ++last;
    } while (last != lengths.end() && group_frames + *last <= max_group_frames);
    const std::vector<mx::array> group = GenerateGroup(
        mx::slice(frames, {static_cast<int>(first - lengths.begin()), 0, 0},
                  {static_cast<int>(last - lengths.begin()),
                   *std::max_element(first, last), frames.shape(2)}),
        style_bias, {first, last});
    mx::eval(group);
    waveforms.insert(waveforms.end(), group.begin(), group.end());
    first = last;
  }
  return waveforms;
}

std::vector<mx::array>
WaveformGenerator::GenerateGroup(const mx::array &frames,
                                 const std::optional<mx::array> &style_bias,
                                 const std::vector<int> &lengths) const {
  static const auto activate = mx::compile(ActivateGraph, true);
  static const auto enter_stage = mx::compile(UpsampledGraph, true);
  static const auto update_residual = mx::compile(ResidualGraph, true);
  static const auto leave_stage = mx::compile(BlockMeanGraph<false>, true);
  static const auto leave_last_stage = mx::compile(BlockMeanGraph<true>, true);
  static const auto to_samples = mx::compile(SampleGraph, true);

  const int rows = frames.shape(0), longest = frames.shape(1);
  mx::array x = frames;
  mx::array bias = checkpoint_.Weight("conv_pre.bias");
  if (style_bias.has_value()) {
    bias = mx::add(bias, style_bias.value());
  } else {
  }
  mx::array mask = mx::array(1.0f);
  std::vector<int> starts = {0};
  // Rows of one length too: the spectral convolutions take a single row.
  const bool is_packed = rows > 1;
  if (is_packed) {
    const PackedRows packed = PackRows(lengths, longest, RowGap(config_));
    starts = packed.starts;
    mask = mx::array(packed.mask.data(),
                     {1, static_cast<int>(packed.mask.size()), 1});
    x = mx::multiply(
        mx::expand_dims(
            mx::take(mx::flatten(x, 0, 1), IndexArray(packed.frame_indices), 0),
            0),
        mask);
  } else {
  }

  mx::array activated =
      activate({mx::conv1d(x, checkpoint_.Weight("conv_pre.weight"), 1,
                           kGeneratorEdgePadding),
                bias, mask})[0];
  mask = mx::astype(mask, dtype_);
  const size_t stage_count = config_.upsample_rates.size();
  const size_t block_count = config_.resblock_kernel_sizes.size();
  for (size_t stage = 0; stage < stage_count; ++stage) {
    const std::string upsample = "ups." + std::to_string(stage);
    const int rate = config_.upsample_rates[stage];
    const int kernel_size = config_.upsample_kernel_sizes[stage];
    if (is_packed) {
      mask = mx::repeat(mask, rate, 1);
    } else {
    }
    const std::vector<mx::array> upsampled = enter_stage(
        {mx::astype(omni_common::ConvolveTransposed(
                        activated, checkpoint_.Weight(upsample + ".weight"),
                        rate, kernel_size, (kernel_size - rate) / 2),
                    dtype_),
         checkpoint_.Weight(upsample + ".bias"), mask});

    std::vector<mx::array> block_outputs;
    std::optional<mx::array> last_biases;
    for (size_t block = 0; block < block_count; ++block) {
      const int kernel_size = config_.resblock_kernel_sizes[block];
      const std::vector<int> &dilations =
          config_.resblock_dilation_sizes[block];
      std::vector<mx::array> hidden = upsampled;
      for (size_t pair = 0; pair < dilations.size(); ++pair) {
        const std::string dilated =
            ResidualConvolution(config_, stage, block, pair, true);
        const std::string plain =
            ResidualConvolution(config_, stage, block, pair, false);
        const mx::array activated_update = activate(
            {Convolve(hidden[1], dilated, kernel_size, dilations[pair]),
             checkpoint_.Weight(dilated + ".bias"), mask})[0];
        const mx::array update =
            Convolve(activated_update, plain, kernel_size, 1);
        const mx::array &update_bias = checkpoint_.Weight(plain + ".bias");
        if (pair + 1 < dilations.size()) {
          hidden = update_residual({hidden[0], update, update_bias, mask});
        } else {
          block_outputs.push_back(hidden[0]);
          block_outputs.push_back(update);
          last_biases = last_biases.has_value()
                            ? mx::add(last_biases.value(), update_bias)
                            : update_bias;
        }
      }
    }
    std::vector<mx::array> stage_outputs = {last_biases.value(), mask};
    stage_outputs.insert(stage_outputs.end(), block_outputs.begin(),
                         block_outputs.end());
    activated = (stage + 1 < stage_count ? leave_stage
                                         : leave_last_stage)(stage_outputs)[0];
  }

  const mx::array samples = mx::flatten(to_samples(
      {mx::conv1d(activated, checkpoint_.Weight("conv_post.weight"), 1,
                  kGeneratorEdgePadding),
       checkpoint_.Has("conv_post.bias") ? checkpoint_.Weight("conv_post.bias")
                                         : omni_common::Scalar(0.0f, dtype_),
       mask})[0]);
  const int samples_per_frame = config_.SamplesPerFrame();
  std::vector<mx::array> waveforms;
  for (int row = 0; row < rows; ++row) {
    waveforms.push_back(
        mx::slice(samples, {starts[row] * samples_per_frame},
                  {(starts[row] + lengths[row]) * samples_per_frame}));
  }
  return waveforms;
}

} // namespace gpt_sovits
