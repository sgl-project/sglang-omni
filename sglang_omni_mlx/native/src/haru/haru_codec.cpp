// SPDX-License-Identifier: Apache-2.0
#include "haru/haru_codec.h"

#include <mlx/fast.h>

namespace haru {

namespace mx = mlx::core;

namespace {

constexpr int kBlockKernel = 7;

// One thread computes the whole filter, so its rounding is a single pass.
const char kMixerSource[] = R"MSL(
    uint c = thread_position_in_grid.x;
    uint r = thread_position_in_grid.y;
    if (c >= C) return;
    if (r < T) {
        float acc = float(bias[c]);
        for (int k = 0; k < K; ++k) {
            int i = int(r) + k - (K - 1);
            float v = i < 0 ? float(state[(i + K - 1) * C + c]) : float(n[i * C + c]);
            acc += float(w[c * K + k]) * v;
        }
        out[r * C + c] = static_cast<OutT>(float(x[r * C + c]) + float(gamma[c]) * acc);
    } else {
        int src = int(r);
        new_state[(r - T) * C + c] = src < K - 1 ? state[src * C + c] : n[(src - (K - 1)) * C + c];
    }
)MSL";

mx::fast::CustomKernelFunction MixerKernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "haru_causal_depthwise_mixer", {"x", "n", "state", "w", "bias", "gamma"},
      {"out", "new_state"}, kMixerSource);
  return kernel;
}

mx::array SliceRows(const mx::array &x, int begin, int end) {
  return mx::slice(x, mx::Shape{begin, 0}, mx::Shape{end, x.shape(1)});
}

} // namespace

void PrepareCodecWeights(omni_common::WeightMap &weights) {
  std::vector<std::string> names;
  for (const auto &[name, weight] : weights) {
    if (name.starts_with("codec.") && name.ends_with(".weight") &&
        weight.ndim() == 3 && !name.starts_with("codec.decoder.up.")) {
      names.push_back(name);
    } else {
    }
  }
  for (const std::string &name : names) {
    const mx::array stored = weights.at(name); // [out, in, kernel]
    const int output_channels = stored.shape(0);
    if (name.ends_with(".conv.weight")) {
      // Keep the filter as [channel, kernel]; the residual gain stays separate.
      weights.insert_or_assign(name,
                               mx::reshape(mx::transpose(stored, {0, 2, 1}),
                                           {output_channels, stored.shape(2)}));
    } else {
      weights.insert_or_assign(
          name,
          mx::reshape(mx::transpose(stored, {0, 2, 1}),
                      {output_channels, stored.shape(2) * stored.shape(1)}));
    }
  }
}

VibeVoiceCodec::VibeVoiceCodec(const omni_common::Checkpoint &checkpoint,
                               const CodecConfig &config)
    : checkpoint_(checkpoint), config_(config) {
  const int stage_count = static_cast<int>(config.ratios.size());
  const int context = kBlockKernel - 1;
  const int widest = config.base_channels << stage_count;
  encoder_layers_.push_back({LayerKind::kConvolution, "codec.encoder.stem",
                             kBlockKernel, 1, context, 1});
  decoder_layers_.push_back({LayerKind::kConvolution, "codec.decoder.stem",
                             kBlockKernel, 1, context, config.latent_dim});
  for (int stage = 0; stage <= stage_count; ++stage) {
    const std::string index = std::to_string(stage);
    const int encoder_channels = config.base_channels << stage;
    const int decoder_channels = widest >> stage;
    if (stage > 0) {
      const std::string previous = std::to_string(stage - 1);
      const int encoder_stride = config.ratios[stage_count - stage];
      encoder_layers_.push_back({LayerKind::kConvolution,
                                 "codec.encoder.down." + previous,
                                 2 * encoder_stride, encoder_stride,
                                 encoder_stride, encoder_channels / 2});
      const int decoder_stride = config.ratios[stage - 1];
      decoder_layers_.push_back({LayerKind::kTransposedConvolution,
                                 "codec.decoder.up." + previous,
                                 2 * decoder_stride, decoder_stride,
                                 decoder_stride, decoder_channels});
    } else {
    }
    for (int block = 0; block < config.encoder_depths[stage]; ++block) {
      encoder_layers_.push_back(
          {LayerKind::kBlock,
           "codec.encoder.stages." + index + "." + std::to_string(block),
           kBlockKernel, 1, context, encoder_channels});
    }
    for (int block = 0; block < config.decoder_depths[stage]; ++block) {
      decoder_layers_.push_back(
          {LayerKind::kBlock,
           "codec.decoder.stages." + index + "." + std::to_string(block),
           kBlockKernel, 1, context, decoder_channels});
    }
  }
  encoder_layers_.push_back({LayerKind::kConvolution, "codec.encoder.head",
                             kBlockKernel, 1, context, widest});
  decoder_layers_.push_back({LayerKind::kConvolution, "codec.decoder.head",
                             kBlockKernel, 1, context, config.base_channels});
  encode_front_ = mx::compile([this](const std::vector<mx::array> &inputs) {
    return EncodeFrontGraph(inputs);
  });
  encode_back_ = mx::compile([this](const std::vector<mx::array> &inputs) {
    return EncodeBackGraph(inputs);
  });
  decode_ = mx::compile([this](const std::vector<mx::array> &inputs) {
    return DecodeGraph(inputs);
  });
}

VibeVoiceCodec::State
VibeVoiceCodec::InitState(const std::vector<Layer> &layers) const {
  State state;
  const mx::Dtype dtype =
      checkpoint_.Weight(layers.front().prefix + ".weight").dtype();
  for (const Layer &layer : layers) {
    state.push_back(mx::zeros({layer.state_rows, layer.state_columns}, dtype));
  }
  return state;
}

VibeVoiceCodec::State VibeVoiceCodec::InitEncoderState() const {
  return InitState(encoder_layers_);
}

VibeVoiceCodec::State VibeVoiceCodec::InitDecoderState() const {
  return InitState(decoder_layers_);
}

int VibeVoiceCodec::EncoderFrontLayerCount() const {
  return static_cast<int>(encoder_layers_.size()) - 2 -
         config_.encoder_depths.back();
}

int VibeVoiceCodec::EncoderFrontHopSamples() const {
  return config_.frame_samples() /
         encoder_layers_[EncoderFrontLayerCount()].stride;
}

VibeVoiceCodec::LayerOutput VibeVoiceCodec::Convolve(const mx::array &x,
                                                     const mx::array &state,
                                                     const Layer &layer) const {
  const int stride = layer.stride;
  const int input_channels = x.shape(1);
  const int remainder = x.shape(0) % stride;
  const mx::array input =
      remainder == 0 ? x
                     : mx::pad(x, std::vector<std::pair<int, int>>{
                                      {0, stride - remainder}, {0, 0}});
  const mx::array context = mx::concatenate({state, input}, 0);
  std::vector<mx::array> window_parts;
  if (stride == 1) {
    for (int tap = 0; tap < layer.kernel; ++tap) {
      window_parts.push_back(SliceRows(context, tap, tap + input.shape(0)));
    }
  } else {
    const int hops = context.shape(0) / stride;
    const mx::array hop_rows =
        mx::reshape(context, {hops, stride * input_channels});
    window_parts = {SliceRows(hop_rows, 0, hops - 1),
                    SliceRows(hop_rows, 1, hops)};
  }
  return {
      mx::addmm(checkpoint_.Weight(layer.prefix + ".bias"),
                mx::concatenate(window_parts, 1),
                mx::transpose(checkpoint_.Weight(layer.prefix + ".weight"))),
      SliceRows(context, context.shape(0) - layer.state_rows,
                context.shape(0))};
}

VibeVoiceCodec::LayerOutput
VibeVoiceCodec::ConvolveTransposed(const mx::array &x, const mx::array &state,
                                   const Layer &layer) const {
  const mx::array &stored =
      checkpoint_.Weight(layer.prefix + ".weight"); // [in, out, kernel]
  const int stride = layer.stride;
  const int output_channels = stored.shape(1);
  const int steps = x.shape(0);
  // [steps, out * kernel] -> [2, steps, stride, out]: each step's window as
  // the part it starts and the part that overlaps the next step.
  const mx::array windows = mx::transpose(
      mx::reshape(mx::matmul(x, mx::reshape(stored, {stored.shape(0), -1})),
                  {steps, output_channels, 2, stride}),
      {2, 0, 3, 1});
  const mx::array starts = mx::take(windows, 0, 0);
  const mx::array tails = mx::take(windows, 1, 0);
  const mx::array overlaps = mx::concatenate(
      {mx::expand_dims(state, 0),
       mx::slice(tails, mx::Shape{0, 0, 0},
                 mx::Shape{steps - 1, stride, output_channels})},
      0);
  return {mx::add(mx::reshape(mx::add(starts, overlaps), {-1, output_channels}),
                  checkpoint_.Weight(layer.prefix + ".bias")),
          mx::take(tails, steps - 1, 0)};
}

VibeVoiceCodec::LayerOutput VibeVoiceCodec::Block(const mx::array &x,
                                                  const mx::array &state,
                                                  const Layer &layer) const {
  const std::string &prefix = layer.prefix;
  const int steps = x.shape(0);
  const int channels = x.shape(1);
  const mx::array normed =
      checkpoint_.RmsNorm(x, prefix + ".norm", config_.norm_eps);
  mx::array mixed = mx::zeros({1}, mx::float32);
  mx::array next_state = mx::zeros({1}, mx::float32);
  if (mx::is_available(mx::Device(mx::Device::gpu))) {
    // Single-threaded mixer: one rounding pass for the filter.
    const std::vector<mx::array> outputs = MixerKernel()(
        {x, normed, state, checkpoint_.Weight(prefix + ".conv.weight"),
         checkpoint_.Weight(prefix + ".conv.bias"),
         checkpoint_.Weight(prefix + ".gamma")},
        {mx::Shape{steps, channels}, mx::Shape{layer.kernel - 1, channels}},
        {x.dtype(), state.dtype()},
        std::make_tuple(channels, steps + layer.kernel - 1, 1),
        std::make_tuple(std::min(channels, 256), 1, 1),
        {{"OutT", x.dtype()},
         {"T", steps},
         {"C", channels},
         {"K", layer.kernel}},
        std::nullopt, false, mx::default_stream(mx::default_device()));
    mixed = outputs.at(0);
    next_state = outputs.at(1);
  } else {
    const mx::array context = mx::concatenate({state, normed}, 0);
    const mx::array taps = mx::astype(context, mx::float32);
    const mx::array filter =
        mx::astype(checkpoint_.Weight(prefix + ".conv.weight"), mx::float32);
    mx::array accumulation = mx::broadcast_to(
        mx::reshape(
            mx::astype(checkpoint_.Weight(prefix + ".conv.bias"), mx::float32),
            {1, channels}),
        {steps, channels});
    for (int tap = 0; tap < layer.kernel; ++tap) {
      accumulation = mx::add(
          accumulation,
          mx::multiply(SliceRows(taps, tap, tap + steps),
                       mx::reshape(mx::take(filter, tap, 1), {1, channels})));
    }
    const mx::array gain =
        mx::astype(checkpoint_.Weight(prefix + ".gamma"), mx::float32);
    mixed = mx::astype(
        mx::add(mx::astype(x, mx::float32), mx::multiply(gain, accumulation)),
        x.dtype());
    next_state = SliceRows(context, steps, context.shape(0));
  }
  const mx::array feed_forward = checkpoint_.Linear(
      omni_common::Gelu(checkpoint_.Linear(
          checkpoint_.RmsNorm(mixed, prefix + ".ffn_norm", config_.norm_eps),
          prefix + ".fc1")),
      prefix + ".fc2");
  return {mx::add(mixed, mx::multiply(checkpoint_.Weight(prefix + ".ffn_gamma"),
                                      feed_forward)),
          next_state};
}

mx::array VibeVoiceCodec::Run(const std::vector<Layer> &layers, mx::array x,
                              State &state, bool cast_to_float32) const {
  for (size_t index = 0; index < layers.size(); ++index) {
    const Layer &layer = layers[index];
    const LayerOutput layer_output =
        layer.kind == LayerKind::kConvolution ? Convolve(x, state[index], layer)
        : layer.kind == LayerKind::kTransposedConvolution
            ? ConvolveTransposed(x, state[index], layer)
            : Block(x, state[index], layer);
    x = layer_output.output;
    state[index] = layer_output.next_state;
  }
  return cast_to_float32 ? mx::astype(x, mx::float32) : x;
}

mx::array VibeVoiceCodec::Encode(const mx::array &audio, State &state) const {
  return Run(encoder_layers_,
             mx::astype(mx::reshape(audio, {-1, 1}), state.front().dtype()),
             state);
}

mx::array VibeVoiceCodec::Decode(const mx::array &latents, State &state) const {
  std::vector<mx::array> inputs;
  inputs.reserve(state.size() + 1);
  inputs.push_back(latents);
  inputs.insert(inputs.end(), state.begin(), state.end());
  std::vector<mx::array> outputs = decode_(inputs);
  for (size_t index = 0; index < state.size(); ++index) {
    state[index] = std::move(outputs[index + 1]);
  }
  return std::move(outputs[0]);
}

std::vector<mx::array>
VibeVoiceCodec::EncodeFrontGraph(const std::vector<mx::array> &inputs) const {
  State state(inputs.begin() + 1, inputs.end());
  mx::array x = Run(
      std::vector<Layer>(encoder_layers_.begin(),
                         encoder_layers_.begin() + EncoderFrontLayerCount()),
      mx::astype(mx::reshape(inputs[0], {-1, 1}), state.front().dtype()), state,
      false);
  std::vector<mx::array> outputs;
  outputs.reserve(inputs.size());
  outputs.push_back(std::move(x));
  outputs.insert(outputs.end(), state.begin(), state.end());
  return outputs;
}

mx::array VibeVoiceCodec::EncodeFront(const mx::array &audio,
                                      State &state) const {
  std::vector<mx::array> inputs;
  inputs.reserve(state.size() + 1);
  inputs.push_back(audio);
  inputs.insert(inputs.end(), state.begin(), state.end());
  std::vector<mx::array> outputs = encode_front_(inputs);
  for (size_t index = 0; index < state.size(); ++index) {
    state[index] = std::move(outputs[index + 1]);
  }
  return std::move(outputs[0]);
}

mx::array VibeVoiceCodec::EncodeBack(const mx::array &front,
                                     State &state) const {
  std::vector<mx::array> inputs;
  inputs.reserve(state.size() + 1);
  inputs.push_back(front);
  inputs.insert(inputs.end(), state.begin(), state.end());
  std::vector<mx::array> outputs = encode_back_(inputs);
  for (size_t index = 0; index < state.size(); ++index) {
    state[index] = std::move(outputs[index + 1]);
  }
  return std::move(outputs[0]);
}

std::vector<mx::array>
VibeVoiceCodec::EncodeBackGraph(const std::vector<mx::array> &inputs) const {
  State state(inputs.begin() + 1, inputs.end());
  mx::array x =
      Run(std::vector<Layer>(encoder_layers_.begin() + EncoderFrontLayerCount(),
                             encoder_layers_.end()),
          inputs[0], state);
  std::vector<mx::array> outputs;
  outputs.reserve(inputs.size());
  outputs.push_back(std::move(x));
  outputs.insert(outputs.end(), state.begin(), state.end());
  return outputs;
}

std::vector<mx::array>
VibeVoiceCodec::DecodeGraph(const std::vector<mx::array> &inputs) const {
  State state(inputs.begin() + 1, inputs.end());
  mx::array x = mx::reshape(
      Run(decoder_layers_,
          mx::astype(mx::reshape(inputs[0], {-1, inputs[0].shape(-1)}),
                     state.front().dtype()),
          state),
      {-1});
  std::vector<mx::array> outputs;
  outputs.reserve(inputs.size());
  outputs.push_back(std::move(x));
  outputs.insert(outputs.end(), state.begin(), state.end());
  return outputs;
}

mx::array VibeVoiceCodec::Sample(const mx::array &mean,
                                 const mx::array &key) const {
  const auto keys = mx::random::split(key);
  const mx::array scale = mx::random::normal(mx::Shape{mean.shape(0), 1, 1},
                                             mx::float32, keys.first);
  const mx::array noise =
      mx::random::normal(mean.shape(), mx::float32, keys.second);
  // The VQ-style sample's noise scale (latent_std / 0.8).
  constexpr float kVqSampleScale = 0.8f;
  const float factor = config_.latent_std / kVqSampleScale;
  return mx::add(
      mx::astype(mean, mx::float32),
      mx::multiply(scale, mx::multiply(mx::array(factor, mx::float32), noise)));
}

} // namespace haru
