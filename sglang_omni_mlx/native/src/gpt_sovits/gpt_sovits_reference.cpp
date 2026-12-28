// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/nemo_features.h"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

constexpr double kMinReferenceSeconds = 3.0;
constexpr double kMaxReferenceSeconds = 10.0;
constexpr int kHubertSampleRate = 16000;
constexpr int kSpeakerSampleRate = 16000;
// Note (XXXXRT666): 10 ms at HuBERT's rate; a longer silent tail can make the
// text-to-semantic model stop before it speaks.
constexpr int kHubertTrailingSilenceSamples = 160;

// HuBERT's input filter: a Kaiser-windowed sinc, sharper than the Hann one.
constexpr int kHubertZeroCrossings = 64;
constexpr double kHubertRolloff = 0.9475937167399596;
constexpr double kKaiserBeta = 14.769656459379492;

constexpr std::array<int, 7> kHubertConvolutionStrides{5, 2, 2, 2, 2, 2, 2};
constexpr int kHubertLayerCount = 12;
constexpr int kHubertHeadCount = 12;
constexpr int kHubertPositionGroups = 16;
constexpr float kHubertNormEps = 1e-5f;
constexpr float kInverseSqrt2 = 0.70710678118654752f;

// HuBERT's 50 Hz features become 25 Hz semantic ids.
constexpr int kSemanticStride = 2;
constexpr float kMagnitudeEpsilon = 1e-8f;

constexpr int kMelFilterLength = 1280;
constexpr int kMelHopLength = 320;
constexpr float kMelFloor = 1e-5f;

// Samples at HuBERT's rate, [1, samples].
mx::array ResampleForHubert(const std::vector<float> &samples,
                            int sample_rate) {
  const int sample_count = static_cast<int>(samples.size());
  const mx::array audio(samples.data(), {1, sample_count, 1}, mx::float32);
  if (sample_rate == kHubertSampleRate) {
    return mx::squeeze(audio, 2);
  } else {
  }
  const int divisor = std::gcd(sample_rate, kHubertSampleRate);
  const int from = sample_rate / divisor;
  const int to = kHubertSampleRate / divisor;
  const double base_frequency = std::min(from, to) * kHubertRolloff;
  const int width =
      static_cast<int>(std::ceil(kHubertZeroCrossings * from / base_frequency));
  const int tap_count = 2 * width + from;
  // One filter per output phase; taps past the window's ends stay zero.
  std::vector<float> filters(static_cast<size_t>(to) * tap_count, 0.0f);
  const double window_scale = 1.0 / omni_common::BesselI0(kKaiserBeta);
  for (int phase = 0; phase < to; ++phase) {
    for (int tap = 0; tap < tap_count; ++tap) {
      const double t = (static_cast<double>(tap - width) / from -
                        static_cast<double>(phase) / to) *
                       base_frequency;
      const double position = t / kHubertZeroCrossings;
      if (std::abs(position) < 1.0) {
        const double window =
            omni_common::BesselI0(kKaiserBeta *
                                  std::sqrt(1.0 - position * position)) *
            window_scale;
        const double sinc = t == 0.0 ? 1.0 : std::sin(M_PI * t) / (M_PI * t);
        filters[static_cast<size_t>(phase) * tap_count + tap] =
            static_cast<float>(sinc * window * base_frequency / from);
      } else {
      }
    }
  }
  const mx::array padded =
      mx::pad(audio, {{0, 0}, {width, width + from}, {0, 0}});
  const mx::array resampled = mx::conv1d(
      padded, mx::array(filters.data(), {to, tap_count, 1}, mx::float32), from);
  const int output_count = static_cast<int>(
      (static_cast<int64_t>(to) * sample_count + from - 1) / from);
  return mx::slice(mx::reshape(resampled, {1, -1}), {0, 0}, {1, output_count});
}

// The weights of a HuBERT of the one shape HubertFeatures runs.
omni_common::WeightMap HubertWeights(const std::filesystem::path &directory,
                                     mx::Dtype dtype) {
  const std::filesystem::path config_path = directory / "config.json";
  const nlohmann::json config = omni_common::ReadJson(config_path);
  const nlohmann::json expected = {
      {"conv_stride", kHubertConvolutionStrides},
      {"do_stable_layer_norm", false},
      {"feat_extract_norm", "group"},
      {"num_attention_heads", kHubertHeadCount},
      {"num_conv_pos_embedding_groups", kHubertPositionGroups},
      {"num_hidden_layers", kHubertLayerCount}};
  for (const auto &[key, value] : expected.items()) {
    if (config.value(key, nlohmann::json()) != value) {
      throw std::runtime_error(config_path.string() + " must have " + key +
                               " " + value.dump());
    } else {
    }
  }
  omni_common::WeightMap weights = omni_common::LoadSafetensors(directory);
  // The positional convolution is stored weight-normalized, one magnitude per
  // kernel step.
  const std::string position = "encoder.pos_conv_embed.conv.weight";
  const mx::array direction =
      mx::astype(weights.at(position + "_v"), mx::float32);
  const mx::array magnitude =
      mx::astype(weights.at(position + "_g"), mx::float32);
  const mx::array norm =
      mx::sqrt(mx::sum(mx::square(direction), std::vector<int>{0, 1}, true));
  weights.insert_or_assign(
      position, mx::multiply(direction, mx::divide(magnitude, norm)));
  weights.erase(position + "_v");
  weights.erase(position + "_g");
  // Used only in pretraining.
  weights.erase("masked_spec_embed");
  weights = MlxConvolutionLayout(std::move(weights));
  for (auto &[name, weight] : weights) {
    weight = mx::astype(weight, dtype);
  }
  return weights;
}

// The layers from HuBERT features to semantic ids. The nearest codeword c to x
// has the largest c x - |c|^2 / 2, so the codebook is kept as a linear layer.
omni_common::WeightMap
SemanticCodecWeights(const std::filesystem::path &directory) {
  const omni_common::WeightMap stored = omni_common::LoadSafetensors(directory);
  const auto float_weight = [&](const std::string &name) {
    return mx::astype(stored.at(name), mx::float32);
  };
  const mx::array codebook =
      float_weight("quantizer.vq.layers.0._codebook.embed");
  return MlxConvolutionLayout(
      {{"ssl_proj.weight", float_weight("ssl_proj.weight")},
       {"ssl_proj.bias", float_weight("ssl_proj.bias")},
       {"codebook.weight", codebook},
       {"codebook.bias",
        mx::multiply(mx::sum(mx::square(codebook), 1), mx::array(-0.5f))}});
}

// Normalizes each channel of x [1, frames, channels] over its frames.
mx::array ChannelNorm(const omni_common::Checkpoint &weights,
                      const mx::array &x, const std::string &prefix) {
  // Note (XXXXRT666): in float32, as sums over tens of thousands of frames
  // lose precision and can overflow in float16.
  const mx::array wide = mx::astype(x, mx::float32);
  const mx::array mean = mx::mean(wide, 1, true);
  const mx::array variance = mx::var(wide, 1, true);
  const mx::array scale =
      mx::multiply(weights.Weight(prefix + ".weight"),
                   mx::rsqrt(mx::add(variance, mx::array(kHubertNormEps))));
  return mx::astype(mx::add(mx::multiply(mx::subtract(wide, mean), scale),
                            weights.Weight(prefix + ".bias")),
                    x.dtype());
}

// GELU of x in x's dtype.
mx::array PreciseGelu(const mx::array &x) {
  // Note (XXXXRT666): in float32, as 1 + erf(x) cancels below zero; in float16
  // that doubled the semantic ids that differ from a float32 HuBERT's.
  static const auto compiled = mx::compile(
      [](const std::vector<mx::array> &inputs) {
        const mx::array wide = mx::astype(inputs[0], mx::float32);
        const mx::array gate = mx::multiply(
            mx::array(0.5f),
            mx::add(mx::array(1.0f),
                    mx::erf(mx::multiply(wide, mx::array(kInverseSqrt2)))));
        return std::vector<mx::array>{
            mx::astype(mx::multiply(wide, gate), inputs[0].dtype())};
      },
      true);
  return compiled({x})[0];
}

mx::array HubertAttention(const omni_common::Checkpoint &weights,
                          const mx::array &x, const std::string &prefix) {
  const int rows = x.shape(0), frames = x.shape(1), width = x.shape(2);
  const auto heads = [&](const char *projection) {
    return omni_common::SplitHeads(weights.Linear(x, prefix + projection),
                                   kHubertHeadCount);
  };
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      heads(".q_proj"), heads(".k_proj"), heads(".v_proj"),
      1.0f / std::sqrt(static_cast<float>(width / kHubertHeadCount)));
  return weights.Linear(
      mx::reshape(mx::transpose(attended, {0, 2, 1, 3}), {rows, frames, width}),
      prefix + ".out_proj");
}

// Samples at 16 kHz [1, samples] to 50 Hz features [1, frames, 768].
mx::array HubertFeatures(const omni_common::Checkpoint &weights,
                         const mx::array &samples) {
  const std::string extractor = "feature_extractor.conv_layers.";
  mx::array x = mx::astype(mx::expand_dims(samples, 2),
                           weights.Weight("encoder.layer_norm.weight").dtype());
  for (size_t i = 0; i < kHubertConvolutionStrides.size(); ++i) {
    const std::string layer = extractor + std::to_string(i);
    x = weights.Conv1d(x, layer + ".conv", kHubertConvolutionStrides[i]);
    if (i == 0) {
      x = ChannelNorm(weights, x, layer + ".layer_norm");
    } else {
    }
    x = PreciseGelu(x);
  }
  x = weights.Linear(
      weights.LayerNorm(x, "feature_projection.layer_norm", kHubertNormEps),
      "feature_projection.projection");
  const std::string position = "encoder.pos_conv_embed.conv";
  const int kernel_size = weights.Weight(position + ".weight").shape(1);
  // The even kernel's padding adds one frame, which is dropped.
  const mx::array positions = mx::slice(
      weights.Conv1d(x, position, 1, kernel_size / 2, 1, kHubertPositionGroups),
      {0, 0, 0}, x.shape());
  x = weights.LayerNorm(mx::add(x, PreciseGelu(positions)),
                        "encoder.layer_norm", kHubertNormEps);
  for (int i = 0; i < kHubertLayerCount; ++i) {
    const std::string layer = "encoder.layers." + std::to_string(i);
    x = weights.LayerNorm(
        mx::add(x, HubertAttention(weights, x, layer + ".attention")),
        layer + ".layer_norm", kHubertNormEps);
    const mx::array expanded = PreciseGelu(
        weights.Linear(x, layer + ".feed_forward.intermediate_dense"));
    x = weights.LayerNorm(
        mx::add(x,
                weights.Linear(expanded, layer + ".feed_forward.output_dense")),
        layer + ".final_layer_norm", kHubertNormEps);
  }
  return x;
}

// Linear magnitudes [1, frames, filter_length / 2 + 1] of an uncentered STFT
// under a periodic Hann window, the samples reflected past both ends.
mx::array Spectrogram(const std::vector<float> &samples, int filter_length,
                      int hop_length, int win_length) {
  const int sample_count = static_cast<int>(samples.size());
  const int padding = (filter_length - hop_length) / 2;
  std::vector<float> padded(sample_count + 2 * padding);
  std::copy(samples.begin(), samples.end(), padded.begin() + padding);
  for (int i = 0; i < padding; ++i) {
    padded[i] = samples[padding - i];
    padded[padding + sample_count + i] = samples[sample_count - 2 - i];
  }
  // A window shorter than the transform sits in its middle.
  std::vector<float> window(filter_length, 0.0f);
  for (int i = 0; i < win_length; ++i) {
    window[(filter_length - win_length) / 2 + i] =
        static_cast<float>(0.5 - 0.5 * std::cos(2 * M_PI * i / win_length));
  }
  const int frame_count =
      1 + (static_cast<int>(padded.size()) - filter_length) / hop_length;
  const mx::array frames = mx::as_strided(
      mx::array(padded.data(), {static_cast<int>(padded.size())}, mx::float32),
      {1, frame_count, filter_length}, {0, hop_length, 1}, 0);
  const mx::array spectrum = mx::fft::rfft(
      mx::multiply(frames,
                   mx::array(window.data(), {filter_length}, mx::float32)),
      -1);
  return mx::sqrt(mx::add(
      mx::add(mx::square(mx::real(spectrum)), mx::square(mx::imag(spectrum))),
      mx::array(kMagnitudeEpsilon)));
}

// V5's mels [1, frames, 100] in the flow model's [-1, 1] range.
mx::array FlowModelMel(const std::vector<float> &samples, int sample_rate) {
  const std::vector<float> filters = omni_common::NemoMelFilterBank(
      sample_rate, kMelFilterLength, kMelChannels);
  const mx::array mel = mx::matmul(
      Spectrogram(samples, kMelFilterLength, kMelHopLength, kMelFilterLength),
      mx::array(filters.data(), {kMelFilterLength / 2 + 1, kMelChannels},
                mx::float32));
  const mx::array log_mel = mx::log(mx::maximum(mel, mx::array(kMelFloor)));
  return mx::subtract(
      mx::multiply(mx::subtract(log_mel, mx::array(kLogMelMinimum)),
                   mx::array(2.0f / (kLogMelMaximum - kLogMelMinimum))),
      mx::array(1.0f));
}

} // namespace

ReferenceEncoder::ReferenceEncoder(const CheckpointPaths &paths,
                                   const SoVITSConfig &config, mx::Dtype dtype)
    : config_(config),
      hubert_(HubertWeights(paths.hubert, dtype), nlohmann::json::object()),
      semantic_codec_(SemanticCodecWeights(paths.sovits),
                      nlohmann::json::object()) {
  if (UsesSpeakerEmbedding(config.version)) {
    speaker_encoder_.emplace(paths.speaker_verification.value(), dtype);
  } else {
  }
}

ReferenceFeatures
ReferenceEncoder::Encode(const omni_common::DecodedAudio &audio) const {
  omni_common::CheckResampleRates(audio.sample_rate,
                                  config_.reference_sample_rate);
  const double seconds =
      static_cast<double>(audio.samples.size()) / audio.sample_rate;
  if (seconds < kMinReferenceSeconds || seconds > kMaxReferenceSeconds) {
    char message[96];
    std::snprintf(message, sizeof(message),
                  "Reference audio must be %g-%g seconds long, got %.4f s",
                  kMinReferenceSeconds, kMaxReferenceSeconds, seconds);
    throw std::invalid_argument(message);
  } else {
  }
  const mx::array hubert_input =
      mx::pad(ResampleForHubert(audio.samples, audio.sample_rate),
              std::vector<std::pair<int, int>>{
                  {0, 0}, {0, kHubertTrailingSilenceSamples}});
  const mx::array hubert_features =
      mx::astype(HubertFeatures(hubert_, hubert_input), mx::float32);
  const mx::array semantic_ids = mx::astype(
      mx::argmax(semantic_codec_.Linear(semantic_codec_.Conv1d(hubert_features,
                                                               "ssl_proj",
                                                               kSemanticStride),
                                        "codebook"),
                 -1),
      mx::int32);
  // Runs while the CPU resamples the audio for the rest.
  mx::async_eval(semantic_ids);

  std::vector<float> samples = omni_common::Resample(
      audio.samples, audio.sample_rate, config_.reference_sample_rate);
  // The mel is taken before the peak normalization the spectrogram gets.
  std::optional<mx::array> mel;
  if (IsFlowMatching(config_.version)) {
    mel = FlowModelMel(samples, config_.reference_sample_rate);
  } else {
  }
  float peak = 1.0f;
  for (const float sample : samples) {
    peak = std::max(peak, std::abs(sample));
  }
  for (float &sample : samples) {
    sample /= peak;
  }
  ReferenceFeatures features{
      .prompt_semantic_ids = {},
      .spectrogram = Spectrogram(samples, config_.filter_length,
                                 config_.hop_length, config_.win_length),
      .speaker_embedding = std::nullopt,
      .mel = mel};
  if (speaker_encoder_.has_value()) {
    features.speaker_embedding = speaker_encoder_->Embed(omni_common::Resample(
        samples, config_.reference_sample_rate, kSpeakerSampleRate));
  } else {
  }
  std::vector<mx::array> outputs{semantic_ids, features.spectrogram};
  for (const auto &output : {features.speaker_embedding, features.mel}) {
    if (output.has_value()) {
      outputs.push_back(*output);
    } else {
    }
  }
  mx::eval(outputs);
  features.prompt_semantic_ids.assign(semantic_ids.data<int32_t>(),
                                      semantic_ids.data<int32_t>() +
                                          semantic_ids.size());
  return features;
}

} // namespace gpt_sovits
