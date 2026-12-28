// SPDX-License-Identifier: Apache-2.0
// The v2 family's decoder: a prior from semantic ids and phones, an inverse
// coupling flow and a HiFi-GAN generator at 32 kHz.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "gpt_sovits/gpt_sovits_decoder.h"
#include "gpt_sovits/gpt_sovits_modules.h"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

constexpr int kCouplingCount = 4;
constexpr int kCouplingLayers = 4;
// Latent frames, 50 a second, generated at once. In half precision v2ProPlus
// takes 710 KiB of memory a frame, 0.6 GiB in all, and more frames at once
// would not be faster.
constexpr int kMaxGeneratorFrames = 900;

// Places in Voice::arrays; the couplings' conditions follow.
constexpr size_t kContentTimbre = 0;
constexpr size_t kStyleBias = 1;
constexpr size_t kFirstCondition = 2;

// The couplings in the order the inverse flow applies them, the last trained
// first; the odd slots between them in the checkpoint are channel flips.
std::string CouplingName(int coupling) {
  return "flow.flows." + std::to_string(2 * (kCouplingCount - 1 - coupling));
}

mx::array ReverseAxis(const mx::array &x, int axis) {
  return mx::take(x, mx::arange(x.shape(axis) - 1, -1, -1), axis);
}

// Moves the weights under prefix out of weights, without the prefix.
omni_common::WeightMap ExtractPrefix(omni_common::WeightMap &weights,
                                     const std::string &prefix) {
  omni_common::WeightMap extracted;
  for (auto weight = weights.begin(); weight != weights.end();) {
    if (weight->first.starts_with(prefix)) {
      extracted.insert_or_assign(weight->first.substr(prefix.size()),
                                 weight->second);
      weight = weights.erase(weight);
    } else {
      ++weight;
    }
  }
  return extracted;
}

// The trained flow flips the channels before every coupling. Flipping the
// weights of every other coupling instead leaves each half of the latent in
// place: the even couplings shift the first half by the second, the odd ones
// the second by the first.
omni_common::WeightMap PriorWeights(omni_common::WeightMap weights) {
  weights = MlxConvolutionLayout(std::move(weights));
  for (int coupling = 0; coupling < kCouplingCount; coupling += 2) {
    const std::string name = CouplingName(coupling);
    for (const auto &[part, axis] :
         {std::pair<const char *, int>(".pre.weight", 2),
          std::pair<const char *, int>(".post.weight", 0),
          std::pair<const char *, int>(".post.bias", 0)}) {
      const auto found = weights.find(name + part);
      if (found == weights.end()) {
        throw std::runtime_error("SoVITS checkpoint is missing " + name + part);
      } else {
        found->second = ReverseAxis(found->second, axis);
      }
    }
  }
  return weights;
}

class VitsDecoder : public SpeechDecoder {
public:
  VitsDecoder(omni_common::WeightMap prior_weights,
              omni_common::WeightMap generator_weights,
              const SoVITSConfig &config, mx::Dtype dtype)
      : config_(config), checkpoint_(PriorWeights(std::move(prior_weights)),
                                     nlohmann::json::object()),
        content_encoder_(checkpoint_, config_),
        generator_(std::move(generator_weights), config_.generator, dtype) {
    for (int coupling = 0; coupling < kCouplingCount; ++coupling) {
      wave_nets_.emplace_back(checkpoint_, CouplingName(coupling) + ".enc",
                              config_.hidden_channels, kCouplingLayers);
    }
  }

  DecodeOptions default_options() const override { return {}; }

  Voice PrepareVoice(const ReferenceFeatures &reference,
                     const std::vector<int> &) const override {
    mx::array timbre = EncodeTimbre(checkpoint_, reference.spectrogram);
    mx::array content_timbre = timbre;
    if (UsesSpeakerEmbedding(config_.version)) {
      if (!reference.speaker_embedding.has_value()) {
        throw std::runtime_error(std::string("SoVITS ") +
                                 VersionName(config_.version) +
                                 " needs a speaker embedding");
      } else {
      }
      const mx::array mixed = mx::add(
          timbre,
          mx::expand_dims(
              checkpoint_.Linear(reference.speaker_embedding.value(), "sv_emb"),
              1));
      timbre =
          mx::where(mx::greater(mixed, omni_common::Scalar(0.0f, mixed)), mixed,
                    mx::multiply(mixed, checkpoint_.Weight("prelu.weight")));
      content_timbre = checkpoint_.Linear(timbre, "ge_to512");
    } else {
    }
    Voice voice{{content_timbre, generator_.StyleBias(timbre)}};
    for (const WaveNet &wave_net : wave_nets_) {
      voice.arrays.push_back(wave_net.Condition(timbre));
    }
    mx::eval(voice.arrays);
    return voice;
  }

  std::vector<mx::array>
  Decode(const std::vector<SpeechRow> &rows, const Voice &voice,
         const DecodeOptions &options,
         const std::function<void()> &check) const override {
    std::vector<std::vector<int>> semantic_ids, phone_ids;
    std::vector<int> content_lengths;
    std::vector<uint64_t> seeds;
    for (const SpeechRow &row : rows) {
      semantic_ids.push_back(row.semantic_ids);
      phone_ids.push_back(row.phone_ids);
      content_lengths.push_back(static_cast<int>(row.semantic_ids.size()) *
                                kSemanticFrameStride);
      seeds.push_back(row.seed);
    }
    const std::vector<int> lengths =
        SpeedAdjustedLengths(content_lengths, options.speed);
    check();
    const mx::array latent = InvertFlow(
        SamplePrior(content_encoder_.Encode(semantic_ids, phone_ids,
                                            voice.arrays[kContentTimbre],
                                            options.speed),
                    SampleNoise(seeds, lengths, config_.inter_channels, 0),
                    options.noise_scale),
        voice, lengths);
    mx::async_eval(latent);
    return generator_.Generate(latent, voice.arrays[kStyleBias], lengths,
                               kMaxGeneratorFrames, check);
  }

private:
  mx::array SamplePrior(const mx::array &content, const mx::array &noise,
                        float noise_scale) const {
    const std::vector<mx::array> moments = mx::split(
        PointwiseConvolution(checkpoint_, content, "enc_p.proj"), 2, -1);
    return mx::add(moments[0],
                   mx::multiply(mx::multiply(noise, mx::exp(moments[1])),
                                omni_common::Scalar(noise_scale, noise)));
  }

  mx::array InvertFlow(const mx::array &prior, const Voice &voice,
                       const std::vector<int> &lengths) const {
    const std::optional<mx::array> mask =
        FrameMask(lengths, prior.shape(1), prior.dtype());
    std::vector<mx::array> halves = mx::split(prior, 2, -1);
    for (int coupling = 0; coupling < kCouplingCount; ++coupling) {
      const std::string name = CouplingName(coupling);
      const mx::array hidden = wave_nets_[coupling].Forward(
          PointwiseConvolution(checkpoint_, halves[1 - coupling % 2],
                               name + ".pre"),
          voice.arrays[kFirstCondition + coupling], mask);
      halves[coupling % 2] = mx::subtract(
          halves[coupling % 2],
          PointwiseConvolution(checkpoint_, hidden, name + ".post"));
    }
    return mx::concatenate(halves, -1);
  }

  SoVITSConfig config_;
  omni_common::Checkpoint checkpoint_;
  ContentEncoder content_encoder_;
  std::vector<WaveNet> wave_nets_;
  WaveformGenerator generator_;
};

} // namespace

std::unique_ptr<SpeechDecoder> LoadVitsDecoder(const CheckpointPaths &paths,
                                               const SoVITSConfig &config,
                                               mx::Dtype dtype) {
  omni_common::WeightMap weights = omni_common::LoadSafetensors(paths.sovits);
  omni_common::WeightMap generator_weights = ExtractPrefix(weights, "dec.");
  // The projection HuBERT features take to semantic ids is the reference
  // encoder's.
  ExtractPrefix(weights, "ssl_proj.");
  return std::make_unique<VitsDecoder>(
      std::move(weights), std::move(generator_weights), config, dtype);
}

std::unique_ptr<SpeechDecoder> LoadSpeechDecoder(const CheckpointPaths &paths,
                                                 const SoVITSConfig &config,
                                                 mx::Dtype dtype) {
  return IsFlowMatching(config.version) ? LoadV5Decoder(paths, config, dtype)
                                        : LoadVitsDecoder(paths, config, dtype);
}

} // namespace gpt_sovits
