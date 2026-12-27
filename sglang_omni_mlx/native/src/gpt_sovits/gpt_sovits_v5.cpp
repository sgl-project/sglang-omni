// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "gpt_sovits/gpt_sovits_decoder.h"
#include "gpt_sovits/gpt_sovits_dit.h"
#include "gpt_sovits/gpt_sovits_modules.h"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

constexpr int kFeatureWaveNetLayers = 8;
// 100 Hz mel frames per 50 Hz content frame.
constexpr int kMelFramesPerContentFrame = 2;
// The end of the reference that prompts the flow model.
constexpr int kMaxReferenceFrames = 500;
// What the flow model generates at once: prompt and target together, and the
// target alone.
constexpr int kMaxChunkFrames = 1000;
constexpr int kMaxTargetChunkFrames = 640;
// The end of a chunk that replaces the end of the next chunk's prompt.
constexpr int kRollingTailFrames = 32;
constexpr float kNoiseTemperature = 0.875f;
constexpr float kLeakyReluSlope = 0.01f;
// Mel frames, 100 a second, vocoded at once. In half precision they take
// 390 KiB of memory a frame, 0.7 GiB in all, and more frames at once would not
// be faster.
constexpr int kMaxVocoderFrames = 2000;

// Places in Voice::arrays.
constexpr size_t kTimbre = 0;
constexpr size_t kWaveNetCondition = 1;
constexpr size_t kReferenceFeatures = 2;
constexpr size_t kReferenceMel = 3;

constexpr DecodeOptions kV5DevOptions{.flow_steps = 16, .guidance_rate = 1.3f};
constexpr DecodeOptions kV5TurboOptions{.flow_steps = 4};
// Note (XXXXRT666): v5turbo's few steps each change the mel too much to reuse
// anything.
constexpr BlockCacheConfig kV5DevBlockCache{.front_block_count = 1,
                                            .threshold = 0.05f};

mx::array Frames(const mx::array &x, int first, int last) {
  return mx::slice(x, {0, first, 0}, {x.shape(0), last, x.shape(2)});
}

mx::array FirstRows(const mx::array &x, int rows) {
  return mx::slice(x, {0, 0, 0}, {rows, x.shape(1), x.shape(2)});
}

// The weights around the flow model, in float32.
omni_common::WeightMap
LoadFeatureWeights(const std::filesystem::path &sovits_directory) {
  omni_common::WeightMap selected;
  for (const auto &[name, weight] :
       omni_common::LoadSafetensors(sovits_directory)) {
    // ssl_proj belongs to the reference encoder.
    if (name.starts_with("cfm.") || name.starts_with("ssl_proj.")) {
    } else {
      selected.emplace(name, mx::astype(weight, mx::float32));
    }
  }
  return MlxConvolutionLayout(std::move(selected));
}

class V5Decoder : public SpeechDecoder {
public:
  V5Decoder(const CheckpointPaths &paths, const SoVITSConfig &config,
            mx::Dtype dtype, const DecodeOptions &default_options,
            BlockCacheConfig block_cache)
      : default_options_(default_options),
        checkpoint_(LoadFeatureWeights(paths.sovits), nlohmann::json::object()),
        content_encoder_(checkpoint_, config),
        wavenet_(checkpoint_, "wns1.enc", kFlowTextChannels,
                 kFeatureWaveNetLayers),
        flow_(paths.sovits, dtype, default_options.flow_steps, block_cache),
        vocoder_(omni_common::LoadSafetensors(paths.vocoder.value()),
                 config.generator, dtype) {}

  DecodeOptions default_options() const override { return default_options_; }

  Voice PrepareVoice(const ReferenceFeatures &reference,
                     const std::vector<int> &prompt_phone_ids) const override {
    const mx::array timbre = EncodeTimbre(checkpoint_, reference.spectrogram);
    const mx::array condition = wavenet_.Condition(timbre);
    const mx::array features =
        ContentFeatures({reference.prompt_semantic_ids}, {prompt_phone_ids},
                        timbre, condition, 1.0f, std::nullopt);
    const mx::array &mel = reference.mel.value();
    const int end = std::min(features.shape(1), mel.shape(1));
    const int start = std::max(0, end - kMaxReferenceFrames);
    Voice voice{{timbre, condition,
                 mx::contiguous(Frames(features, start, end)),
                 mx::contiguous(Frames(mel, start, end))}};
    mx::eval(voice.arrays);
    return voice;
  }

  std::vector<mx::array>
  Decode(const std::vector<SpeechRow> &rows, const Voice &voice,
         const DecodeOptions &options,
         const std::function<void()> &check) const override {
    if (options.flow_steps < 1) {
      throw std::invalid_argument("flow_steps must be at least 1");
    } else {
    }
    // Note (XXXXRT666): longest first, so the rows still active in a later
    // chunk are always the first ones.
    const int row_count = static_cast<int>(rows.size());
    std::vector<int> order(row_count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
      return rows[left].semantic_ids.size() > rows[right].semantic_ids.size();
    });
    std::vector<std::vector<int>> semantic_ids, phone_ids;
    std::vector<uint64_t> seeds;
    std::vector<int> lengths;
    for (const int row : order) {
      semantic_ids.push_back(rows[row].semantic_ids);
      phone_ids.push_back(rows[row].phone_ids);
      seeds.push_back(rows[row].seed);
      lengths.push_back(static_cast<int>(rows[row].semantic_ids.size()) *
                        kSemanticFrameStride);
    }
    lengths = SpeedAdjustedLengths(lengths, options.speed);
    for (int &length : lengths) {
      length *= kMelFramesPerContentFrame;
    }

    check();
    const mx::array features =
        ContentFeatures(semantic_ids, phone_ids, voice.arrays[kTimbre],
                        voice.arrays[kWaveNetCondition], options.speed,
                        FrameMask(lengths, lengths.front(), mx::float32));
    mx::async_eval(features);
    const mx::array mel = GenerateMel(
        features, voice.arrays[kReferenceFeatures], voice.arrays[kReferenceMel],
        lengths, seeds, options, check);
    const mx::array log_mel =
        mx::add(mx::multiply(mx::add(mel, mx::array(1.0f)),
                             mx::array((kLogMelMaximum - kLogMelMinimum) / 2)),
                mx::array(kLogMelMinimum));
    const std::vector<mx::array> sorted_waveforms = vocoder_.Generate(
        log_mel, std::nullopt, lengths, kMaxVocoderFrames, check);
    std::vector<mx::array> waveforms = sorted_waveforms;
    for (int i = 0; i < row_count; ++i) {
      waveforms[order[i]] = sorted_waveforms[i];
    }
    return waveforms;
  }

private:
  // The flow model's conditioning [rows, mel frames, 512].
  mx::array ContentFeatures(const std::vector<std::vector<int>> &semantic_ids,
                            const std::vector<std::vector<int>> &phone_ids,
                            const mx::array &timbre, const mx::array &condition,
                            float speed,
                            const std::optional<mx::array> &mask) const {
    const mx::array content = omni_common::LeakyRelu(
        PointwiseConvolution(
            checkpoint_,
            content_encoder_.Encode(semantic_ids, phone_ids, timbre, speed),
            "bridge.0"),
        kLeakyReluSlope);
    const mx::array frames =
        mx::repeat(content, kMelFramesPerContentFrame, /*axis=*/1);
    return PointwiseConvolution(
        checkpoint_,
        wavenet_.Forward(PointwiseConvolution(checkpoint_, frames, "wns1.pre"),
                         condition, mask),
        "wns1.proj");
  }

  // The rows' mels [rows, frames, 100], chunk by chunk: each chunk is prompted
  // by the reference, whose end gives way to the previous chunk's. lengths
  // are sorted, longest first.
  mx::array
  GenerateMel(const mx::array &features, const mx::array &reference_features,
              const mx::array &reference_mel, const std::vector<int> &lengths,
              const std::vector<uint64_t> &seeds, const DecodeOptions &options,
              const std::function<void()> &check) const {
    const int rows = features.shape(0), frames = features.shape(1);
    const int reference_frames = reference_mel.shape(1);
    const int chunk_frames =
        std::min(kMaxChunkFrames - reference_frames, kMaxTargetChunkFrames);
    const auto for_rows = [](const mx::array &x, int row_count) {
      return mx::broadcast_to(x, {row_count, x.shape(1), x.shape(2)});
    };
    mx::array prompt_features = for_rows(reference_features, rows);
    mx::array prompt_mel = for_rows(reference_mel, rows);
    std::vector<mx::array> chunks;
    for (int start = 0; start < frames; start += chunk_frames) {
      const int end = std::min(start + chunk_frames, frames);
      std::vector<int> chunk_lengths;
      for (const int length : lengths) {
        if (length > start) {
          chunk_lengths.push_back(std::min(length, end) - start);
        } else {
        }
      }
      const int active = static_cast<int>(chunk_lengths.size());
      const mx::array target_features =
          FirstRows(Frames(features, start, end), active);
      const mx::array noise = mx::multiply(
          SampleNoise({seeds.begin(), seeds.begin() + active}, chunk_lengths,
                      kMelChannels, static_cast<int>(chunks.size())),
          mx::array(kNoiseTemperature));
      const mx::array mel = flow_.Sample(
          mx::concatenate({FirstRows(prompt_features, active), target_features},
                          1),
          FirstRows(prompt_mel, active), noise, chunk_lengths,
          options.flow_steps, options.guidance_rate, check);
      chunks.push_back(mx::pad(mel, {{0, rows - active}, {0, 0}, {0, 0}}));
      const int tail_frames =
          std::min({kRollingTailFrames, reference_frames, end - start});
      const int kept_frames = reference_frames - tail_frames;
      const auto roll = [&](const mx::array &reference,
                            const mx::array &chunk) {
        return mx::concatenate(
            {for_rows(Frames(reference, 0, kept_frames), active),
             Frames(chunk, chunk.shape(1) - tail_frames, chunk.shape(1))},
            1);
      };
      prompt_features = roll(reference_features, target_features);
      prompt_mel = roll(reference_mel, mel);
    }
    return mx::concatenate(chunks, 1);
  }

  DecodeOptions default_options_;
  omni_common::Checkpoint checkpoint_;
  ContentEncoder content_encoder_;
  WaveNet wavenet_;
  FlowModel flow_;
  WaveformGenerator vocoder_;
};

} // namespace

std::unique_ptr<SpeechDecoder> LoadV5Decoder(const CheckpointPaths &paths,
                                             const SoVITSConfig &config,
                                             mx::Dtype dtype) {
  return config.version == SoVITSVersion::kV5Dev
             ? std::make_unique<V5Decoder>(paths, config, dtype, kV5DevOptions,
                                           kV5DevBlockCache)
             : std::make_unique<V5Decoder>(paths, config, dtype,
                                           kV5TurboOptions, BlockCacheConfig{});
}

} // namespace gpt_sovits
