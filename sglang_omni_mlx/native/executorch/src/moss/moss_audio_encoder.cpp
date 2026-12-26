// SPDX-License-Identifier: Apache-2.0
#include "moss/moss_audio_encoder.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <utility>

#include "common/wav.h"

namespace moss {

using executorch::extension::TensorPtr;
using omni_executorch::DeviceTensor;
using omni_executorch::ElementType;
using omni_executorch::kHopSamples;
using omni_executorch::OnDevice;
using omni_executorch::RoundUp;

namespace {

constexpr int kMelBins = 80;
constexpr int kMelFrames = 3000;
constexpr int kEncoderFrames = 1500;
constexpr int kWindowRows = 375;
constexpr int kWindowSamples = 30 * omni_common::kSampleRate;
constexpr int kSamplesPerRow = 1280;
constexpr int kFramesPerRow = 4;
// The programs with any number of rows take no fewer.
constexpr int kLeastRows = 2;
constexpr int kStepFrames = 40;
constexpr int kSilentStride = 8;
// 0.24 s of the silence after the audio are kept in full.
constexpr int kLeastSilentFrames = 12;
// note (XXXXRT): silence differs from frame to frame only in its position, so
// the mel has no more than this many frames of it.
constexpr int kComputedSilentFrames = 40;

uint16_t Bfloat16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

} // namespace

MossAudioEncoder::MossAudioEncoder(const std::filesystem::path &directory,
                                   const nlohmann::json &settings)
    : short_rows_(settings.at("short_rows")), log_mel_(kMelBins, kMelFrames),
      encoder_(directory, settings, kMelBins, kMelFrames, kWindowRows, false) {
  std::vector<int64_t> numbers(kEncoderFrames);
  std::iota(numbers.begin(), numbers.end(), 0);
  numbers_ = OnDevice(numbers);
  ChooseThinnedWindows(settings.at("fixed_frames").get<std::vector<int>>());
}

MossAudioEncoder::ThinnedWindow
MossAudioEncoder::MakeThinnedWindow(int dense_frames, const std::string &method,
                                    bool is_fixed) {
  const int computed_frames = dense_frames + kComputedSilentFrames;
  std::vector<int64_t> sources, positions;
  std::vector<uint16_t> log_counts;
  for (int start = 0; start < kEncoderFrames;) {
    const int end = start < dense_frames
                        ? start + 1
                        : std::min(start + kSilentStride, kEncoderFrames);
    positions.push_back((start + end) / 2);
    sources.push_back(std::min<int64_t>(positions.back(), computed_frames - 2));
    log_counts.push_back(Bfloat16(std::log(static_cast<float>(end - start))));
    start = end;
  }
  return {.method = method,
          .is_fixed = is_fixed,
          .dense_frames = dense_frames,
          .mel_frames = 2 * computed_frames,
          .kept_frames = static_cast<int>(sources.size()),
          .sources = OnDevice(sources),
          .positions = OnDevice(positions),
          .log_counts = OnDevice(log_counts)};
}

std::vector<TensorPtr>
MossAudioEncoder::ThinnedInputs(const ThinnedWindow &window,
                                int audio_frames) const {
  return {DeviceTensor(window.sources.get(), {window.kept_frames},
                       ElementType::kInt64),
          DeviceTensor(window.positions.get(), {window.kept_frames},
                       ElementType::kInt64),
          DeviceTensor(window.log_counts.get(), {window.kept_frames},
                       ElementType::kBfloat16),
          DeviceTensor(numbers_.get(), {audio_frames}, ElementType::kInt64)};
}

// Finds the fastest method on this GPU for every place where the silence of a
// window can start.
void MossAudioEncoder::ChooseThinnedWindows(
    const std::vector<int> &fixed_frames) {
  omni_executorch::Program &program = encoder_.program();
  const omni_executorch::DeviceMemory mel =
      OnDevice(std::vector<uint16_t>(kMelBins * kMelFrames));
  const auto milliseconds = [&](const ThinnedWindow &window) {
    std::vector<TensorPtr> inputs = {DeviceTensor(
        mel.get(), {1, kMelBins, window.mel_frames}, ElementType::kBfloat16)};
    const std::vector<TensorPtr> other_inputs =
        ThinnedInputs(window, window.dense_frames - kLeastSilentFrames);
    inputs.insert(inputs.end(), other_inputs.begin(), other_inputs.end());
    return omni_executorch::ShortestMilliseconds(
        [&] { program.Run(window.method, inputs); });
  };
  program.LoadMethod("encode_short");
  const auto fixed_method = [](int frames) {
    return "encode_short_" + std::to_string(frames);
  };
  std::map<int, double> fixed_milliseconds;
  for (const int frames : fixed_frames) {
    program.LoadMethod(fixed_method(frames));
    fixed_milliseconds[frames] =
        milliseconds(MakeThinnedWindow(frames, fixed_method(frames), true));
  }
  for (int frames = kStepFrames;
       frames < kFramesPerRow * short_rows_ + kLeastSilentFrames + kStepFrames;
       frames += kStepFrames) {
    ThinnedWindow window = MakeThinnedWindow(frames, "encode_short", false);
    const auto fixed = fixed_milliseconds.lower_bound(frames);
    if (fixed != fixed_milliseconds.end() &&
        fixed->second < milliseconds(window)) {
      window =
          MakeThinnedWindow(fixed->first, fixed_method(fixed->first), true);
    } else {
    }
    thinned_windows_.emplace(frames, std::move(window));
  }
}

std::vector<uint16_t> MossAudioEncoder::Mel(const float *samples,
                                            size_t sample_count,
                                            int frame_count) {
  std::vector<uint16_t> mel(static_cast<size_t>(kMelBins) * frame_count);
  log_mel_.Update(samples, sample_count,
                  static_cast<size_t>(frame_count) * kHopSamples, frame_count);
  log_mel_.Write(0, frame_count, mel.data());
  return mel;
}

omni_executorch::EncodedAudio
MossAudioEncoder::Encode(const std::vector<float> &samples) {
  std::vector<omni_executorch::MelWindow> whole_windows;
  omni_executorch::MelWindow last_window;
  const ThinnedWindow *thinned = nullptr;
  int audio_frames = 0;
  for (size_t start = 0; start < samples.size(); start += kWindowSamples) {
    const int count = static_cast<int>(
        std::min<size_t>(kWindowSamples, samples.size() - start));
    const int rows = (count - 1) / kSamplesPerRow + 1;
    if (rows > short_rows_) {
      whole_windows.push_back(
          {Mel(samples.data() + start, count, kMelFrames), rows});
    } else {
      audio_frames = kFramesPerRow * std::max(rows, kLeastRows);
      thinned = &thinned_windows_.at(
          RoundUp(audio_frames + kLeastSilentFrames, kStepFrames));
      audio_frames = thinned->is_fixed
                         ? thinned->dense_frames - kLeastSilentFrames
                         : audio_frames;
      last_window = {Mel(samples.data() + start, count, thinned->mel_frames),
                     rows};
    }
  }
  omni_executorch::EncodedAudio audio;
  encoder_.Encode(whole_windows, audio);
  if (thinned != nullptr) {
    encoder_.EncodeWith(thinned->method, last_window,
                        ThinnedInputs(*thinned, audio_frames), audio);
  } else {
  }
  return audio;
}

} // namespace moss
