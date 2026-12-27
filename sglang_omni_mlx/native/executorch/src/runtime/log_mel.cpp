// SPDX-License-Identifier: Apache-2.0
#include "runtime/log_mel.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstring>
#include <numbers>

#include "common/generation.h"
#include "pocketfft_hdronly.h"

namespace omni_executorch {

using omni_common::kSampleRate;

namespace {

constexpr int kFftSize = 400;
constexpr int kHalfFft = kFftSize / 2;
constexpr int kFrequencies = kFftSize / 2 + 1;
constexpr int kBlockFrames = 64;
constexpr float kSilence = -10.0f;

double HertzOfMel(double mel) {
  constexpr double kLinearLimit = 15.0;
  return mel < kLinearLimit
             ? 200.0 * mel / 3.0
             : 1000.0 * std::exp(std::log(6.4) / 27.0 * (mel - kLinearLimit));
}

double MelOfHertz(double hertz) {
  return hertz < 1000.0
             ? 3.0 * hertz / 200.0
             : 15.0 + std::log(hertz / 1000.0) * 27.0 / std::log(6.4);
}

// Written out so that the compiler vectorizes it; exact to a few units in the
// last place for the positive numbers used here.
inline float Log10(float value) {
  const auto bits = std::bit_cast<int32_t>(value);
  const int32_t exponent = (bits - 0x3f3504f3) >> 23;
  const float x = std::bit_cast<float>(bits - (exponent << 23)) - 1.0f;
  float series = 7.0376836292e-2f;
  series = series * x - 1.1514610310e-1f;
  series = series * x + 1.1676998740e-1f;
  series = series * x - 1.2420140846e-1f;
  series = series * x + 1.4249322787e-1f;
  series = series * x - 1.6668057665e-1f;
  series = series * x + 2.0000714765e-1f;
  series = series * x - 2.4999993993e-1f;
  series = series * x + 3.3333331174e-1f;
  const float square = x * x;
  const float natural = series * x * square - 0.5f * square + x;
  return natural * 0.4342944819f + static_cast<float>(exponent) * 0.3010299957f;
}

// How many of the first samples are the same in both recordings.
size_t CommonSampleCount(const float *left, size_t left_count,
                         const float *right, size_t right_count) {
  constexpr size_t kBlock = 4096;
  const size_t count = std::min(left_count, right_count);
  size_t same = 0;
  while (same + kBlock <= count &&
         std::memcmp(left + same, right + same, kBlock * sizeof(float)) == 0) {
    same += kBlock;
  }
  while (same < count &&
         std::memcmp(left + same, right + same, sizeof(float)) == 0) {
    ++same;
  }
  return same;
}

} // namespace

LogMel::LogMel(int mel_bins, int max_frames)
    : mel_bins_(mel_bins), max_frames_(max_frames), window_(kFftSize),
      values_(static_cast<size_t>(mel_bins) * max_frames),
      frame_peaks_(max_frames), windowed_(kBlockFrames * kFftSize),
      spectrum_(2 * kFrequencies * kBlockFrames),
      power_(kFrequencies * kBlockFrames) {
  for (int i = 0; i < kFftSize; ++i) {
    window_[i] = static_cast<float>(
        0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / kFftSize));
  }
  const double highest_mel = MelOfHertz(kSampleRate / 2);
  std::vector<double> edges(mel_bins + 2);
  for (int i = 0; i < mel_bins + 2; ++i) {
    edges[i] = HertzOfMel(highest_mel * i / (mel_bins + 1));
  }
  for (int bin = 0; bin < mel_bins; ++bin) {
    const double low = edges[bin], center = edges[bin + 1],
                 high = edges[bin + 2];
    Filter filter;
    for (int i = 0; i < kFrequencies; ++i) {
      const double hertz = static_cast<double>(kSampleRate) * i / kFftSize;
      const double weight = std::min((hertz - low) / (center - low),
                                     (high - hertz) / (high - center));
      if (weight > 0) {
        if (filter.weights.empty()) {
          filter.first_frequency = i;
        } else {
        }
        filter.weights.push_back(
            static_cast<float>(weight * 2.0 / (high - low)));
      } else {
      }
    }
    filters_.push_back(std::move(filter));
  }
}

int LogMel::Update(const float *samples, size_t sample_count,
                   size_t padded_count, int frame_count) {
  if (frame_count > max_frames_) {
    throw omni_common::UnsupportedRequest("the recording is too long");
  } else {
  }
  const size_t same = CommonSampleCount(samples, sample_count, samples_.data(),
                                        samples_.size());
  // note (XXXXRT): a frame reaches 200 samples past its position.
  const int unchanged =
      same < kHalfFft
          ? 0
          : std::min({static_cast<int>((same - kHalfFft) / kHopSamples) + 1,
                      frame_count, frame_count_});
  for (int first = unchanged; first < frame_count; first += kBlockFrames) {
    ComputeFrames(samples, sample_count, padded_count, first,
                  std::min(kBlockFrames, frame_count - first));
  }
  samples_.resize(same);
  samples_.insert(samples_.end(), samples + same, samples + sample_count);
  frame_count_ = frame_count;
  peak_ = kSilence;
  for (int frame = 0; frame < frame_count; ++frame) {
    peak_ = std::max(peak_, frame_peaks_[frame]);
  }
  return unchanged;
}

void LogMel::ComputeFrames(const float *samples, size_t sample_count,
                           size_t padded_count, int first_frame,
                           int frame_count) {
  const auto count = static_cast<ptrdiff_t>(sample_count);
  const auto last = static_cast<ptrdiff_t>(padded_count) - 1;
  const ptrdiff_t first_sample =
      static_cast<ptrdiff_t>(first_frame) * kHopSamples - kHalfFft;
  if (first_sample >= count && count + kFftSize < last) {
    for (int bin = 0; bin < mel_bins_; ++bin) {
      std::fill_n(
          &values_[static_cast<size_t>(bin) * max_frames_ + first_frame],
          frame_count, kSilence);
    }
    std::fill_n(&frame_peaks_[first_frame], frame_count, kSilence);
    return;
  }
  for (int frame = 0; frame < frame_count; ++frame) {
    const ptrdiff_t start =
        first_sample + static_cast<ptrdiff_t>(frame) * kHopSamples;
    float *output = &windowed_[static_cast<size_t>(frame) * kFftSize];
    if (start >= 0 && start + kFftSize <= count) {
      for (int i = 0; i < kFftSize; ++i) {
        output[i] = samples[start + i] * window_[i];
      }
    } else {
      for (int i = 0; i < kFftSize; ++i) {
        ptrdiff_t position = std::abs(start + i);
        position = position > last ? 2 * last - position : position;
        output[i] = position >= 0 && position < count
                        ? samples[position] * window_[i]
                        : 0.0f;
      }
    }
  }
  constexpr ptrdiff_t kFloat = sizeof(float);
  // note (XXXXRT): frames side by side for each frequency, so that the loops
  // below run over neighbors in memory.
  pocketfft::r2c<float>(
      {static_cast<size_t>(frame_count), kFftSize}, {kFftSize * kFloat, kFloat},
      {2 * kFloat, 2 * kBlockFrames * kFloat}, 1, pocketfft::FORWARD,
      windowed_.data(),
      reinterpret_cast<std::complex<float> *>(spectrum_.data()), 1.0f);
  for (int i = 0; i < kFrequencies; ++i) {
    const float *values = &spectrum_[static_cast<size_t>(i) * 2 * kBlockFrames];
    float *power = &power_[static_cast<size_t>(i) * kBlockFrames];
    for (int frame = 0; frame < frame_count; ++frame) {
      power[frame] = values[2 * frame] * values[2 * frame] +
                     values[2 * frame + 1] * values[2 * frame + 1];
    }
  }
  float peaks[kBlockFrames];
  std::fill_n(peaks, kBlockFrames, kSilence);
  for (int bin = 0; bin < mel_bins_; ++bin) {
    float energies[kBlockFrames] = {};
    const Filter &filter = filters_[bin];
    for (size_t i = 0; i < filter.weights.size(); ++i) {
      const float weight = filter.weights[i];
      const float *power = &power_[(filter.first_frequency + i) * kBlockFrames];
      for (int frame = 0; frame < kBlockFrames; ++frame) {
        energies[frame] += weight * power[frame];
      }
    }
    float *values =
        &values_[static_cast<size_t>(bin) * max_frames_ + first_frame];
    for (int frame = 0; frame < frame_count; ++frame) {
      const float value = Log10(std::max(energies[frame], 1e-10f));
      values[frame] = value;
      peaks[frame] = std::max(peaks[frame], value);
    }
  }
  std::copy_n(peaks, frame_count, &frame_peaks_[first_frame]);
}

void LogMel::Write(int first_frame, int frame_count, uint16_t *output) const {
  const float lowest = peak_ - 8.0f;
  const int filled = std::clamp(frame_count_ - first_frame, 0, frame_count);
  for (int bin = 0; bin < mel_bins_; ++bin) {
    const float *values =
        &values_[static_cast<size_t>(bin) * max_frames_ + first_frame];
    uint16_t *row = &output[static_cast<size_t>(bin) * frame_count];
    for (int frame = 0; frame < filled; ++frame) {
      const float scaled = (std::max(values[frame], lowest) + 4.0f) * 0.25f;
      const auto bits = std::bit_cast<uint32_t>(scaled);
      row[frame] =
          static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
    std::fill(row + filled, row + frame_count, uint16_t{0});
  }
}

} // namespace omni_executorch
