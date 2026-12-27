// SPDX-License-Identifier: Apache-2.0
#include "common/audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace omni_common {

namespace mx = mlx::core;

namespace {

#if defined(_WIN32)
// Note (Jiaxin Deng): the Windows runtime ships without cuFFT (236 MB), so the
// log-mel's small FFT runs on the CPU.
const mx::StreamOrDevice kFftDevice = mx::Device::cpu;
#else
const mx::StreamOrDevice kFftDevice = {};
#endif

float HertzToMel(float frequency_hz, float linear_step_hz, float min_log_hz,
                 float min_log_mel, float log_step) {
  if (frequency_hz < min_log_hz) {
    return frequency_hz / linear_step_hz;
  } else {
    return min_log_mel + std::log(frequency_hz / min_log_hz) / log_step;
  }
}

float MelToHertz(float mel, float linear_step_hz, float min_log_hz,
                 float min_log_mel, float log_step) {
  if (mel < min_log_mel) {
    return linear_step_hz * mel;
  } else {
    return min_log_hz * std::exp(log_step * (mel - min_log_mel));
  }
}

std::vector<float> BuildMelFilterBank(int mel_bin_count, int fft_size) {
  const int frequency_bin_count = fft_size / 2 + 1;
  const float linear_step_hz = 200.0f / 3.0f;
  const float min_log_hz = 1000.0f;
  const float min_log_mel = min_log_hz / linear_step_hz;
  const float log_step = std::log(6.4f) / 27.0f;

  std::vector<float> bin_frequencies_hz(frequency_bin_count);
  for (int i = 0; i < frequency_bin_count; ++i) {
    bin_frequencies_hz[i] = static_cast<float>(i) *
                            static_cast<float>(kSampleRate) /
                            static_cast<float>(fft_size);
  }
  const float mel_max =
      HertzToMel(static_cast<float>(kSampleRate) / 2.0f, linear_step_hz,
                 min_log_hz, min_log_mel, log_step);
  std::vector<float> edges_hz(mel_bin_count + 2);
  for (int i = 0; i < mel_bin_count + 2; ++i) {
    edges_hz[i] = MelToHertz(static_cast<float>(i) * mel_max /
                                 static_cast<float>(mel_bin_count + 1),
                             linear_step_hz, min_log_hz, min_log_mel, log_step);
  }
  std::vector<float> filters(
      static_cast<size_t>(frequency_bin_count) * mel_bin_count, 0.0f);
  for (int mel_bin = 0; mel_bin < mel_bin_count; ++mel_bin) {
    const float low = edges_hz[mel_bin];
    const float center = edges_hz[mel_bin + 1];
    const float high = edges_hz[mel_bin + 2];
    const float normalization = 2.0f / (high - low);
    for (int frequency_bin = 0; frequency_bin < frequency_bin_count;
         ++frequency_bin) {
      const float frequency_hz = bin_frequencies_hz[frequency_bin];
      float weight = 0.0f;
      if (low <= frequency_hz && frequency_hz < center) {
        weight = (frequency_hz - low) / (center - low);
      } else if (center <= frequency_hz && frequency_hz <= high) {
        weight = (high - frequency_hz) / (high - center);
      } else {
        weight = 0.0f;
      }
      filters[static_cast<size_t>(frequency_bin) * mel_bin_count + mel_bin] =
          weight * normalization;
    }
  }
  return filters;
}

std::vector<float> BuildPeriodicHannWindow() {
  std::vector<float> window(kFftSize);
  const float denominator = static_cast<float>(kFftSize);
  // Note (Jiaxin Deng): Swift's Float.pi, one float step below (float)M_PI.
  const float pi = std::nextafter(static_cast<float>(M_PI), 0.0f);
  for (int n = 0; n < kFftSize; ++n) {
    window[n] =
        0.5f *
        (1.0f - std::cos(2.0f * pi * static_cast<float>(n) / denominator));
  }
  return window;
}

} // namespace

const std::vector<float> &MelFilterBank(int mel_bin_count, int fft_size) {
  static std::mutex mutex;
  static std::map<std::pair<int, int>, std::vector<float>> filters_by_shape;
  const std::lock_guard<std::mutex> lock(mutex);
  const std::pair<int, int> shape = {mel_bin_count, fft_size};
  auto found = filters_by_shape.find(shape);
  if (found == filters_by_shape.end()) {
    found = filters_by_shape
                .emplace(shape, BuildMelFilterBank(mel_bin_count, fft_size))
                .first;
  } else {
  }
  return found->second;
}

const std::vector<float> &PeriodicHannWindow() {
  static const std::vector<float> window = BuildPeriodicHannWindow();
  return window;
}

mx::array LogMel(const std::vector<float> &samples,
                 FinalStftFrame final_frame) {
  std::vector<float> padded_samples = samples;
  if (padded_samples.size() < static_cast<size_t>(kFftSize)) {
    // Note (Jiaxin Deng): reflect padding needs more than half a window, so a
    // tail this short (a realtime cut) is zero-filled to one window.
    padded_samples.resize(kFftSize, 0.0f);
  } else {
  }
  const int sample_count = static_cast<int>(padded_samples.size());
  const mx::array audio(padded_samples.data(), {sample_count}, mx::float32);
  constexpr int padding = kFftSize / 2;
  const mx::array head = mx::slice(audio, {padding}, {0}, {-1});
  const mx::array tail =
      mx::slice(audio, {sample_count - 2}, {sample_count - padding - 2}, {-1});
  const mx::array padded = mx::concatenate({head, audio, tail});
  const int frame_count = 1 + (padded.shape(0) - kFftSize) / kHopLength;
  const mx::array frames =
      mx::as_strided(padded, {frame_count, kFftSize}, {kHopLength, 1}, 0);
  const mx::array window(PeriodicHannWindow().data(), {kFftSize}, mx::float32);
  mx::array power = mx::square(
      mx::abs(mx::fft::rfft(mx::multiply(frames, window), 1,
                            mx::fft::FFTNorm::Backward, kFftDevice)));
  if (final_frame == FinalStftFrame::kDropped) {
    power = mx::slice(power, {0, 0}, {power.shape(0) - 1, power.shape(1)});
  } else {
  }
  const mx::array filters(MelFilterBank().data(),
                          {kFftSize / 2 + 1, kMelBinCount}, mx::float32);
  mx::array log_spectrum = mx::log10(
      mx::maximum(mx::matmul(power, filters), mx::array(kLogMelFloor)));
  log_spectrum =
      mx::maximum(log_spectrum, mx::subtract(mx::max(log_spectrum),
                                             mx::array(kLogMelDynamicRange)));
  return mx::transpose(
      mx::divide(mx::add(log_spectrum, mx::array(4.0f)), mx::array(4.0f)));
}

mx::array WhisperWindowFeatures(const float *samples, int sample_count,
                                int mel_bin_count, int window_sample_count) {
  // Note (Dayuxiaoshui): the reference pads before the floor, so the floor
  // covers the padded tail too.
  std::vector<float> window_samples(window_sample_count, 0.0f);
  std::copy(samples, samples + std::min(sample_count, window_sample_count),
            window_samples.begin());
  const mx::array audio(window_samples.data(), {window_sample_count},
                        mx::float32);
  constexpr int padding = kFftSize / 2;
  const mx::array head = mx::slice(audio, {padding}, {0}, {-1});
  const mx::array tail = mx::slice(audio, {window_sample_count - 2},
                                   {window_sample_count - padding - 2}, {-1});
  const mx::array padded = mx::concatenate({head, audio, tail});
  const int frame_count = 1 + (padded.shape(0) - kFftSize) / kHopLength;
  const mx::array frames =
      mx::as_strided(padded, {frame_count, kFftSize}, {kHopLength, 1}, 0);
  // Note (Dayuxiaoshui): Swift's Float.pi is one step below (float)M_PI, and
  // the window must match Voxt's bit for bit.
  const float pi = std::nextafter(static_cast<float>(M_PI), 0.0f);
  const mx::array window = mx::multiply(
      mx::array(0.5f),
      mx::subtract(
          mx::array(1.0f),
          mx::cos(mx::divide(mx::multiply(mx::array(2.0f * pi),
                                          mx::arange(kFftSize, mx::float32)),
                             mx::array(static_cast<float>(kFftSize))))));
  mx::array power = mx::square(mx::abs(
      mx::fft::rfft(mx::multiply(frames, mx::expand_dims(window, 0)), 1)));
  power = mx::slice(power, {0, 0}, {power.shape(0) - 1, power.shape(1)});
  const mx::array filters(MelFilterBank(mel_bin_count).data(),
                          {kFftSize / 2 + 1, mel_bin_count}, mx::float32);
  mx::array log_spectrum = mx::log10(
      mx::maximum(mx::matmul(mx::transpose(filters), mx::transpose(power)),
                  mx::array(kLogMelFloor)));
  log_spectrum =
      mx::maximum(log_spectrum, mx::subtract(mx::max(log_spectrum),
                                             mx::array(kLogMelDynamicRange)));
  return mx::transpose(
      mx::divide(mx::add(log_spectrum, mx::array(4.0f)), mx::array(4.0f)));
}

} // namespace omni_common
