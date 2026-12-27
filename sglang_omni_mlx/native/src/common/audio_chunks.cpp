// SPDX-License-Identifier: Apache-2.0
#include "common/audio_chunks.h"

#include <algorithm>
#include <stdexcept>

namespace omni_common {

size_t QuietestAudioPosition(const std::vector<float> &samples,
                             size_t start_sample, size_t end_sample,
                             size_t window_samples) {
  if (start_sample > end_sample || end_sample > samples.size() ||
      window_samples == 0 || window_samples > end_sample - start_sample) {
    throw std::invalid_argument("the energy window must fit the audio range");
  } else {
  }
  const size_t window_count = end_sample - start_sample - window_samples + 1;
  // Note (XXXXRT666): a float32 rolling sum drifts by more than the gap
  // between quiet windows; float squares are exact in double.
  double window_sum = 0.0;
  for (size_t i = 0; i < window_samples; ++i) {
    const double sample = samples[start_sample + i];
    window_sum += sample * sample;
  }
  double minimum_sum = window_sum;
  size_t minimum_index = 0;
  for (size_t i = 1; i < window_count; ++i) {
    const double leaving = samples[start_sample + i - 1];
    const double entering = samples[start_sample + i + window_samples - 1];
    window_sum += entering * entering - leaving * leaving;
    if (window_sum < minimum_sum) {
      minimum_sum = window_sum;
      minimum_index = i;
    } else {
    }
  }
  return start_sample + minimum_index + window_samples / 2;
}

std::vector<std::pair<size_t, size_t>>
BoundedEnergyCutChunks(const std::vector<float> &samples,
                       size_t max_chunk_samples, size_t search_samples,
                       size_t window_samples, size_t min_tail_samples) {
  if (window_samples == 0 || window_samples > search_samples ||
      search_samples > max_chunk_samples ||
      min_tail_samples > max_chunk_samples / 2) {
    throw std::invalid_argument(
        "chunk counts must satisfy 0 < window <= search <= maximum and "
        "minimum tail <= maximum / 2");
  } else {
  }
  std::vector<std::pair<size_t, size_t>> chunks;
  for (size_t start_sample = 0; start_sample < samples.size();) {
    const size_t end_sample =
        start_sample +
        std::min(max_chunk_samples, samples.size() - start_sample);
    if (end_sample == samples.size()) {
      chunks.emplace_back(start_sample, end_sample);
      break;
    } else {
    }
    const size_t search_end_sample =
        std::min(end_sample, samples.size() - min_tail_samples);
    const size_t search_start_sample =
        search_end_sample -
        std::min(search_samples, search_end_sample - start_sample);
    const size_t cut_sample =
        search_end_sample - search_start_sample > window_samples
            ? std::max(start_sample + 1,
                       QuietestAudioPosition(samples, search_start_sample,
                                             search_end_sample, window_samples))
            : search_end_sample;
    chunks.emplace_back(start_sample, cut_sample);
    start_sample = cut_sample;
  }
  return chunks;
}

} // namespace omni_common
