// SPDX-License-Identifier: Apache-2.0
#include "common/audio_chunks.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  } else {
  }
}

void TestQuietestWindow() {
  std::vector<float> samples(40, 1.0f);
  std::fill(samples.begin() + 4, samples.begin() + 8, 0.0f);
  std::fill(samples.begin() + 25, samples.begin() + 29, 0.0f);
  Require(omni_common::QuietestAudioPosition(samples, 20, 35, 4) == 27,
          "the search must not use a quieter window outside its range");
  Require(omni_common::QuietestAudioPosition(samples, 0, 40, 4) == 6,
          "equal minima must select the earliest complete window");
  Require(omni_common::QuietestAudioPosition(samples, 25, 29, 4) == 27,
          "one complete window must return its center");
  std::fill(samples.begin() + 31, samples.begin() + 35, 0.0f);
  Require(omni_common::QuietestAudioPosition(samples, 29, 35, 4) == 33,
          "the final complete window must be included in the search");
  Require(omni_common::QuietestAudioPosition(samples, 0, 4, 3) == 1,
          "an odd window center must round down");
}

void TestDirectCutPreservesRoundedMeanSquareTie() {
  const std::vector<float> samples{4.0f / 32768, 4096.0f / 32768,
                                   10000.0f / 32768, 3.0f / 32768};
  Require(omni_common::QuietestAudioPosition(samples, 0, samples.size(), 3) ==
              1,
          "equal float32 means must select the earlier window even when their "
          "squared sums differ");
}

void TestBackwardQuietCut() {
  std::vector<float> samples(65, 1.0f);
  std::fill(samples.begin() + 26, samples.begin() + 28, 0.5f);
  std::fill(samples.begin() + 30, samples.begin() + 32, 0.0f);
  const auto chunks = omni_common::BoundedEnergyCutChunks(samples, 30, 5, 2, 0);
  Require(chunks.front().second == 27,
          "a quiet cut must precede the cap, even with quieter audio after it");
  Require(chunks.back().second == samples.size(),
          "quiet cuts must retain the tail of the recording");
}

void TestQuietCutMatchesExactPcmEnergy() {
  constexpr size_t sample_rate = 16000;
  constexpr size_t max_chunk_samples = 30 * sample_rate;
  constexpr size_t search_samples = 5 * sample_rate;
  constexpr size_t window_samples = sample_rate / 10;
  constexpr size_t search_start_sample = max_chunk_samples - search_samples;
  constexpr std::uint32_t noise_multiplier = 1664525;
  constexpr std::uint32_t noise_increment = 1013904223;
  std::vector<float> samples(32 * sample_rate);
  std::vector<std::int64_t> squared_pcm_prefix(search_samples + 1);
  std::uint32_t noise_state = 2;
  for (size_t i = 0; i < search_samples; ++i) {
    noise_state = noise_state * noise_multiplier + noise_increment;
    int pcm_sample = static_cast<int>(noise_state >> 16) - 32768;
    if (i >= sample_rate / 4 && i < 2 * sample_rate / 5) {
      pcm_sample = 16;
    } else if (i >= 4 * sample_rate && i < 17 * sample_rate / 4) {
      pcm_sample = 32;
    } else {
    }
    samples[search_start_sample + i] =
        static_cast<float>(pcm_sample) / 32768.0f;
    squared_pcm_prefix[i + 1] =
        squared_pcm_prefix[i] +
        static_cast<std::int64_t>(pcm_sample) * pcm_sample;
  }

  // Exact PCM16 energy from prefix differences, independent of rolling float
  // updates.
  size_t quietest_window_start = 0;
  std::int64_t minimum_energy = squared_pcm_prefix[window_samples];
  for (size_t i = 1; i + window_samples <= search_samples; ++i) {
    const std::int64_t energy =
        squared_pcm_prefix[i + window_samples] - squared_pcm_prefix[i];
    if (energy < minimum_energy) {
      minimum_energy = energy;
      quietest_window_start = i;
    } else {
    }
  }
  const size_t reference_cut_sample =
      search_start_sample + quietest_window_start + window_samples / 2;
  const size_t legacy_cut_sample =
      search_start_sample + 4 * sample_rate + window_samples / 2;
  const size_t direct_cut_sample = omni_common::QuietestAudioPosition(
      samples, search_start_sample, max_chunk_samples, window_samples);
  Require(direct_cut_sample == legacy_cut_sample,
          "direct float32 cut must match the original at sample " +
              std::to_string(legacy_cut_sample) + ", found " +
              std::to_string(direct_cut_sample));
  const auto chunks = omni_common::BoundedEnergyCutChunks(
      samples, max_chunk_samples, search_samples, window_samples, sample_rate);
  Require(chunks.front().second == reference_cut_sample,
          "quiet cut must match exact PCM energy: expected sample " +
              std::to_string(reference_cut_sample) + ", found " +
              std::to_string(chunks.front().second));
}

void TestFlatAudio() {
  const std::vector<float> samples(61, 0.5f);
  const auto chunks = omni_common::BoundedEnergyCutChunks(samples, 30, 5, 2, 0);
  Require(chunks.front().second == 26,
          "an energy tie must choose the first complete window");
  const auto no_search =
      omni_common::BoundedEnergyCutChunks(samples, 30, 2, 2, 0);
  Require(no_search.front().second == 30,
          "without multiple candidate windows the cut must stay at the cap");
}

void TestCoverage() {
  for (const size_t max_samples :
       {size_t{1}, size_t{2}, size_t{17}, size_t{30}}) {
    std::vector<size_t> sample_counts(4 * max_samples + 2);
    std::iota(sample_counts.begin(), sample_counts.end(), size_t{0});
    sample_counts.push_back(41 * max_samples + 7);
    for (const size_t sample_count : sample_counts) {
      const std::vector<float> samples(sample_count, 0.5f);
      for (const size_t min_tail_samples :
           {size_t{0}, max_samples / 3, max_samples / 2}) {
        for (const size_t search_samples :
             {std::max(size_t{1}, max_samples / 3), max_samples}) {
          for (const size_t window_samples : {size_t{1}, search_samples}) {
            const auto chunks = omni_common::BoundedEnergyCutChunks(
                samples, max_samples, search_samples, window_samples,
                min_tail_samples);
            size_t next_sample = 0;
            for (const auto &[start_sample, end_sample] : chunks) {
              Require(start_sample == next_sample &&
                          start_sample < end_sample &&
                          end_sample <= sample_count,
                      "chunks must be contiguous without loss or duplication");
              Require(end_sample - start_sample <= max_samples,
                      "no chunk may exceed the encoder's sample limit");
              next_sample = end_sample;
            }
            Require(next_sample == sample_count,
                    "the final sample must be covered");
            if (sample_count > max_samples) {
              Require(chunks.back().second - chunks.back().first >=
                          min_tail_samples,
                      "the final chunk must retain the requested context");
            } else if (sample_count > 0) {
              Require(chunks.size() == 1 && chunks.front().first == 0 &&
                          chunks.front().second == sample_count,
                      "short audio must remain whole and unpadded");
            } else {
              Require(chunks.empty(), "empty audio must not create a chunk");
            }
          }
        }
      }
    }
  }
}

void TestMinimumTail() {
  std::vector<float> samples(31, 1.0f);
  std::fill(samples.begin() + 19, samples.begin() + 21, 0.5f);
  std::fill(samples.begin() + 26, samples.begin() + 28, 0.0f);
  const auto untailed_chunks =
      omni_common::BoundedEnergyCutChunks(samples, 30, 5, 2, 0);
  Require(untailed_chunks.front().second == 27,
          "without a minimum tail the cut must stay at the quietest window");
  const auto chunks =
      omni_common::BoundedEnergyCutChunks(samples, 30, 5, 2, 10);
  Require(chunks.size() == 2 && chunks.front().second == 20 &&
              chunks.back().first == 20 && chunks.back().second == 31,
          "a short final tail must move the preceding quiet search earlier");
  const auto no_search =
      omni_common::BoundedEnergyCutChunks(samples, 30, 2, 2, 10);
  Require(no_search.front().second == 21 &&
              no_search.back().second - no_search.back().first == 10,
          "a single-window search must still reserve the minimum tail");
}

void TestInvalidCounts() {
  const std::vector<float> samples(10, 0.5f);
  for (const auto &[max_samples, search_samples, window_samples] :
       {std::tuple<size_t, size_t, size_t>{0, 0, 0},
        {5, 0, 1},
        {5, 2, 0},
        {5, 2, 3},
        {5, 6, 1}}) {
    bool rejected = false;
    try {
      omni_common::BoundedEnergyCutChunks(samples, max_samples, search_samples,
                                          window_samples, 0);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    Require(rejected, "invalid chunk counts must fail before planning");
  }
  for (const auto &[max_samples, min_tail_samples] :
       {std::pair<size_t, size_t>{0, 1}, {1, 1}, {5, 3}, {30, 16}}) {
    bool rejected = false;
    try {
      omni_common::BoundedEnergyCutChunks(samples, max_samples, 1, 1,
                                          min_tail_samples);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    Require(rejected, "minimum tails greater than half the cap must fail");
  }
  for (const auto &[start_sample, end_sample, window_samples] :
       {std::tuple<size_t, size_t, size_t>{5, 4, 1},
        {0, 11, 1},
        {0, 10, 0},
        {0, 1, 2},
        {5, 5, 1}}) {
    bool rejected = false;
    try {
      omni_common::QuietestAudioPosition(samples, start_sample, end_sample,
                                         window_samples);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    Require(rejected, "invalid energy windows must fail before reading audio");
  }
}

} // namespace

int main() {
  try {
    TestQuietestWindow();
    TestCoverage();
    TestBackwardQuietCut();
    TestQuietCutMatchesExactPcmEnergy();
    TestDirectCutPreservesRoundedMeanSquareTie();
    TestFlatAudio();
    TestMinimumTail();
    TestInvalidCounts();
    std::cout << "audio chunk tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
