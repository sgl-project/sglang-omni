// SPDX-License-Identifier: Apache-2.0
// Silero VAD's chunks, and the speech segments their probabilities make.
#pragma once

#include <vector>

namespace silero_vad {

inline constexpr int kSampleRate = 16000;
inline constexpr int kChunkSamples = 512;
inline constexpr int kContextSamples = 64;

struct Timestamp {
  long start = 0;
  long end = 0;
};

struct TimestampOptions {
  float threshold = 0.5f;
  int min_speech_ms = 250;
  int min_silence_ms = 100;
  int speech_pad_ms = 30;
};

// Speech segments from per-chunk probabilities, as Swift probsToTimestamps.
std::vector<Timestamp>
ProbabilitiesToTimestamps(const std::vector<float> &probabilities,
                          long sample_count, const TimestampOptions &options);

} // namespace silero_vad
