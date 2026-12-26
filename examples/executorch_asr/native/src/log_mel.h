// SPDX-License-Identifier: Apache-2.0
// Whisper's log-mel spectrogram on the CPU, which only computes what is new in
// a growing recording.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace executorch_asr {

constexpr int kSampleRate = 16000;
constexpr int kHopSamples = 160;

class LogMel {
public:
  LogMel(int mel_bins, int max_frames);

  // Computes the spectrogram of samples, followed by silence up to
  // padded_count, and returns how many of the first frames are as in the
  // previous call.
  int Update(const float *samples, size_t sample_count, size_t padded_count);

  // The loudest value of the last spectrogram, which its scale depends on.
  float peak() const { return peak_; }

  // Writes frames from first_frame on as bfloat16 [mel_bins, frame_count],
  // scaled as Whisper expects; frames after the last one are zero.
  void Write(int first_frame, int frame_count, uint16_t *output) const;

private:
  struct Filter {
    int first_frequency = 0;
    std::vector<float> weights;
  };

  void ComputeFrames(const float *samples, size_t sample_count,
                     size_t padded_count, int first_frame, int frame_count);

  const int mel_bins_;
  const int max_frames_;
  std::vector<Filter> filters_;
  std::vector<float> window_;
  std::vector<float> samples_;
  // Unscaled values [mel_bins, max_frames], and the loudest one of each frame.
  std::vector<float> values_;
  std::vector<float> frame_peaks_;
  int frame_count_ = 0;
  float peak_ = 0;
  std::vector<float> windowed_;
  std::vector<float> spectrum_;
  std::vector<float> power_;
};

// How many of the first samples are the same in both recordings.
size_t CommonSampleCount(const float *left, size_t left_count,
                         const float *right, size_t right_count);

} // namespace executorch_asr
