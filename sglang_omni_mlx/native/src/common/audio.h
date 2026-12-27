// SPDX-License-Identifier: Apache-2.0
// Mel filters and Whisper features on MLX.
#pragma once

#include <vector>

#include "common/wav.h"
#include "mlx/mlx.h"

namespace omni_common {

inline constexpr int kHopLength = 160;
inline constexpr int kFftSize = 400;
inline constexpr int kMelBinCount = 128;
// Log-mel floor and the dynamic range kept below the loudest bin.
inline constexpr float kLogMelFloor = 1e-10f;
inline constexpr float kLogMelDynamicRange = 8.0f;

// Slaney-scale, Slaney-normalized filters [fft_size / 2 + 1, mel_bins] for
// 16 kHz audio, built in float32 in the same order as Voxt's Swift front end.
const std::vector<float> &MelFilterBank(int mel_bin_count = kMelBinCount,
                                        int fft_size = kFftSize);
const std::vector<float> &PeriodicHannWindow();

// A centered STFT's final frame: Whisper's processor drops it, Voxt's Swift
// front end keeps it.
enum class FinalStftFrame { kDropped, kKept };
// Whisper-style log-mel in float32 on MLX, [mel_bins, frames].
mlx::core::array LogMel(const std::vector<float> &samples,
                        FinalStftFrame final_frame);

// Whisper's fixed 30 s encoder window.
inline constexpr int kWhisperWindowSampleCount = 30 * kSampleRate;

// Whisper log-mel of one window, zero padded to window_sample_count (a
// multiple of the hop), [frames, mel_bins].
// Note (Dayuxiaoshui): the floor is taken per window, not over the recording,
// because the reference extracts each 30 s window on its own.
mlx::core::array
WhisperWindowFeatures(const float *samples, int sample_count, int mel_bin_count,
                      int window_sample_count = kWhisperWindowSampleCount);

} // namespace omni_common
