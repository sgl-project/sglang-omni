// SPDX-License-Identifier: Apache-2.0
// WAV and PCM bytes, and silence detection.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace omni_common {

inline constexpr int kSampleRate = 16000;

// Mono PCM16 or float32 WAV at sample_rate to float32 samples; throws
// std::invalid_argument for anything else.
std::vector<float> DecodeWav(std::string_view wav_bytes,
                             int sample_rate = kSampleRate);
// Samples as 16-bit little-endian PCM, clipped to [-1, 1] and scaled by
// 32767 as the CUDA server's encode_pcm does.
std::string Pcm16Bytes(const std::vector<float> &samples);
// A 16-bit WAV file around PCM bytes, channels interleaved.
std::string WavBytes(const std::string &pcm, int sample_rate,
                     int channel_count = 1);

bool PeakIsSilent(const float *samples, size_t sample_count,
                  float peak_threshold);

} // namespace omni_common
