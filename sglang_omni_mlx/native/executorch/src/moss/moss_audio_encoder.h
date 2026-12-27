// SPDX-License-Identifier: Apache-2.0
// MOSS-Transcribe-Diarize's audio in windows of 30 s, the last of which needs
// less time the shorter its audio is.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "runtime/log_mel.h"
#include "runtime/programs.h"
#include "runtime/window_encoder.h"

namespace moss {

class MossAudioEncoder {
public:
  MossAudioEncoder(const std::filesystem::path &directory,
                   const nlohmann::json &settings);

  omni_executorch::EncodedAudio Encode(const std::vector<float> &samples);

private:
  // The method and its inputs for a window whose silence starts after
  // dense_frames of the encoder's 1500: it only computes one of every few
  // frames of the silence, and attends to it as if it were all of them.
  struct ThinnedWindow {
    std::string method;
    // A method of a fixed shape takes no other number of audio frames.
    bool is_fixed = false;
    int dense_frames = 0;
    int mel_frames = 0;
    int kept_frames = 0;
    omni_executorch::DeviceMemory sources;
    omni_executorch::DeviceMemory positions;
    omni_executorch::DeviceMemory log_counts;
  };

  static ThinnedWindow
  MakeThinnedWindow(int dense_frames, const std::string &method, bool is_fixed);
  // The inputs of the window's method after the mel.
  std::vector<executorch::extension::TensorPtr>
  ThinnedInputs(const ThinnedWindow &window, int audio_frames) const;
  void ChooseThinnedWindows(const std::vector<int> &fixed_frames);
  std::vector<uint16_t> Mel(const float *samples, size_t sample_count,
                            int frame_count);

  // The longest audio of a thinned window.
  const int short_rows_;
  omni_executorch::LogMel log_mel_;
  omni_executorch::WindowEncoder encoder_;
  // 0, 1, 2, ...
  omni_executorch::DeviceMemory numbers_;
  // By the number of dense frames.
  std::map<int, ThinnedWindow> thinned_windows_;
};

} // namespace moss
