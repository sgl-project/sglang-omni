// SPDX-License-Identifier: Apache-2.0
// The encoder program of an exported folder and the windows it has encoded.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "runtime/programs.h"
#include "runtime/window_store.h"

namespace omni_executorch {

struct MelWindow {
  // Bfloat16 [mel_bins, frames].
  std::vector<uint16_t> mel;
  // The rows of audio in it; what the encoder returns after them is dropped.
  int row_count = 0;
};

struct EncodedAudio {
  std::vector<EncodedWindow> windows;
  int row_count = 0;
  // Of row_count, those that an earlier call encoded.
  int reused_row_count = 0;

  void Add(const EncodedWindow &window, bool is_reused);
};

class WindowEncoder {
public:
  // takes_row_counts says whether the encode methods have the number of rows
  // of each window as their second input.
  WindowEncoder(const std::filesystem::path &directory,
                const nlohmann::json &settings, int mel_bins,
                int frames_per_window, int rows_per_window,
                bool takes_row_counts);

  Program &program() { return program_; }

  // Appends the encoded windows to audio.
  void Encode(const std::vector<MelWindow> &windows, EncodedAudio &audio);
  // As Encode for one window of any number of frames, with a method that takes
  // other_inputs after the mel.
  void
  EncodeWith(const std::string &method, const MelWindow &window,
             const std::vector<executorch::extension::TensorPtr> &other_inputs,
             EncodedAudio &audio);

private:
  // Writes the rows of the windows to their places in the store.
  void EncodeNew(const std::vector<const MelWindow *> &windows,
                 const std::vector<EncodedWindow> &encoded);
  void CopyRows(const EncodedWindow &window,
                const executorch::aten::Tensor &rows, int first_row);

  const int hidden_size_;
  const int windows_per_run_;
  const int mel_bins_;
  const int frames_per_window_;
  const int rows_per_window_;
  const bool takes_row_counts_;
  Program program_;
  WindowStore store_;
  PinnedMemory host_mel_;
  DeviceMemory mel_;
  DeviceMemory row_counts_;
};

} // namespace omni_executorch
