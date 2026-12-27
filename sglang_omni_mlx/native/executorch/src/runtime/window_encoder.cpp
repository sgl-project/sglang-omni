// SPDX-License-Identifier: Apache-2.0
#include "runtime/window_encoder.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <span>

namespace omni_executorch {

namespace {

// More than the windows of the longest prompt.
constexpr int kStoredWindows = 64;

} // namespace

void EncodedAudio::Add(const EncodedWindow &window, bool is_reused) {
  windows.push_back(window);
  row_count += window.row_count;
  reused_row_count += is_reused ? window.row_count : 0;
}

WindowEncoder::WindowEncoder(const std::filesystem::path &directory,
                             const nlohmann::json &settings, int mel_bins,
                             int frames_per_window, int rows_per_window,
                             bool takes_row_counts)
    : hidden_size_(settings.at("hidden_size")),
      windows_per_run_(settings.at("encoder_windows")), mel_bins_(mel_bins),
      frames_per_window_(frames_per_window), rows_per_window_(rows_per_window),
      takes_row_counts_(takes_row_counts), program_(directory, "encoder"),
      store_(kStoredWindows, static_cast<size_t>(rows_per_window) *
                                 hidden_size_ * sizeof(uint16_t)) {
  const size_t mel_bytes = static_cast<size_t>(windows_per_run_) * mel_bins_ *
                           frames_per_window_ * sizeof(uint16_t);
  host_mel_ = AllocatePinned(mel_bytes);
  mel_ = AllocateOnDevice(mel_bytes);
  row_counts_ = AllocateOnDevice(windows_per_run_ * sizeof(int64_t));
  program_.LoadMethod("encode");
  program_.LoadMethod("encode_one");
}

void WindowEncoder::CopyRows(const EncodedWindow &window,
                             const executorch::aten::Tensor &rows,
                             int first_row) {
  const size_t row_bytes = hidden_size_ * sizeof(uint16_t);
  CopyOnDevice(window.rows,
               static_cast<const std::byte *>(rows.const_data_ptr()) +
                   first_row * row_bytes,
               window.row_count * row_bytes);
}

void WindowEncoder::Encode(const std::vector<MelWindow> &windows,
                           EncodedAudio &audio) {
  std::vector<const MelWindow *> new_windows;
  std::vector<EncodedWindow> new_rows;
  for (const MelWindow &window : windows) {
    const auto content = std::as_bytes(std::span(window.mel));
    const std::optional<EncodedWindow> stored =
        store_.Find(content, window.row_count);
    if (!stored.has_value()) {
      new_windows.push_back(&window);
      new_rows.push_back(store_.Add(content, window.row_count));
    } else {
    }
    audio.Add(stored.has_value() ? *stored : new_rows.back(),
              stored.has_value());
  }
  try {
    EncodeNew(new_windows, new_rows);
  } catch (...) {
    // The store has windows without their rows now.
    store_.Clear();
    throw;
  }
}

void WindowEncoder::EncodeNew(const std::vector<const MelWindow *> &windows,
                              const std::vector<EncodedWindow> &encoded) {
  const size_t window_bytes =
      static_cast<size_t>(mel_bins_) * frames_per_window_ * sizeof(uint16_t);
  for (size_t first = 0; first < windows.size(); first += windows_per_run_) {
    const int count = static_cast<int>(
        std::min<size_t>(windows_per_run_, windows.size() - first));
    // The copy of the run before this one reads the same host memory.
    WaitForDevice();
    std::vector<int64_t> row_counts;
    for (int i = 0; i < count; ++i) {
      const MelWindow &window = *windows[first + i];
      std::memcpy(static_cast<std::byte *>(host_mel_.get()) + i * window_bytes,
                  window.mel.data(), window_bytes);
      row_counts.push_back(window.row_count);
    }
    CopyToDevice(mel_.get(), host_mel_.get(), count * window_bytes);
    std::vector<executorch::extension::TensorPtr> inputs = {
        DeviceTensor(mel_.get(), {count, mel_bins_, frames_per_window_},
                     ElementType::kBfloat16)};
    if (takes_row_counts_) {
      CopyToDevice(row_counts_.get(), row_counts.data(),
                   count * sizeof(int64_t));
      inputs.push_back(
          DeviceTensor(row_counts_.get(), {count}, ElementType::kInt64));
    } else {
    }
    const auto rows =
        program_.Run(count == 1 ? "encode_one" : "encode", inputs);
    for (int i = 0; i < count; ++i) {
      CopyRows(encoded[first + i], rows, i * rows_per_window_);
    }
  }
}

void WindowEncoder::EncodeWith(
    const std::string &method, const MelWindow &window,
    const std::vector<executorch::extension::TensorPtr> &other_inputs,
    EncodedAudio &audio) {
  const auto content = std::as_bytes(std::span(window.mel));
  const std::optional<EncodedWindow> stored =
      store_.Find(content, window.row_count);
  if (stored.has_value()) {
    audio.Add(*stored, true);
  } else {
    WaitForDevice();
    std::memcpy(host_mel_.get(), window.mel.data(), content.size());
    CopyToDevice(mel_.get(), host_mel_.get(), content.size());
    std::vector<executorch::extension::TensorPtr> inputs = {DeviceTensor(
        mel_.get(),
        {1, mel_bins_, static_cast<int>(window.mel.size() / mel_bins_)},
        ElementType::kBfloat16)};
    inputs.insert(inputs.end(), other_inputs.begin(), other_inputs.end());
    const auto rows = program_.Run(method, inputs);
    const EncodedWindow encoded = store_.Add(content, window.row_count);
    CopyRows(encoded, rows, 0);
    audio.Add(encoded, false);
  }
}

} // namespace omni_executorch
