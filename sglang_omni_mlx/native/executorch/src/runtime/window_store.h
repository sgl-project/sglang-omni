// SPDX-License-Identifier: Apache-2.0
// Encoded audio windows that stay in GPU memory, so that a recording which
// grows, or is transcribed again, does not encode them again.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "runtime/programs.h"

namespace omni_executorch {

struct EncodedWindow {
  // Rows of bfloat16 in GPU memory.
  void *rows = nullptr;
  int row_count = 0;
  // Never given to a window of other audio.
  int64_t id = 0;
};

class WindowStore {
public:
  // Holds the slot_count windows that were used last, which must be more than
  // one prompt has.
  WindowStore(int slot_count, size_t window_bytes);

  // The window of row_count rows that was encoded from content.
  std::optional<EncodedWindow> Find(std::span<const std::byte> content,
                                    int row_count);
  // A place for the rows of a window encoded from content, which the caller
  // writes.
  EncodedWindow Add(std::span<const std::byte> content, int row_count);
  void Clear();

private:
  struct Slot {
    std::vector<std::byte> content;
    EncodedWindow window;
    int64_t last_use = 0;
  };

  DeviceMemory rows_;
  std::vector<Slot> slots_;
  int64_t use_count_ = 0;
};

} // namespace omni_executorch
