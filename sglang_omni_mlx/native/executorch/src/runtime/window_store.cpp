// SPDX-License-Identifier: Apache-2.0
#include "runtime/window_store.h"

#include <algorithm>
#include <cstring>

namespace omni_executorch {

WindowStore::WindowStore(int slot_count, size_t window_bytes)
    : rows_(AllocateOnDevice(slot_count * window_bytes)), slots_(slot_count) {
  for (int i = 0; i < slot_count; ++i) {
    slots_[i].window.rows =
        static_cast<std::byte *>(rows_.get()) + i * window_bytes;
  }
}

std::optional<EncodedWindow>
WindowStore::Find(std::span<const std::byte> content, int row_count) {
  const auto slot =
      std::find_if(slots_.begin(), slots_.end(), [&](const Slot &candidate) {
        return candidate.window.row_count == row_count &&
               candidate.content.size() == content.size() &&
               std::memcmp(candidate.content.data(), content.data(),
                           content.size()) == 0;
      });
  if (slot == slots_.end()) {
    return std::nullopt;
  } else {
    slot->last_use = ++use_count_;
    return slot->window;
  }
}

EncodedWindow WindowStore::Add(std::span<const std::byte> content,
                               int row_count) {
  Slot &slot = *std::min_element(slots_.begin(), slots_.end(),
                                 [](const Slot &left, const Slot &right) {
                                   return left.last_use < right.last_use;
                                 });
  slot.content.assign(content.begin(), content.end());
  slot.last_use = ++use_count_;
  slot.window.row_count = row_count;
  slot.window.id = use_count_;
  return slot.window;
}

void WindowStore::Clear() {
  for (Slot &slot : slots_) {
    slot.content.clear();
  }
}

} // namespace omni_executorch
