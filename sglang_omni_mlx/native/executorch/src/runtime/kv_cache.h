// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <executorch/backends/cuda/runtime/external_storage.h>

namespace omni_executorch {

// The published Qwen and MOSS decoders have the same BF16 KV layout.
// Each head has a fixed stride of 6144 rows even in a short recording.
class KvCache {
public:
  static constexpr int kRows = 6144;
  static constexpr int kHeads = 8;
  static constexpr int kHeadSize = 128;
  static constexpr int kDecoderLayers = 28;
  static constexpr int kDraftLayers = 5;
  static constexpr int kTensors = 2 * (kDecoderLayers + kDraftLayers);
  static constexpr int kGroups = 6;
  static constexpr int kRowsPerGroup = kRows / kGroups;
  static constexpr int kHeadsPerGroup = kTensors / kGroups * kHeads;

  KvCache() = default;
  KvCache(const KvCache &) = delete;
  KvCache &operator=(const KvCache &) = delete;
  ~KvCache();

  executorch::backends::cuda::ExternalStorages Allocate();
  int Capacity() const { return blocks_ * kRowsPerGroup; }
  void Reserve(int rows, int spare_rows);
  void Exchange(int filled_rows);
  void ReleaseAfterFinal();

private:
  static constexpr size_t kRowBytes = kHeadSize * sizeof(uint16_t);
  static constexpr size_t kTensorBytes = kHeads * kRows * kRowBytes;
  static constexpr size_t kBlockBytes = kHeadsPerGroup * kRows * kRowBytes;
  // The last group's displaced tensor ends beyond the last full block.
  static constexpr size_t kTailBytes = 2 * 1024 * 1024;
  static constexpr size_t kTotalBytes = kGroups * kBlockBytes + kTailBytes;
  static_assert(kTensors % kGroups == 0);
  static_assert((kGroups - 1) * kRowsPerGroup * kRowBytes <= kTailBytes);

  void Map(int group, int block);
  void Grow(int blocks);
  void ExchangeRows(int rows, int old_capacity);

  CUdeviceptr base_ = 0;
  CUmemAllocationProp properties_{};
  CUmemAccessDesc access_{};
  std::array<CUmemGenericAllocationHandle, kGroups + 1> handles_{};
  std::array<int, kGroups + 1> mapping_{};
  int blocks_ = 0;
};

} // namespace omni_executorch
