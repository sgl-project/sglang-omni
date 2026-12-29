// SPDX-License-Identifier: Apache-2.0
#include "kv_cache.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace omni_executorch {
namespace {

constexpr int kVectorsPerRow =
    KvCache::kHeadSize * sizeof(uint16_t) / sizeof(uint4);

// The active prefix grows from the front, the spare prefix from the back.
// Expansion only moves the spare prefix, whose indices count from the end.
__global__ void ExchangeCacheRows(uint4 *cache, int rows, int capacity,
                                  int old_capacity) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = index / kVectorsPerRow;
  if (row >= rows) {
    return;
  }
  const int group = blockIdx.y / KvCache::kHeadsPerGroup;
  auto *head =
      cache + (blockIdx.y * KvCache::kRows + group * KvCache::kRowsPerGroup) *
                  kVectorsPerRow;
  const int column = index % kVectorsPerRow;
  const int end = (capacity - 1 - row) * kVectorsPerRow + column;
  if (old_capacity) {
    head[end] = head[(old_capacity - 1 - row) * kVectorsPerRow + column];
  } else {
    const uint4 value = head[index];
    head[index] = head[end];
    head[end] = value;
  }
}

} // namespace

void KvCache::ExchangeRows(int rows, int old_capacity) {
  if (rows == 0) {
    return;
  }
  constexpr int threads = 256;
  const dim3 grid((rows * kVectorsPerRow + threads - 1) / threads,
                  kTensors * kHeads);
  ExchangeCacheRows<<<grid, threads, 0, cudaStreamPerThread>>>(
      reinterpret_cast<uint4 *>(base_), rows, Capacity(), old_capacity);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

} // namespace omni_executorch
