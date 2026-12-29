// SPDX-License-Identifier: Apache-2.0
// Exercise the decoder's actual mappings and exchange kernel without a model.
#include "runtime/kv_cache.h"
#include "runtime/programs.h"

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace omni_executorch;

int main() {
  CheckCuda(cudaSetDevice(0));
  KvCache cache;
  const auto buffers = cache.Allocate();
  constexpr size_t words =
      KvCache::kHeadSize * sizeof(uint16_t) / sizeof(uint32_t);
  constexpr size_t bytes = words * sizeof(uint32_t);
  constexpr size_t pitch = KvCache::kRows * bytes;
  const auto first_rows =
      AllocatePinned(buffers.size() * KvCache::kHeads * bytes);
  auto *first = static_cast<uint32_t *>(first_rows.get());

  // Capture reads of all 66 tensors once. Remapping must preserve their
  // addresses.
  cudaGraph_t graph;
  cudaGraphExec_t replay;
  CheckCuda(cudaStreamBeginCapture(cudaStreamPerThread,
                                   cudaStreamCaptureModeThreadLocal));
  size_t offset = 0;
  for (const auto &[name, buffer] : buffers) {
    CheckCuda(cudaMemcpy2DAsync(first + offset, bytes, buffer.address, pitch,
                                bytes, KvCache::kHeads, cudaMemcpyDeviceToHost,
                                cudaStreamPerThread));
    offset += KvCache::kHeads * words;
  }
  CheckCuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
  CheckCuda(cudaGraphInstantiate(&replay, graph, 0));

  for (const int rows : {1024, 3072, 6144, 1024, 6144}) {
    const bool shrink = rows < cache.Capacity();
    if (shrink) {
      cache.ReleaseAfterFinal();
    }
    cache.Reserve(rows, 0);
    if (cache.Capacity() != rows) {
      throw std::runtime_error("Unexpected KV capacity");
    }
    // Fill every row with a unique pattern so even partial aliasing is visible.
    std::vector<uint32_t> values(KvCache::kHeads * rows * words);
    uint32_t start = 0;
    for (const auto &[name, buffer] : buffers) {
      std::iota(values.begin(), values.end(), start);
      CheckCuda(cudaMemcpy2D(buffer.address, pitch, values.data(), rows * bytes,
                             rows * bytes, KvCache::kHeads,
                             cudaMemcpyHostToDevice));
      start += values.size();
    }
    cache.Exchange(rows);
    if (!shrink && rows < KvCache::kRows) {
      cache.Reserve(rows + 1, rows / 3);
    }
    CheckCuda(cudaGraphLaunch(replay, cudaStreamPerThread));
    WaitForDevice();
    offset = 0;
    start = 0;
    for (const auto &[name, buffer] : buffers) {
      const auto *address = static_cast<const uint32_t *>(buffer.address);
      const int spare = rows / 3;
      const int active = rows - spare;
      CheckCuda(cudaMemcpy2D(values.data(), rows * bytes, address, pitch,
                             active * bytes, KvCache::kHeads,
                             cudaMemcpyDeviceToHost));
      CheckCuda(cudaMemcpy2D(values.data() + active * words, rows * bytes,
                             address + (cache.Capacity() - spare) * words,
                             pitch, spare * bytes, KvCache::kHeads,
                             cudaMemcpyDeviceToHost));
      for (int head = 0; head < KvCache::kHeads; ++head) {
        for (int row = 0; row < rows; ++row) {
          const auto expected = start + (head * rows + rows - row - 1) * words;
          for (size_t column = 0; column < words; ++column) {
            if (values[(head * rows + row) * words + column] !=
                    expected + column ||
                (row == 0 && first[offset + column] != expected + column)) {
              throw std::runtime_error("Wrong KV row in " + name);
            }
          }
        }
        offset += words;
      }
      start += values.size();
    }
  }
  CheckCuda(cudaGraphExecDestroy(replay));
  CheckCuda(cudaGraphDestroy(graph));
}
