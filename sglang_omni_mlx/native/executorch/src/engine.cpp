// SPDX-License-Identifier: Apache-2.0
// What common/engine.h asks of an inference engine, on ExecuTorch.
#include "common/engine.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include <executorch/extension/cuda/cuda_allocator.h>

namespace omni_server {

void RequireGpu() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    throw std::runtime_error("no usable NVIDIA GPU: none found, or its driver "
                             "is missing or older than CUDA 13's");
  } else {
  }
  int major = 0;
  int minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
  if (major * 10 + minor < 86) {
    throw std::runtime_error("no usable NVIDIA GPU: compute capability " +
                             std::to_string(major) + "." +
                             std::to_string(minor) +
                             ", the exported programs need 8.6 (RTX 30) or "
                             "newer");
  } else {
  }
}

void ReleaseUnusedMemory() {
  executorch::extension::cuda::CudaAllocator::release_cached_memory(0);
}

// The programs' memory is planned when they are exported.
void SetCacheLimit(size_t) {}

void LoadFullPrecision() {
  throw std::invalid_argument(
      "exported programs only have the precision of their export");
}

} // namespace omni_server
