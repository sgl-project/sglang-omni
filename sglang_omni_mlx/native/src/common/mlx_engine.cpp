// SPDX-License-Identifier: Apache-2.0
#include "common/engine.h"
#include "common/layers.h"
#include "mlx/mlx.h"

#if defined(_WIN32)
#include <stdexcept>
#include <string>
#include <variant>

#include "mlx/backend/gpu/device_info.h"
#endif

namespace omni_server {

namespace mx = mlx::core;

// note (Jiaxin Deng): MLX itself would fail later with an unrelated error.
void RequireGpu() {
#if !defined(__APPLE__)
  if (mlx::core::gpu::device_count() == 0) {
    throw std::runtime_error("no usable NVIDIA GPU: none found, or its driver "
                             "is missing or older than CUDA 13's");
  }
  const auto &info = mlx::core::gpu::device_info(0);
  const size_t major = std::get<size_t>(info.at("compute_capability_major"));
  const size_t minor = std::get<size_t>(info.at("compute_capability_minor"));
  if (major * 10 + minor < 75) {
    throw std::runtime_error(
        "no usable NVIDIA GPU: compute capability " + std::to_string(major) +
        "." + std::to_string(minor) + ", CUDA 13 needs 7.5 (Turing) or newer");
  }
#endif
}

void ReleaseUnusedMemory() {
  // Note (khazic): a decode keeps MLX's buffer cache, since freeing every
  // step's buffers slows each token; an idle server returns it, so it
  // holds only the model. The synchronize lets the step a decode queued
  // before it stopped return its buffers first.
  mx::synchronize();
  mx::clear_cache();
}

void SetCacheLimit(size_t byte_count) { mx::set_cache_limit(byte_count); }

void LoadFullPrecision() { omni_common::SetLoadTimeQuantization(false); }

} // namespace omni_server
