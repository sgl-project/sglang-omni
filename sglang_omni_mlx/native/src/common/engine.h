// SPDX-License-Identifier: Apache-2.0
// What each inference engine defines for the servers it runs: MLX in
// mlx_engine.cpp, ExecuTorch in executorch/src/engine.cpp.
#pragma once

#include <cstddef>

namespace omni_server {

// Throws std::runtime_error on a machine the engine cannot run on.
void RequireGpu();
// Gives back the memory that is only kept to make later work faster.
void ReleaseUnusedMemory();
// Bounds the memory kept to make later work faster.
void SetCacheLimit(size_t byte_count);
// Models load their weights as stored, without quantizing them; throws
// std::invalid_argument when the engine cannot.
void LoadFullPrecision();

} // namespace omni_server
