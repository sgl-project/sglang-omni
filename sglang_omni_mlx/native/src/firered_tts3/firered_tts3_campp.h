// SPDX-License-Identifier: Apache-2.0
// Native loader for FireRedTTS3-Base's 512-dim 3D-Speaker CAM++ speaker
// encoder (campp/campplus_voxceleb.bin PyTorch ZIP archive or .safetensors),
// mapping weights directly to omni_common::CamPlusEncoder.
#pragma once

#include <filesystem>
#include <string_view>

#include "common/campplus.h"
#include "common/layers.h"

namespace firered_tts3 {

// Reads a PyTorch ZIP state_dict archive (uncompressed data.pkl + data/*)
// containing whitelisted tensor storage types (float32, float16, bfloat16,
// float64, int64, int32). Throws std::runtime_error on malformed archives or
// unsupported pickle constructs.
omni_common::WeightMap LoadPyTorchZipStateDict(std::string_view archive_bytes);

// Maps raw 3D-Speaker PyTorch CAM++ state_dict keys (head.*, xvector.*) to
// omni_common::CamPlusEncoder's float32 MLX layout (Conv2d [out, h, w, in],
// Conv1d [out, k, in]).
omni_common::WeightMap
MapPyTorchCamPlusWeights(const omni_common::WeightMap &stored);

// Loads CAM++ weights from <model_directory>/campp/campplus_voxceleb.bin (or
// .safetensors) ready for omni_common::CamPlusEncoder.
omni_common::WeightMap
LoadFireRedCamPlusWeights(const std::filesystem::path &weights_path);

} // namespace firered_tts3
