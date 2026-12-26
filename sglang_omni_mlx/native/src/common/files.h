// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <string>

#include "nlohmann/json.hpp"

namespace omni_common {

// A file's bytes; throws std::runtime_error when it cannot be read.
std::string ReadFile(const std::filesystem::path &path);
nlohmann::json ReadJson(const std::filesystem::path &path);

} // namespace omni_common
