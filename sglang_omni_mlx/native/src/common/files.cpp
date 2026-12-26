// SPDX-License-Identifier: Apache-2.0
#include "common/files.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace omni_common {

std::string ReadFile(const std::filesystem::path &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot read " + path.string());
  } else {
  }
  std::ostringstream contents;
  contents << stream.rdbuf();
  return contents.str();
}

nlohmann::json ReadJson(const std::filesystem::path &path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("cannot read " + path.string());
  } else {
  }
  return nlohmann::json::parse(stream);
}

} // namespace omni_common
