// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>

#include "silero_vad/silero_vad.h"

namespace silero_vad {

// The Silero VAD of the last directory asked for, loaded on first use. The old
// model goes before a new one loads, so two never sit in memory together; a
// server keeps one, since Voxt sends the same directory every time.
class SileroVADCache {
public:
  const SileroVAD &Load(const std::string &model_directory) {
    if (model_ == nullptr || model_directory_ != model_directory) {
      model_.reset();
      model_ = std::make_unique<SileroVAD>(model_directory);
      model_directory_ = model_directory;
    } else {
    }
    return *model_;
  }

private:
  std::unique_ptr<SileroVAD> model_;
  std::string model_directory_;
};

} // namespace silero_vad
