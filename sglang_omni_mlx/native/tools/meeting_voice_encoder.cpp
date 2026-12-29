// SPDX-License-Identifier: Apache-2.0
// One process per meeting. Voxt pipes the verified ONNX bytes followed by
// length-prefixed 16 kHz mono PCM16 groups. Only the caller gets the vectors.
#include "common/campplus.h"
#include "mlx/memory.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <unistd.h>

namespace mx = mlx::core;

int main() {
  if (isatty(STDIN_FILENO) || isatty(STDOUT_FILENO)) {
    return 2;
  }
  try {
    mx::set_default_device(mx::Device::cpu);
    // Different group lengths otherwise retain many sizes of idle buffers.
    mx::set_cache_limit(64 * 1024 * 1024);
    std::string model(28281164, '\0');
    if (!std::cin.read(model.data(), model.size())) {
      return 1;
    }
    omni_common::CamPlusEncoder encoder(
        omni_common::SpeakerCamPlusWeights(model));
    // The parsed tensors own their data. Drop the serialized ONNX copy.
    std::string().swap(model);
    while (std::cin.peek() != EOF) {
      uint32_t n = 0;
      if (!std::cin.read(reinterpret_cast<char *>(&n), sizeof(n)) ||
          n < 2 * 16000 || n > 12 * 16000) {
        return 1;
      }
      std::vector<int16_t> pcm(n);
      if (!std::cin.read(reinterpret_cast<char *>(pcm.data()),
                         n * sizeof(int16_t))) {
        return 1;
      }
      std::vector<float> samples(pcm.begin(), pcm.end());
      for (auto &sample : samples) {
        sample /= 32768.0f;
      }
      auto embedding = encoder.Embed(samples);
      mx::eval(embedding);
      if (embedding.size() != 192 || embedding.dtype() != mx::float32) {
        return 1;
      }
      const float *data = embedding.data<float>();
      for (int i = 0; i < 192; ++i) {
        if (!std::isfinite(data[i])) {
          return 1;
        }
      }
      if (!std::cout.write(reinterpret_cast<const char *>(data),
                           192 * sizeof(float))) {
        return 1;
      }
    }
    return std::cin.bad() ? 1 : 0;
  } catch (const std::exception &) {
    return 1;
  }
}
