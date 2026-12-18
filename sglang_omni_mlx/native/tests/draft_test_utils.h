// SPDX-License-Identifier: Apache-2.0
// Shared synthetic Qwen3 checkpoint helpers and assertions for native MLX
// speculative decoding unit tests (dflash_draft_test and
// cosyvoice3_dspark_test).
#pragma once

#include <atomic>
#include <filesystem>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/layers.h"
#include "mlx/mlx.h"

namespace omni_test {

inline void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  } else {
  }
}

inline std::string FormatTokens(const std::vector<int> &tokens) {
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (i > 0) {
      out << ", ";
    } else {
    }
    out << tokens[i];
  }
  out << "]";
  return out.str();
}

inline void RequireTokensEqual(const std::vector<int> &actual,
                               const std::vector<int> &expected,
                               std::string_view label) {
  if (actual != expected) {
    throw std::runtime_error(std::string(label) + ": got tokens " +
                             FormatTokens(actual) + ", expected " +
                             FormatTokens(expected));
  } else {
  }
}

class TempDir {
public:
  explicit TempDir(std::string_view prefix, std::string_view tag) {
    static std::atomic<int> counter{0};
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + std::string(tag) + "_" +
             std::to_string(counter.fetch_add(1)));
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;

  const std::filesystem::path &path() const { return path_; }

private:
  std::filesystem::path path_;
};

inline mlx::core::array
RandomMatrix(std::mt19937 &rng, const mlx::core::Shape &shape, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  size_t count = 1;
  for (int dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  std::vector<float> values(count);
  for (float &v : values) {
    v = dist(rng);
  }
  return mlx::core::array(values.data(), shape, mlx::core::float32);
}

inline mlx::core::array NormWeights(std::mt19937 &rng, int size) {
  std::uniform_real_distribution<float> dist(0.8f, 1.2f);
  std::vector<float> values(static_cast<size_t>(size));
  for (float &v : values) {
    v = dist(rng);
  }
  return mlx::core::array(values.data(), {size}, mlx::core::float32);
}

struct Qwen3LayerShape {
  int num_layers = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int attention_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  bool has_qk_norm = true;
};

inline void AddQwen3Layers(omni_common::WeightMap &weights, std::mt19937 &rng,
                           const std::string &prefix_root,
                           const Qwen3LayerShape &shape, float weight_scale) {
  for (int layer = 0; layer < shape.num_layers; ++layer) {
    const std::string prefix = (prefix_root.empty() ? "" : prefix_root + ".") +
                               "layers." + std::to_string(layer);
    weights.emplace(prefix + ".input_layernorm.weight",
                    NormWeights(rng, shape.hidden_size));
    weights.emplace(prefix + ".post_attention_layernorm.weight",
                    NormWeights(rng, shape.hidden_size));
    weights.emplace(prefix + ".self_attn.q_proj.weight",
                    RandomMatrix(rng,
                                 {shape.attention_heads * shape.head_dim,
                                  shape.hidden_size},
                                 weight_scale));
    weights.emplace(
        prefix + ".self_attn.k_proj.weight",
        RandomMatrix(rng, {shape.kv_heads * shape.head_dim, shape.hidden_size},
                     weight_scale));
    weights.emplace(
        prefix + ".self_attn.v_proj.weight",
        RandomMatrix(rng, {shape.kv_heads * shape.head_dim, shape.hidden_size},
                     weight_scale));
    weights.emplace(prefix + ".self_attn.o_proj.weight",
                    RandomMatrix(rng,
                                 {shape.hidden_size,
                                  shape.attention_heads * shape.head_dim},
                                 weight_scale));
    if (shape.has_qk_norm) {
      weights.emplace(prefix + ".self_attn.q_norm.weight",
                      NormWeights(rng, shape.head_dim));
      weights.emplace(prefix + ".self_attn.k_norm.weight",
                      NormWeights(rng, shape.head_dim));
    } else {
    }
    weights.emplace(prefix + ".mlp.gate_proj.weight",
                    RandomMatrix(rng,
                                 {shape.intermediate_size, shape.hidden_size},
                                 weight_scale));
    weights.emplace(prefix + ".mlp.up_proj.weight",
                    RandomMatrix(rng,
                                 {shape.intermediate_size, shape.hidden_size},
                                 weight_scale));
    weights.emplace(prefix + ".mlp.down_proj.weight",
                    RandomMatrix(rng,
                                 {shape.hidden_size, shape.intermediate_size},
                                 weight_scale));
  }
}

} // namespace omni_test
