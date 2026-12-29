// SPDX-License-Identifier: Apache-2.0
// FireRedTTS3 flow-matching side path: PatchEncoder (CLS + bidirectional
// attention with traditional RoPE), DiT (9-way AdaLN + Conv1d/Mish + Euler CFG
// sampler), and conditioning/stop projection heads.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "common/layers.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace firered_tts3 {

struct SidePathConfig {
  int hidden_size = 2048;
  int redae_dim = 64;
  int patch_size = 4;
  int num_history_patches = 2;

  int patch_encoder_hidden_size = 1024;
  int patch_encoder_mlp_ratio = 4;
  int patch_encoder_depth = 8;
  int patch_encoder_num_heads = 16;

  int dit_hidden_size = 1024;
  int dit_mlp_ratio = 3;
  int dit_depth = 11;
  int dit_num_heads = 16;
  int dit_in_channels = 1088;
  int dit_time_freq_dim = 256;
  int dit_conv_kernel_size = 3;

  std::optional<int> spk_in_dim = std::nullopt;
  float redae_scale = 0.4f;

  static SidePathConfig FromJson(const nlohmann::json &config);

  void Validate() const;
  int HistoryLength() const { return num_history_patches * patch_size; }
  int PatchEncoderHeadDim() const {
    return patch_encoder_hidden_size / patch_encoder_num_heads;
  }
  int DitHeadDim() const { return dit_hidden_size / dit_num_heads; }
  int ConditioningDim() const { return dit_in_channels - redae_dim; }
};

// Reshapes PyTorch side-path weights for MLX: every DiT Conv1d weight [out, in,
// kernel] becomes a linear one [out, kernel * in], so that it runs as a GEMM
// or quantized matmul, and every attention's to_q, to_k and to_v become one
// to_qkv.
omni_common::WeightMap PrepareSidePathWeights(omni_common::WeightMap weights);

// Cosine timestep knots t_span[i] = 1 - cos(0.5 * pi * i / n_timesteps),
// length n_timesteps + 1.
std::vector<float> CosineTimestepSpan(int n_timesteps);

class PatchEncoder {
public:
  PatchEncoder(const omni_common::Checkpoint &checkpoint, SidePathConfig config,
               std::string prefix = "patch_encoder");

  // Aggregates [batch, length, redae_dim] (length divisible by patch_size)
  // into [batch, length / patch_size, hidden_size] via prepended CLS token.
  mlx::core::array Encode(const mlx::core::array &latents) const;

private:
  std::string Name(const std::string &suffix) const;
  mlx::core::array Block(const mlx::core::array &x, int block_index) const;

  const omni_common::Checkpoint &checkpoint_;
  SidePathConfig config_;
  std::string prefix_;
  mlx::core::Dtype input_dtype_;
  bool has_in_proj_ = false;
};

// The cosine schedule and every Euler step's AdaLN modulations, computed once
// per request instead of once per patch.
struct FlowSchedule {
  std::vector<float> t_span;
  // [steps, dit_depth, 1, 9 * dit_hidden_size].
  mlx::core::array block_modulations;
  // [steps, 2 * dit_hidden_size], for final_layer.
  mlx::core::array final_modulation;

  int steps() const { return static_cast<int>(t_span.size()) - 1; }
};

class DiT {
public:
  DiT(const omni_common::Checkpoint &checkpoint, SidePathConfig config,
      std::string prefix = "dit");
  DiT(const DiT &) = delete;
  DiT &operator=(const DiT &) = delete;

  // Precomputes cosine timestep knots and every block's AdaLN modulations for
  // n_timesteps Euler integration steps.
  FlowSchedule PrecomputeSchedule(int n_timesteps) const;

  // Integrates initial_noise [batch, patch_size, redae_dim] after
  // history_latents [batch, HistoryLength(), redae_dim] under conditioning
  // [batch, HistoryLength() + patch_size, ConditioningDim()] in float32 Euler
  // steps with classifier-free guidance, which guidance_scale 0 skips; returns
  // [batch, patch_size, redae_dim] in float32.
  mlx::core::array SamplePatch(const mlx::core::array &history_latents,
                               const mlx::core::array &initial_noise,
                               const mlx::core::array &conditioning,
                               const FlowSchedule &schedule,
                               float guidance_scale) const;

private:
  std::string Name(const std::string &suffix) const;
  mlx::core::array TimestepEmbedding(const mlx::core::array &timesteps) const;
  mlx::core::array Block(const mlx::core::array &x,
                         const mlx::core::array &modulation,
                         int block_index) const;
  mlx::core::array FinalLayer(const mlx::core::array &x,
                              const mlx::core::array &modulation) const;
  mlx::core::array
  ForwardWithModulations(const mlx::core::array &x,
                         const std::vector<mlx::core::array> &block_modulations,
                         const mlx::core::array &final_modulation) const;
  mlx::core::array EulerStepImpl(
      const mlx::core::array &history_fp32, const mlx::core::array &patch_state,
      const mlx::core::array &cond_fp32, const mlx::core::array &zero_cond,
      const mlx::core::array &step_block_mods,
      const mlx::core::array &step_final_mod, const mlx::core::array &dt,
      const std::optional<mlx::core::array> &cfg_scale) const;

  using CompiledFn = std::function<std::vector<mlx::core::array>(
      const std::vector<mlx::core::array> &)>;

  const omni_common::Checkpoint &checkpoint_;
  SidePathConfig config_;
  std::string prefix_;
  mlx::core::Dtype input_dtype_;
  mlx::core::array sin_frequencies_;
  CompiledFn compiled_cfg_step_;
  CompiledFn compiled_nocfg_step_;
};

class SidePathHeads {
public:
  SidePathHeads(const omni_common::Checkpoint &checkpoint,
                SidePathConfig config);

  // Projects backbone conditioning window [batch, patches, hidden_size]
  // through dit_head, repeats each patch patch_size times, and concatenates
  // projected speaker_dit_embedding [batch, spk_in_dim] when spk_in_dim is set.
  mlx::core::array ProjectDitConditioning(
      const mlx::core::array &backbone_window,
      const std::optional<mlx::core::array> &speaker_dit_embedding =
          std::nullopt) const;

  mlx::core::array
  ProjectSpeakerForLlm(const mlx::core::array &speaker_embedding) const;
  mlx::core::array
  ProjectSpeakerForDit(const mlx::core::array &speaker_embedding) const;

  // Evaluates sigmoid(stop_head(last_hidden)) in float32.
  float StopProbability(const mlx::core::array &last_hidden) const;

private:
  const omni_common::Checkpoint &checkpoint_;
  SidePathConfig config_;
  mlx::core::Dtype dit_head_dtype_;
  mlx::core::Dtype stop_head_dtype_;
  std::optional<mlx::core::Dtype> spk_llm_dtype_;
  std::optional<mlx::core::Dtype> spk_dit_dtype_;
};

} // namespace firered_tts3
