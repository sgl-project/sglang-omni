// SPDX-License-Identifier: Apache-2.0
#include "firered_tts3/firered_tts3_dit.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/layers.h"
#include "draft_test_utils.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

namespace mx = mlx::core;
using firered_tts3::CosineTimestepSpan;
using firered_tts3::DiT;
using firered_tts3::PatchEncoder;
using firered_tts3::PrepareSidePathWeights;
using firered_tts3::SidePathConfig;
using firered_tts3::SidePathHeads;
using omni_test::AddLinear;
using omni_test::NormWeights;
using omni_test::RandomMatrix;
using omni_test::Require;
using omni_test::RequireClose;
using omni_test::RequireDiffAbove;
using omni_test::RequireThrows;

void AddAttention(omni_common::WeightMap &weights, std::mt19937 &rng,
                  const std::string &prefix, int hidden_size, float scale) {
  for (const char *projection : {".to_q", ".to_k", ".to_v", ".to_out.0"}) {
    AddLinear(weights, rng, prefix + projection, hidden_size, hidden_size,
              scale);
  }
}

void AddFeedForward(omni_common::WeightMap &weights, std::mt19937 &rng,
                    const std::string &prefix, int hidden_size,
                    int intermediate_size, float scale) {
  AddLinear(weights, rng, prefix + ".ff.0.0", intermediate_size, hidden_size,
            scale);
  AddLinear(weights, rng, prefix + ".ff.2", hidden_size, intermediate_size,
            scale);
}

SidePathConfig
MakeSmallSidePathConfig(std::optional<int> spk_in_dim = std::nullopt) {
  SidePathConfig cfg;
  cfg.hidden_size = 24;
  cfg.redae_dim = 8;
  cfg.patch_size = 4;
  cfg.num_history_patches = 2;

  cfg.patch_encoder_hidden_size = 16;
  cfg.patch_encoder_mlp_ratio = 3;
  cfg.patch_encoder_depth = 2;
  cfg.patch_encoder_num_heads = 4;

  cfg.dit_hidden_size = 16;
  cfg.dit_mlp_ratio = 3;
  cfg.dit_depth = 2;
  cfg.dit_num_heads = 4;
  cfg.spk_in_dim = spk_in_dim;
  cfg.dit_in_channels =
      cfg.redae_dim + cfg.dit_hidden_size + spk_in_dim.value_or(0);
  cfg.dit_time_freq_dim = 16;
  cfg.dit_conv_kernel_size = 3;
  cfg.redae_scale = spk_in_dim.has_value() ? 1.0f : 0.4f;
  return cfg;
}

// Generates PyTorch-layout side-path weights (Conv1d weights are [out, in, k]
// before PrepareSidePathWeights).
omni_common::WeightMap
MakePyTorchSidePathWeights(const SidePathConfig &cfg, uint32_t seed,
                           mx::Dtype dtype = mx::float32) {
  std::mt19937 rng(seed);
  omni_common::WeightMap weights;

  // PatchEncoder weights.
  const int pe_h = cfg.patch_encoder_hidden_size;
  const int pe_mid = pe_h * cfg.patch_encoder_mlp_ratio;
  weights.emplace("patch_encoder.cls_tok",
                  RandomMatrix(rng, {1, 1, pe_h}, 0.4f));
  if (cfg.redae_dim != pe_h) {
    AddLinear(weights, rng, "patch_encoder.in_proj", pe_h, cfg.redae_dim,
              0.25f);
  } else {
  }
  for (int b = 0; b < cfg.patch_encoder_depth; ++b) {
    const std::string p = "patch_encoder.blocks." + std::to_string(b);
    weights.emplace(p + ".norm1.weight", NormWeights(rng, pe_h));
    AddAttention(weights, rng, p + ".attn", pe_h, 0.2f);
    weights.emplace(p + ".norm2.weight", NormWeights(rng, pe_h));
    AddFeedForward(weights, rng, p + ".mlp", pe_h, pe_mid, 0.2f);
  }
  weights.emplace("patch_encoder.out_proj.norm_final.weight",
                  NormWeights(rng, pe_h));
  AddLinear(weights, rng, "patch_encoder.out_proj.linear", cfg.hidden_size,
            pe_h, 0.25f);

  // DiT weights (Conv1d stored in PyTorch [out, in, kernel] layout).
  const int dit_h = cfg.dit_hidden_size;
  const int dit_mid = dit_h * cfg.dit_mlp_ratio;
  const int k = cfg.dit_conv_kernel_size;
  AddLinear(weights, rng, "dit.in_proj", dit_h, cfg.dit_in_channels, 0.2f);
  AddLinear(weights, rng, "dit.t_embedder.time_mlp.0", dit_h,
            cfg.dit_time_freq_dim, 0.2f);
  AddLinear(weights, rng, "dit.t_embedder.time_mlp.2", dit_h, dit_h, 0.2f);
  for (int b = 0; b < cfg.dit_depth; ++b) {
    const std::string p = "dit.blocks." + std::to_string(b);
    weights.emplace(p + ".norm1.weight", NormWeights(rng, dit_h));
    AddAttention(weights, rng, p + ".attn", dit_h, 0.2f);
    weights.emplace(p + ".norm2.weight", NormWeights(rng, dit_h));
    weights.emplace(p + ".conv.block.0.weight",
                    RandomMatrix(rng, {dit_h, dit_h, k}, 0.15f));
    weights.emplace(p + ".conv.block.0.bias",
                    RandomMatrix(rng, {dit_h}, 0.05f));
    weights.emplace(p + ".conv.block.2.weight",
                    RandomMatrix(rng, {dit_h, dit_h, k}, 0.15f));
    weights.emplace(p + ".conv.block.2.bias",
                    RandomMatrix(rng, {dit_h}, 0.05f));
    weights.emplace(p + ".norm3.weight", NormWeights(rng, dit_h));
    AddFeedForward(weights, rng, p + ".mlp", dit_h, dit_mid, 0.2f);
    AddLinear(weights, rng, p + ".adaLN_modulation.1", 9 * dit_h, dit_h, 0.15f);
  }
  AddLinear(weights, rng, "dit.final_layer.adaLN_modulation.1", 2 * dit_h,
            dit_h, 0.15f);
  AddLinear(weights, rng, "dit.final_layer.linear", cfg.redae_dim, dit_h, 0.2f);

  // Side-path heads.
  AddLinear(weights, rng, "dit_head", cfg.dit_hidden_size, cfg.hidden_size,
            0.25f);
  AddLinear(weights, rng, "stop_head", 1, cfg.hidden_size, 0.25f);
  if (cfg.spk_in_dim.has_value()) {
    const int s = *cfg.spk_in_dim;
    AddLinear(weights, rng, "spk_proj_llm", cfg.hidden_size, s, 0.25f);
    AddLinear(weights, rng, "spk_proj_dit", s, s, 0.25f);
  } else {
  }
  for (auto &[name, weight] : weights) {
    weight = mx::astype(weight, dtype);
  }
  return weights;
}

void TestCosineTimestepSpan() {
  const std::vector<float> span = CosineTimestepSpan(10);
  Require(span.size() == 11, "CosineTimestepSpan length mismatch");
  Require(std::fabs(span.front() - 0.0f) < 1e-7f, "t_span[0] must be 0");
  Require(std::fabs(span.back() - 1.0f) < 1e-6f, "t_span[end] must be 1");
  for (size_t i = 0; i + 1 < span.size(); ++i) {
    Require(span[i + 1] > span[i], "t_span must be strictly increasing");
  }
  // Midpoint t=0.5 -> 1 - cos(pi/4) = 1 - sqrt(2)/2.
  const float expected_mid = static_cast<float>(1.0 - std::cos(0.25 * M_PI));
  Require(std::fabs(span[5] - expected_mid) < 1e-6f,
          "CosineTimestepSpan midpoint value mismatch");
}

void TestPatchEncoderAndBidirectionality() {
  const SidePathConfig cfg = MakeSmallSidePathConfig();
  const omni_common::Checkpoint ckpt(
      PrepareSidePathWeights(MakePyTorchSidePathWeights(cfg, 101)),
      nlohmann::json::object());
  const PatchEncoder encoder(ckpt, cfg);

  std::mt19937 rng(102);
  const mx::array latents_b2 = RandomMatrix(rng, {2, 12, cfg.redae_dim}, 0.8f);
  const mx::array encoded_b2 = encoder.Encode(latents_b2);
  mx::eval(encoded_b2);
  Require(encoded_b2.shape() == mx::Shape({2, 3, cfg.hidden_size}),
          "PatchEncoder B=2 output shape mismatch");

  // Batch independence.
  const mx::array row0 =
      encoder.Encode(mx::slice(latents_b2, {0, 0, 0}, {1, 12, cfg.redae_dim}));
  const mx::array row1 =
      encoder.Encode(mx::slice(latents_b2, {1, 0, 0}, {2, 12, cfg.redae_dim}));
  RequireClose(mx::slice(encoded_b2, {0, 0, 0}, {1, 3, cfg.hidden_size}), row0,
               1e-5f, "PatchEncoder batch row 0 vs single");
  RequireClose(mx::slice(encoded_b2, {1, 0, 0}, {2, 3, cfg.hidden_size}), row1,
               1e-5f, "PatchEncoder batch row 1 vs single");

  // Within-patch bidirectionality (last frame of patch 0 affects CLS at pos 0)
  // AND cross-patch independence (patch 1 does not affect patch 0).
  const mx::array single =
      mx::slice(latents_b2, {0, 0, 0}, {1, 12, cfg.redae_dim});
  const mx::array bump_patch0_last =
      mx::concatenate({mx::zeros({1, 3, cfg.redae_dim}, mx::float32),
                       mx::full({1, 1, cfg.redae_dim}, 5.0f, mx::float32),
                       mx::zeros({1, 8, cfg.redae_dim}, mx::float32)},
                      1);
  const mx::array enc_bump0 = encoder.Encode(mx::add(single, bump_patch0_last));
  RequireDiffAbove(mx::slice(enc_bump0, {0, 0, 0}, {1, 1, cfg.hidden_size}),
                   mx::slice(row0, {0, 0, 0}, {1, 1, cfg.hidden_size}), 1e-3f,
                   "PatchEncoder CLS attends bidirectionally to patch tail");
  RequireClose(mx::slice(enc_bump0, {0, 1, 0}, {1, 3, cfg.hidden_size}),
               mx::slice(row0, {0, 1, 0}, {1, 3, cfg.hidden_size}), 0.0f,
               "PatchEncoder patches are independent");

  // Identity in_proj when redae_dim == patch_encoder_hidden_size.
  SidePathConfig id_cfg = cfg;
  id_cfg.redae_dim = id_cfg.patch_encoder_hidden_size;
  id_cfg.dit_in_channels = id_cfg.redae_dim + id_cfg.dit_hidden_size;
  const omni_common::Checkpoint id_ckpt(
      PrepareSidePathWeights(MakePyTorchSidePathWeights(id_cfg, 103)),
      nlohmann::json::object());
  Require(!id_ckpt.Has("patch_encoder.in_proj.weight"),
          "identity patch_encoder.in_proj must not require weights");
  const PatchEncoder id_encoder(id_ckpt, id_cfg);
  const mx::array id_out =
      id_encoder.Encode(RandomMatrix(rng, {1, 8, id_cfg.redae_dim}, 0.5f));
  Require(id_out.shape() == mx::Shape({1, 2, id_cfg.hidden_size}),
          "PatchEncoder identity in_proj shape mismatch");
}

// The inputs of one SamplePatch call.
struct FlowInputs {
  mx::array history;
  mx::array noise;
  mx::array conditioning;
};

FlowInputs MakeFlowInputs(std::mt19937 &rng, const SidePathConfig &cfg) {
  return {RandomMatrix(rng, {1, cfg.HistoryLength(), cfg.redae_dim}, 0.5f),
          RandomMatrix(rng, {1, cfg.patch_size, cfg.redae_dim}, 1.0f),
          RandomMatrix(
              rng,
              {1, cfg.HistoryLength() + cfg.patch_size, cfg.ConditioningDim()},
              0.5f)};
}

mx::array Sample(const DiT &dit, const FlowInputs &inputs, int n_timesteps,
                 float guidance_scale) {
  return dit.SamplePatch(inputs.history, inputs.noise, inputs.conditioning,
                         dit.PrecomputeSchedule(n_timesteps), guidance_scale);
}

void TestNineWayAdaLNOrdering() {
  // Isolate conv vs MLP gates in a 1-block DiT to verify slices 3..5 control
  // MLP and slices 6..8 control ConvBlock (matching dit.py:121-142).
  SidePathConfig cfg = MakeSmallSidePathConfig();
  cfg.dit_depth = 1;
  const int h = cfg.dit_hidden_size;
  std::mt19937 rng(201);
  const FlowInputs inputs = MakeFlowInputs(rng, cfg);

  auto run_with_isolated_branch = [&](bool enable_conv, bool enable_mlp,
                                      int bump_chunk) {
    auto weights = PrepareSidePathWeights(MakePyTorchSidePathWeights(cfg, 202));
    // Zero attention output projection so attention sub-block adds 0.
    weights.insert_or_assign("dit.blocks.0.attn.to_out.0.weight",
                             mx::zeros({h, h}, mx::float32));
    weights.insert_or_assign("dit.blocks.0.attn.to_out.0.bias",
                             mx::zeros({h}, mx::float32));
    if (!enable_conv) {
      weights.insert_or_assign(
          "dit.blocks.0.conv.block.2.weight",
          mx::zeros({h, cfg.dit_conv_kernel_size * h}, mx::float32));
      weights.insert_or_assign("dit.blocks.0.conv.block.2.bias",
                               mx::zeros({h}, mx::float32));
    } else {
    }
    if (!enable_mlp) {
      weights.insert_or_assign(
          "dit.blocks.0.mlp.ff.2.weight",
          mx::zeros({h, h * cfg.dit_mlp_ratio}, mx::float32));
      weights.insert_or_assign("dit.blocks.0.mlp.ff.2.bias",
                               mx::zeros({h}, mx::float32));
    } else {
    }
    // Zero adaLN weight and set deterministic bias with optional bump on chunk.
    weights.insert_or_assign("dit.blocks.0.adaLN_modulation.1.weight",
                             mx::zeros({9 * h, h}, mx::float32));
    std::vector<float> bias(static_cast<size_t>(9 * h), 0.25f);
    if (bump_chunk >= 0) {
      for (int i = 0; i < h; ++i) {
        bias[static_cast<size_t>(bump_chunk * h + i)] += 3.0f;
      }
    } else {
    }
    weights.insert_or_assign("dit.blocks.0.adaLN_modulation.1.bias",
                             mx::array(bias.data(), {9 * h}, mx::float32));
    const omni_common::Checkpoint ckpt(std::move(weights),
                                       nlohmann::json::object());
    const DiT dit(ckpt, cfg);
    return Sample(dit, inputs, /*n_timesteps=*/1, /*guidance_scale=*/0.0f);
  };

  // Conv-only: chunks 6,7,8 must change output; chunks 3,4,5 must have 0
  // effect.
  const mx::array conv_base = run_with_isolated_branch(true, false, -1);
  RequireClose(run_with_isolated_branch(true, false, 3), conv_base, 0.0f,
               "conv-only DiT unaffected by MLP shift (chunk 3)");
  RequireClose(run_with_isolated_branch(true, false, 5), conv_base, 0.0f,
               "conv-only DiT unaffected by MLP gate (chunk 5)");
  RequireDiffAbove(run_with_isolated_branch(true, false, 8), conv_base, 1e-2f,
                   "conv-only DiT driven by conv gate (chunk 8)");

  // MLP-only: chunks 3,4,5 must change output; chunks 6,7,8 must have 0 effect.
  const mx::array mlp_base = run_with_isolated_branch(false, true, -1);
  RequireClose(run_with_isolated_branch(false, true, 6), mlp_base, 0.0f,
               "MLP-only DiT unaffected by conv shift (chunk 6)");
  RequireClose(run_with_isolated_branch(false, true, 8), mlp_base, 0.0f,
               "MLP-only DiT unaffected by conv gate (chunk 8)");
  RequireDiffAbove(run_with_isolated_branch(false, true, 5), mlp_base, 1e-2f,
                   "MLP-only DiT driven by MLP gate (chunk 5)");
}

void TestClassifierFreeGuidance() {
  const SidePathConfig cfg = MakeSmallSidePathConfig();
  for (const mx::Dtype dtype : {mx::float32, mx::bfloat16}) {
    const omni_common::Checkpoint ckpt(
        PrepareSidePathWeights(MakePyTorchSidePathWeights(cfg, 301, dtype)),
        nlohmann::json::object());
    const DiT dit(ckpt, cfg);
    std::mt19937 rng(302);
    const FlowInputs inputs = MakeFlowInputs(rng, cfg);

    // One Euler step is linear in the velocity, so the guided patch is
    // (1 + g) * conditional - g * unconditional.
    const mx::array guided = Sample(dit, inputs, 1, 2.0f);
    const mx::array conditional = Sample(dit, inputs, 1, 0.0f);
    const mx::array unconditional = Sample(
        dit,
        {inputs.history, inputs.noise, mx::zeros_like(inputs.conditioning)}, 1,
        0.0f);
    Require(guided.dtype() == mx::float32, "SamplePatch must return float32");
    RequireClose(guided,
                 mx::subtract(mx::multiply(mx::array(3.0f), conditional),
                              mx::multiply(mx::array(2.0f), unconditional)),
                 dtype == mx::float32 ? 1e-5f : 5e-2f,
                 "guided patch vs its two velocities");
    RequireDiffAbove(Sample(dit, inputs, 5, 2.0f), guided, 1e-3f,
                     "five Euler steps vs one");
  }
}

void TestSidePathHeadsInstructAndBase() {
  std::mt19937 rng(401);

  // Instruct variant (no speaker projections).
  {
    const SidePathConfig cfg = MakeSmallSidePathConfig(std::nullopt);
    auto weights = PrepareSidePathWeights(MakePyTorchSidePathWeights(cfg, 402));
    // Craft stop_head to emit strong positive logit on positive inputs.
    weights.insert_or_assign("stop_head.weight",
                             mx::full({1, cfg.hidden_size}, 1.0f, mx::float32));
    weights.insert_or_assign("stop_head.bias",
                             mx::array({0.0f}, {1}, mx::float32));
    const omni_common::Checkpoint ckpt(std::move(weights),
                                       nlohmann::json::object());
    const SidePathHeads heads(ckpt, cfg);

    // Verify repeat_interleave semantics: [p0, p0, p0, p0, p1, p1, p1, p1].
    const mx::array window = RandomMatrix(rng, {1, 2, cfg.hidden_size}, 0.5f);
    const mx::array cond = heads.ProjectDitConditioning(window);
    Require(cond.shape() ==
                mx::Shape({1, 2 * cfg.patch_size, cfg.dit_hidden_size}),
            "Instruct ProjectDitConditioning shape mismatch");
    const mx::array frame0 =
        mx::slice(cond, {0, 0, 0}, {1, 1, cfg.dit_hidden_size});
    const mx::array frame3 =
        mx::slice(cond, {0, 3, 0}, {1, 4, cfg.dit_hidden_size});
    const mx::array frame4 =
        mx::slice(cond, {0, 4, 0}, {1, 5, cfg.dit_hidden_size});
    RequireClose(frame0, frame3, 0.0f,
                 "ProjectDitConditioning repeats patch 0 consecutively");
    RequireDiffAbove(
        frame0, frame4, 1e-4f,
        "ProjectDitConditioning transitions to patch 1 at offset patch_size");

    // Stop head.
    const mx::array pos_hidden =
        mx::full({1, 1, cfg.hidden_size}, 0.5f, mx::float32);
    const mx::array neg_hidden =
        mx::full({1, 1, cfg.hidden_size}, -0.5f, mx::float32);
    Require(heads.StopProbability(pos_hidden) > 0.99f,
            "positive stop logit should yield probability > 0.99");
    Require(heads.StopProbability(neg_hidden) < 0.01f,
            "negative stop logit should yield probability < 0.01");
  }

  // Base variant (spk_in_dim = 6): end-to-end heads -> DiT -> PatchEncoder.
  {
    const SidePathConfig cfg = MakeSmallSidePathConfig(/*spk_in_dim=*/6);
    const omni_common::Checkpoint ckpt(
        PrepareSidePathWeights(MakePyTorchSidePathWeights(cfg, 403)),
        nlohmann::json::object());
    const SidePathHeads heads(ckpt, cfg);
    const DiT dit(ckpt, cfg);
    const PatchEncoder patch_encoder(ckpt, cfg);

    const mx::array spk_raw = RandomMatrix(rng, {1, 6}, 0.5f);
    const mx::array spk_llm = heads.ProjectSpeakerForLlm(spk_raw);
    const mx::array spk_dit = heads.ProjectSpeakerForDit(spk_raw);
    Require(spk_llm.shape() == mx::Shape({1, cfg.hidden_size}),
            "spk_proj_llm shape mismatch");
    Require(spk_dit.shape() == mx::Shape({1, 6}),
            "spk_proj_dit shape mismatch");

    const mx::array window = RandomMatrix(
        rng, {1, cfg.num_history_patches + 1, cfg.hidden_size}, 0.5f);
    const mx::array cond = heads.ProjectDitConditioning(window, spk_dit);
    Require(cond.shape() ==
                mx::Shape({1, (cfg.num_history_patches + 1) * cfg.patch_size,
                           cfg.ConditioningDim()}),
            "Base ProjectDitConditioning shape mismatch");

    const mx::array history =
        RandomMatrix(rng, {1, cfg.HistoryLength(), cfg.redae_dim}, 0.5f);
    const mx::array noise =
        RandomMatrix(rng, {1, cfg.patch_size, cfg.redae_dim}, 1.0f);
    const mx::array generated_patch =
        dit.SamplePatch(history, noise, cond, dit.PrecomputeSchedule(4), 2.0f);
    Require(generated_patch.shape() ==
                mx::Shape({1, cfg.patch_size, cfg.redae_dim}),
            "Base DiT SamplePatch output shape mismatch");
    const mx::array feedback = patch_encoder.Encode(generated_patch);
    Require(feedback.shape() == mx::Shape({1, 1, cfg.hidden_size}),
            "PatchEncoder feedback embedding shape mismatch");
  }
}

void TestConfigAndLoadTimeValidation() {
  // Instruct defaults.
  const SidePathConfig instruct =
      SidePathConfig::FromJson(nlohmann::json::object());
  Require(instruct.hidden_size == 2048 && instruct.redae_dim == 64 &&
              instruct.patch_size == 4 && instruct.num_history_patches == 2 &&
              instruct.dit_depth == 11 && instruct.dit_in_channels == 1088 &&
              !instruct.spk_in_dim.has_value(),
          "Instruct SidePathConfig defaults mismatch");

  // Base config JSON.
  const SidePathConfig base = SidePathConfig::FromJson(
      {{"dit_in_channels", 1600}, {"spk_in_dim", 512}, {"redae_scale", 1.0f}});
  Require(base.spk_in_dim == 512 && base.ConditioningDim() == 1536,
          "Base SidePathConfig parsing mismatch");

  // Invalid configs fail validation.
  RequireThrows<std::invalid_argument>(
      [] { SidePathConfig::FromJson({{"dit_in_channels", 999}}); },
      "inconsistent dit_in_channels");
  RequireThrows<std::invalid_argument>(
      [] { SidePathConfig::FromJson({{"dit_conv_kernel_size", 4}}); },
      "even dit_conv_kernel_size");
  RequireThrows<std::invalid_argument>([] { CosineTimestepSpan(0); },
                                       "zero n_timesteps");

  const SidePathConfig cfg = MakeSmallSidePathConfig();
  // Runtime guards.
  const omni_common::Checkpoint ckpt(
      PrepareSidePathWeights(MakePyTorchSidePathWeights(cfg, 502)),
      nlohmann::json::object());
  const PatchEncoder pe(ckpt, cfg);
  const DiT dit(ckpt, cfg);
  const SidePathHeads heads(ckpt, cfg);
  RequireThrows<std::invalid_argument>(
      [&] { pe.Encode(mx::zeros({1, 5, cfg.redae_dim}, mx::float32)); },
      "PatchEncoder non-divisible length");
  RequireThrows<std::invalid_argument>(
      [&] {
        dit.SamplePatch(
            mx::zeros({1, cfg.HistoryLength(), cfg.redae_dim}, mx::float32),
            mx::zeros({1, cfg.patch_size, cfg.redae_dim}, mx::float32),
            mx::zeros({1, cfg.patch_size + 1, cfg.ConditioningDim()},
                      mx::float32),
            dit.PrecomputeSchedule(3), 2.0f);
      },
      "DiT::SamplePatch mismatched conditioning length");
  RequireThrows<std::invalid_argument>(
      [&] {
        heads.ProjectDitConditioning(
            mx::zeros({1, 2, cfg.hidden_size}, mx::float32),
            mx::zeros({1, 6}, mx::float32));
      },
      "unexpected speaker embedding for Instruct model");
}

void TestUnfoldedConvAndQuantizedDiT() {
  SidePathConfig cfg = MakeSmallSidePathConfig();
  cfg.dit_depth = 1;
  cfg.patch_encoder_depth = 1;
  const int h = cfg.dit_hidden_size;
  const omni_common::WeightMap raw = MakePyTorchSidePathWeights(cfg, 601);

  const omni_common::Checkpoint fused_ckpt(PrepareSidePathWeights(raw),
                                           nlohmann::json::object());
  std::mt19937 rng(602);

  // Verify unfolded 2D conv weight matches mx::conv1d directly.
  const mx::array conv_in = RandomMatrix(rng, {2, 10, h}, 0.5f);
  const mx::array conv_w_mlx =
      mx::transpose(raw.at("dit.blocks.0.conv.block.0.weight"), {0, 2, 1});
  const mx::array conv_b = raw.at("dit.blocks.0.conv.block.0.bias");
  const mx::array ref_conv =
      mx::add(mx::conv1d(conv_in, conv_w_mlx, 1, 1), conv_b);
  const mx::array z = mx::zeros({2, 1, h}, mx::float32);
  const mx::array xp = mx::concatenate({z, conv_in, z}, 1);
  const mx::array unfolded =
      mx::concatenate({mx::slice(xp, {0, 0, 0}, {2, 10, h}),
                       mx::slice(xp, {0, 1, 0}, {2, 11, h}),
                       mx::slice(xp, {0, 2, 0}, {2, 12, h})},
                      2);
  const mx::array gemm_conv =
      fused_ckpt.Linear(unfolded, "dit.blocks.0.conv.block.0");
  RequireClose(gemm_conv, ref_conv, 1e-5f,
               "unfolded 2D DiT Conv1d matches mx::conv1d");

  // Verify 8-bit load-time quantization of DiT block weights (hidden=64 >=
  // group_size=64) works cleanly through the compiled Euler sampler.
  SidePathConfig q_cfg = cfg;
  q_cfg.hidden_size = 64;
  q_cfg.patch_encoder_hidden_size = 64;
  q_cfg.patch_encoder_num_heads = 4;
  q_cfg.dit_hidden_size = 64;
  q_cfg.dit_num_heads = 4;
  q_cfg.dit_in_channels = q_cfg.redae_dim + q_cfg.dit_hidden_size;
  omni_common::WeightMap q_raw = PrepareSidePathWeights(
      MakePyTorchSidePathWeights(q_cfg, 603, mx::bfloat16));
  const omni_common::Checkpoint q_ckpt = omni_common::QuantizedCheckpoint(
      std::move(q_raw), nlohmann::json::object(), /*group_size=*/64,
      [](const std::string &name) {
        if (name.starts_with("patch_encoder.blocks.") ||
            (name.starts_with("dit.blocks.") &&
             name.find(".adaLN_modulation.") == std::string::npos)) {
          return 8;
        } else {
          return 0;
        }
      });
  Require(q_ckpt.Has("dit.blocks.0.attn.to_qkv.scales") &&
              q_ckpt.Has("dit.blocks.0.conv.block.0.scales") &&
              q_ckpt.Has("dit.blocks.0.mlp.ff.0.0.scales") &&
              !q_ckpt.Has("dit.blocks.0.adaLN_modulation.1.scales"),
          "8-bit quantization must cover DiT QKV, unfolded Conv1d, and MLP");
  const DiT q_dit(q_ckpt, q_cfg);
  const PatchEncoder q_pe(q_ckpt, q_cfg);
  const mx::array q_patch = Sample(q_dit, MakeFlowInputs(rng, q_cfg), 4, 2.0f);
  const mx::array q_emb = q_pe.Encode(q_patch);
  mx::eval({q_patch, q_emb});
  Require(q_patch.shape() ==
                  mx::Shape({1, q_cfg.patch_size, q_cfg.redae_dim}) &&
              q_patch.dtype() == mx::float32 &&
              mx::all(mx::isfinite(q_patch)).item<bool>(),
          "8-bit quantized compiled DiT must output finite float32 patches");
  Require(q_emb.shape() == mx::Shape({1, 1, q_cfg.hidden_size}) &&
              mx::all(mx::isfinite(q_emb)).item<bool>(),
          "8-bit quantized PatchEncoder must output finite embeddings");
}

} // namespace

int main() {
  try {
    TestCosineTimestepSpan();
    TestPatchEncoderAndBidirectionality();
    TestNineWayAdaLNOrdering();
    TestClassifierFreeGuidance();
    TestSidePathHeadsInstructAndBase();
    TestConfigAndLoadTimeValidation();
    TestUnfoldedConvAndQuantizedDiT();
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "PASS: firered_tts3_dit_test\n";
  return 0;
}
