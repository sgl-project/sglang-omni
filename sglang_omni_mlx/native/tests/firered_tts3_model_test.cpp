// SPDX-License-Identifier: Apache-2.0
#include "firered_tts3/firered_tts3_model.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/audio.h"
#include "common/generation.h"
#include "common/layers.h"
#include "common/text.h"
#include "common/tokenizer.h"
#include "draft_test_utils.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

namespace mx = mlx::core;
using firered_tts3::FireRedTTS3Config;
using firered_tts3::FireRedTTS3Model;
using firered_tts3::FormatAcousticInstruction;
using firered_tts3::GenerationOptions;
using firered_tts3::NormalizeRootWeights;
using firered_tts3::ParseTaskType;
using firered_tts3::ReferenceConditioning;
using firered_tts3::SynthesisResult;
using firered_tts3::TaskType;
using firered_tts3::Variant;
using omni_test::AddQwen3Layers;
using omni_test::NormWeights;
using omni_test::RandomMatrix;
using omni_test::Require;

constexpr int kVocabSize = 272;
constexpr int kTokImStart = 256;
constexpr int kTokImEnd = 257;
constexpr int kTokImagePad = 258;
constexpr int kTokVideoPad = 259;
constexpr int kTokThink = 260;
constexpr int kTokEndThink = 261;
constexpr int kTokSosp = 262;
constexpr int kTokEosp = 263;
constexpr int kTokSot = 264;
constexpr int kTokEot = 265;
constexpr int kTokChinese = 266;
constexpr int kTokEnglish = 267;

void RequireCloseVec(const std::vector<float> &actual,
                     const std::vector<float> &expected, float atol,
                     std::string_view label) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(std::string(label) + ": size mismatch (" +
                             std::to_string(actual.size()) + " vs " +
                             std::to_string(expected.size()) + ")");
  } else {
  }
  float max_diff = 0.0f;
  for (size_t i = 0; i < actual.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(actual[i] - expected[i]));
  }
  if (!(max_diff <= atol)) {
    throw std::runtime_error(std::string(label) + ": max abs diff " +
                             std::to_string(max_diff) + " exceeds " +
                             std::to_string(atol));
  } else {
  }
}

template <typename ExceptionType, typename Fn>
void RequireThrows(Fn &&fn, std::string_view label) {
  bool threw = false;
  try {
    fn();
  } catch (const ExceptionType &) {
    threw = true;
  }
  Require(threw, std::string(label) + ": expected exception was not thrown");
}

nlohmann::json MakeByteLevelTokenizerJson() {
  std::array<bool, 256> printable{};
  for (int b = '!'; b <= '~'; ++b) {
    printable[static_cast<size_t>(b)] = true;
  }
  for (int b = 0xA1; b <= 0xAC; ++b) {
    printable[static_cast<size_t>(b)] = true;
  }
  for (int b = 0xAE; b <= 0xFF; ++b) {
    printable[static_cast<size_t>(b)] = true;
  }
  nlohmann::json vocab = nlohmann::json::object();
  uint32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const uint32_t cp = printable[static_cast<size_t>(b)]
                            ? static_cast<uint32_t>(b)
                            : next_cp++;
    std::string symbol;
    omni_common::AppendUtf8(cp, symbol);
    vocab[symbol] = b;
  }
  auto added = [](int id, const char *content) {
    return nlohmann::json{
        {"id", id},        {"content", content}, {"single_word", false},
        {"lstrip", false}, {"rstrip", false},    {"normalized", false},
        {"special", true}};
  };
  nlohmann::json split = {
      {"type", "Split"}, {"behavior", "Isolated"}, {"invert", false}};
  split["pattern"]["Regex"] =
      R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  nlohmann::json tokenizer;
  tokenizer["model"] = {
      {"type", "BPE"}, {"vocab", vocab}, {"merges", nlohmann::json::array()}};
  tokenizer["normalizer"] = {{"type", "NFC"}};
  tokenizer["pre_tokenizer"] = {{"type", "Sequence"},
                                {"pretokenizers",
                                 {split,
                                  {{"type", "ByteLevel"},
                                   {"add_prefix_space", false},
                                   {"use_regex", false}}}}};
  tokenizer["added_tokens"] = {
      added(kTokImStart, "<|im_start|>"),
      added(kTokImEnd, "<|im_end|>"),
      added(kTokImagePad, "<|image_pad|>"),
      added(kTokVideoPad, "<|video_pad|>"),
      added(kTokThink, "<think>"),
      added(kTokEndThink, "</think>"),
      added(kTokSosp, "<|sosp|>"),
      added(kTokEosp, "<|eosp|>"),
      added(kTokSot, "<|sot|>"),
      added(kTokEot, "<|eot|>"),
      added(kTokChinese, "<|Chinese|>"),
      added(kTokEnglish, "<|English|>"),
  };
  return tokenizer;
}

void AddLinear(omni_common::WeightMap &weights, std::mt19937 &rng,
               const std::string &prefix, int out_features, int in_features,
               float scale) {
  weights.emplace(prefix + ".weight",
                  RandomMatrix(rng, {out_features, in_features}, scale));
  weights.emplace(prefix + ".bias",
                  RandomMatrix(rng, {out_features}, scale * 0.25f));
}

nlohmann::json MakeSmallModelConfigJson(Variant variant) {
  const bool is_base = variant == Variant::kBase;
  nlohmann::json cfg = {
      {"vocab_size", kVocabSize},
      {"hidden_size", 24},
      {"intermediate_size", 48},
      {"num_hidden_layers", 2},
      {"num_attention_heads", 4},
      {"num_key_value_heads", 2},
      {"head_dim", 16},
      {"rms_norm_eps", 1e-6f},
      {"rope_theta", 1000000.0f},
      {"use_sliding_window", false},

      {"redae_dim", 8},
      {"bottleneck_dim", 8},
      {"num_history_patches", 2},
      {"patch_size", 4},
      {"patch_encoder_hidden_size", 16},
      {"patch_encoder_mlp_ratio", 3},
      {"patch_encoder_depth", 1},
      {"patch_encoder_num_heads", 4},
      {"dit_hidden_size", 16},
      {"dit_mlp_ratio", 3},
      {"dit_depth", 1},
      {"dit_num_heads", 4},
      {"dit_in_channels", is_base ? (8 + 16 + 6) : (8 + 16)},
      {"dit_time_freq_dim", 16},
      {"dit_conv_kernel_size", 3},
      {"redae_scale", is_base ? 1.0f : 0.4f},
      {"use_lm_head", !is_base},

      {"audio_patch_size", 8},
      {"audio_sample_rate", 24000},
      {"enc_hidden_size", 16},
      {"enc_intermediate_size", 32},
      {"enc_num_hidden_layers", 1},
      {"enc_num_attention_heads", 4},
      {"enc_num_key_value_heads", 2},
      {"enc_head_dim", 8},
      {"enc_sliding_window", 4},
      {"enc_use_sliding_window", true},
      {"enc_max_window_layers", 0},
      {"enc_downsample_num_hidden_layers", 1},
      {"enc_extra_downsample_rate", 2},

      {"dec_hidden_size", 16},
      {"dec_intermediate_size", 32},
      {"dec_num_hidden_layers", 1},
      {"dec_num_attention_heads", 4},
      {"dec_num_key_value_heads", 2},
      {"dec_head_dim", 8},
      {"dec_sliding_window", 4},
      {"dec_use_sliding_window", true},
      {"dec_max_window_layers", 0},

      {"generation_defaults",
       {{"n_timesteps", 3},
        {"inference_cfg", 1.5f},
        {"stop_threshold", 0.5f},
        {"min_patches", 2},
        {"max_patches", 8}}},
  };
  if (is_base) {
    cfg["spk_in_dim"] = 6;
  } else {
  }
  return cfg;
}

struct SyntheticCheckpointData {
  nlohmann::json config_json;
  omni_common::WeightMap raw_root_weights;
  omni_common::WeightMap redae_weights;
};

SyntheticCheckpointData MakeSyntheticWeights(Variant variant, uint32_t seed,
                                             bool force_eot_after_prompt) {
  const nlohmann::json config_json = MakeSmallModelConfigJson(variant);
  const FireRedTTS3Config cfg = FireRedTTS3Config::FromJson(config_json);
  std::mt19937 rng(seed);
  omni_common::WeightMap root;

  // Use Instruct's backbone_llm.model.* layout and Base's backbone_llm.* layout
  // to exercise NormalizeRootWeights on both real HF checkpoint layouts.
  const std::string bb =
      variant == Variant::kInstruct ? "backbone_llm.model" : "backbone_llm";
  root.emplace(bb + ".embed_tokens.weight",
               RandomMatrix(rng,
                            {cfg.backbone.vocab_size, cfg.backbone.hidden_size},
                            0.25f));
  AddQwen3Layers(root, rng, bb,
                 {cfg.backbone.num_hidden_layers, cfg.backbone.hidden_size, 48,
                  cfg.backbone.num_attention_heads,
                  cfg.backbone.num_key_value_heads, cfg.backbone.head_dim,
                  true},
                 0.15f);
  root.emplace(bb + ".norm.weight", NormWeights(rng, cfg.backbone.hidden_size));

  if (variant == Variant::kInstruct) {
    if (force_eot_after_prompt) {
      // Craft lm_head so position after prompt emits kTokEot immediately or
      // deterministically from a clean bias-free weight table.
      std::vector<float> lm_vals(static_cast<size_t>(cfg.backbone.vocab_size *
                                                     cfg.backbone.hidden_size),
                                 0.0f);
      // Set large positive weights on kTokEot so it wins argmax whenever
      // channel 0 is positive, or simply make every row small except kTokEot.
      // Use a constant positive embedding direction via embed_tokens + norm.
      for (int c = 0; c < cfg.backbone.hidden_size; ++c) {
        lm_vals[static_cast<size_t>(kTokEot * cfg.backbone.hidden_size + c)] =
            5.0f;
      }
      root.emplace(
          "backbone_llm.lm_head.weight",
          mx::array(lm_vals.data(),
                    {cfg.backbone.vocab_size, cfg.backbone.hidden_size},
                    mx::float32));
    } else {
      root.emplace(
          "backbone_llm.lm_head.weight",
          RandomMatrix(rng, {cfg.backbone.vocab_size, cfg.backbone.hidden_size},
                       0.25f));
    }
  } else {
  }

  // PatchEncoder.
  const int pe_h = cfg.side_path.patch_encoder_hidden_size;
  const int pe_mid = pe_h * cfg.side_path.patch_encoder_mlp_ratio;
  root.emplace("patch_encoder.cls_tok", RandomMatrix(rng, {1, 1, pe_h}, 0.3f));
  AddLinear(root, rng, "patch_encoder.in_proj", pe_h, cfg.side_path.redae_dim,
            0.2f);
  for (int b = 0; b < cfg.side_path.patch_encoder_depth; ++b) {
    const std::string p = "patch_encoder.blocks." + std::to_string(b);
    root.emplace(p + ".norm1.weight", NormWeights(rng, pe_h));
    AddLinear(root, rng, p + ".attn.to_q", pe_h, pe_h, 0.2f);
    AddLinear(root, rng, p + ".attn.to_k", pe_h, pe_h, 0.2f);
    AddLinear(root, rng, p + ".attn.to_v", pe_h, pe_h, 0.2f);
    AddLinear(root, rng, p + ".attn.to_out.0", pe_h, pe_h, 0.2f);
    root.emplace(p + ".norm2.weight", NormWeights(rng, pe_h));
    AddLinear(root, rng, p + ".mlp.ff.0.0", pe_mid, pe_h, 0.2f);
    AddLinear(root, rng, p + ".mlp.ff.2", pe_h, pe_mid, 0.2f);
  }
  root.emplace("patch_encoder.out_proj.norm_final.weight",
               NormWeights(rng, pe_h));
  AddLinear(root, rng, "patch_encoder.out_proj.linear",
            cfg.side_path.hidden_size, pe_h, 0.2f);

  // DiT (PyTorch [out, in, k] Conv1d layout before NormalizeRootWeights).
  const int dit_h = cfg.side_path.dit_hidden_size;
  const int dit_mid = dit_h * cfg.side_path.dit_mlp_ratio;
  const int k = cfg.side_path.dit_conv_kernel_size;
  AddLinear(root, rng, "dit.in_proj", dit_h, cfg.side_path.dit_in_channels,
            0.2f);
  AddLinear(root, rng, "dit.t_embedder.time_mlp.0", dit_h,
            cfg.side_path.dit_time_freq_dim, 0.2f);
  AddLinear(root, rng, "dit.t_embedder.time_mlp.2", dit_h, dit_h, 0.2f);
  for (int b = 0; b < cfg.side_path.dit_depth; ++b) {
    const std::string p = "dit.blocks." + std::to_string(b);
    root.emplace(p + ".norm1.weight", NormWeights(rng, dit_h));
    AddLinear(root, rng, p + ".attn.to_q", dit_h, dit_h, 0.2f);
    AddLinear(root, rng, p + ".attn.to_k", dit_h, dit_h, 0.2f);
    AddLinear(root, rng, p + ".attn.to_v", dit_h, dit_h, 0.2f);
    AddLinear(root, rng, p + ".attn.to_out.0", dit_h, dit_h, 0.2f);
    root.emplace(p + ".norm2.weight", NormWeights(rng, dit_h));
    root.emplace(p + ".conv.block.0.weight",
                 RandomMatrix(rng, {dit_h, dit_h, k}, 0.15f));
    root.emplace(p + ".conv.block.0.bias", RandomMatrix(rng, {dit_h}, 0.05f));
    root.emplace(p + ".conv.block.2.weight",
                 RandomMatrix(rng, {dit_h, dit_h, k}, 0.15f));
    root.emplace(p + ".conv.block.2.bias", RandomMatrix(rng, {dit_h}, 0.05f));
    root.emplace(p + ".norm3.weight", NormWeights(rng, dit_h));
    AddLinear(root, rng, p + ".mlp.ff.0.0", dit_mid, dit_h, 0.2f);
    AddLinear(root, rng, p + ".mlp.ff.2", dit_h, dit_mid, 0.2f);
    AddLinear(root, rng, p + ".adaLN_modulation.1", 9 * dit_h, dit_h, 0.15f);
  }
  AddLinear(root, rng, "dit.final_layer.adaLN_modulation.1", 2 * dit_h, dit_h,
            0.15f);
  AddLinear(root, rng, "dit.final_layer.linear", cfg.side_path.redae_dim, dit_h,
            0.2f);

  // Side-path heads: stop_head biased strongly positive so generation stops
  // cleanly right at min_patches!
  AddLinear(root, rng, "dit_head", cfg.side_path.dit_hidden_size,
            cfg.side_path.hidden_size, 0.2f);
  root.emplace("stop_head.weight",
               mx::zeros({1, cfg.side_path.hidden_size}, mx::float32));
  root.emplace("stop_head.bias", mx::array({6.0f}, {1}, mx::float32));
  if (cfg.side_path.spk_in_dim.has_value()) {
    const int s = *cfg.side_path.spk_in_dim;
    AddLinear(root, rng, "spk_proj_llm", cfg.side_path.hidden_size, s, 0.2f);
    AddLinear(root, rng, "spk_proj_dit", s, s, 0.2f);
  } else {
  }

  // RedAE weights.
  omni_common::WeightMap redae;
  AddLinear(redae, rng, "encoder.in_proj.0", cfg.redae.enc_hidden_size,
            cfg.redae.audio_patch_size, 0.2f);
  AddLinear(redae, rng, "encoder.in_proj.1", cfg.redae.enc_hidden_size,
            cfg.redae.enc_hidden_size, 0.2f);
  AddQwen3Layers(
      redae, rng, "encoder.qwen3",
      {cfg.redae.enc_num_hidden_layers, cfg.redae.enc_hidden_size,
       cfg.redae.enc_intermediate_size, cfg.redae.enc_num_attention_heads,
       cfg.redae.enc_num_key_value_heads, cfg.redae.enc_head_dim, true},
      0.2f);
  redae.emplace("encoder.qwen3.norm.weight",
                NormWeights(rng, cfg.redae.enc_hidden_size));
  redae.emplace("encoder.downsample.cls_tok",
                RandomMatrix(rng, {1, 1, cfg.redae.enc_hidden_size}, 0.4f));
  AddQwen3Layers(
      redae, rng, "encoder.downsample.qwen3",
      {cfg.redae.enc_downsample_num_hidden_layers, cfg.redae.enc_hidden_size,
       cfg.redae.enc_intermediate_size, cfg.redae.enc_num_attention_heads,
       cfg.redae.enc_num_key_value_heads, cfg.redae.enc_head_dim, true},
      0.2f);
  redae.emplace("encoder.downsample.qwen3.norm.weight",
                NormWeights(rng, cfg.redae.enc_hidden_size));
  AddLinear(redae, rng, "encoder.out_proj", cfg.redae.bottleneck_dim,
            cfg.redae.enc_hidden_size, 0.2f);

  AddLinear(redae, rng, "decoder.in_proj",
            cfg.redae.enc_extra_downsample_rate * cfg.redae.dec_hidden_size,
            cfg.redae.bottleneck_dim, 0.2f);
  AddQwen3Layers(
      redae, rng, "decoder.qwen3",
      {cfg.redae.dec_num_hidden_layers, cfg.redae.dec_hidden_size,
       cfg.redae.dec_intermediate_size, cfg.redae.dec_num_attention_heads,
       cfg.redae.dec_num_key_value_heads, cfg.redae.dec_head_dim, true},
      0.2f);
  redae.emplace("decoder.qwen3.norm.weight",
                NormWeights(rng, cfg.redae.dec_hidden_size));
  AddLinear(redae, rng, "decoder.istft_head.out", cfg.redae.FftSize() + 2,
            cfg.redae.dec_hidden_size, 0.15f);

  return {config_json, std::move(root), std::move(redae)};
}

std::unique_ptr<FireRedTTS3Model>
MakeInMemoryModel(Variant variant, uint32_t seed, bool force_eot = false) {
  auto data = MakeSyntheticWeights(variant, seed, force_eot);
  FireRedTTS3Config cfg = FireRedTTS3Config::FromJson(data.config_json);
  omni_common::Checkpoint root_ckpt(
      NormalizeRootWeights(std::move(data.raw_root_weights), mx::float32),
      nlohmann::json::object());
  omni_common::Checkpoint redae_ckpt(std::move(data.redae_weights),
                                     nlohmann::json::object());
  return std::make_unique<FireRedTTS3Model>(
      std::move(cfg), std::move(root_ckpt), std::move(redae_ckpt),
      MakeByteLevelTokenizerJson());
}

void TestInstructTtsStreamingAndDeterminism() {
  const auto model = MakeInMemoryModel(Variant::kInstruct, 101);
  Require(model->variant() == Variant::kInstruct, "expected Instruct variant");

  // Unaligned reference audio length (70 samples -> left-padded to 128 = 2
  // patches of 4 frames * 16 samples/frame).
  std::vector<float> ref_samples(70);
  for (size_t i = 0; i < ref_samples.size(); ++i) {
    ref_samples[i] = 0.25f * std::sin(0.2f * static_cast<float>(i));
  }
  const std::string wav_bytes = omni_common::WavBytes(
      omni_common::Pcm16Bytes(ref_samples), model->SampleRate());
  const ReferenceConditioning ref = model->EncodeReferenceWav(wav_bytes);
  Require(ref.latents.shape() == mx::Shape({1, 8, 8}),
          "reference audio must left-pad to multiple of DownsampleRate * "
          "patch_size");

  GenerationOptions opts;
  opts.task_type = TaskType::kTts;
  opts.text = "Hello FireRedTTS3.";
  opts.reference_text = "Reference line.";
  opts.n_timesteps = 3;
  opts.inference_cfg = 2.0f;
  opts.min_patches = 4;
  opts.max_patches = 8;
  opts.stop_threshold = 0.5f;
  opts.seed = 42;
  opts.stream_ramp = true;

  std::vector<float> streamed_audio;
  int chunk_count = 0;
  const std::atomic<bool> cancel(false);
  const SynthesisResult result =
      model->Synthesize(opts, ref, cancel, [&](std::vector<float> chunk) {
        ++chunk_count;
        streamed_audio.insert(streamed_audio.end(), chunk.begin(), chunk.end());
      });

  Require(result.patch_count == 4,
          "positive stop_head must stop right at min_patches=4");
  Require(result.finish_reason == omni_common::FinishReason::kStop,
          "expected FinishReason::kStop");
  Require(chunk_count >= 2,
          "streaming RedAE ramp must emit multiple incremental audio chunks");
  const size_t expected_samples = static_cast<size_t>(
      result.patch_count * model->config().side_path.patch_size *
      model->config().redae.DownsampleRate());
  Require(streamed_audio.size() == expected_samples,
          "streamed audio length must equal generated patches * samples/patch");

  // Incremental streaming + prompt predecode trimming must match offline full
  // DecodeLatents(generated_latents, prompt_latents).
  const std::vector<float> offline_audio =
      model->DecodeLatents(result.generated_latents, ref.latents);
  RequireCloseVec(streamed_audio, offline_audio, 1e-4f,
                  "Instruct TTS streamed audio vs offline DecodeLatents");

  // Deterministic reproducibility with the same seed.
  std::vector<float> repeat_audio;
  const SynthesisResult repeat =
      model->Synthesize(opts, ref, cancel, [&](std::vector<float> chunk) {
        repeat_audio.insert(repeat_audio.end(), chunk.begin(), chunk.end());
      });
  Require(repeat.patch_count == result.patch_count,
          "deterministic repeat patch_count mismatch");
  RequireCloseVec(repeat_audio, streamed_audio, 1e-6f,
                  "seeded Instruct TTS reproducibility");
}

void TestInstructVoiceDesignAndEdits() {
  // VoiceDesign: text AR phase -> double <|sosp|> -> audio patch generation.
  {
    const auto model =
        MakeInMemoryModel(Variant::kInstruct, 201, /*force_eot=*/false);
    GenerationOptions opts;
    opts.task_type = TaskType::kVoiceDesign;
    opts.text = "Testing voice design.";
    opts.instructions = "Warm calm narrator";
    opts.n_timesteps = 2;
    opts.inference_cfg = 1.2f;
    opts.min_patches = 3;
    opts.max_patches = 3;
    opts.max_text_tokens = 3;
    opts.seed = 77;

    std::vector<float> streamed;
    const std::atomic<bool> cancel(false);
    const SynthesisResult result = model->Synthesize(
        opts, std::nullopt, cancel, [&](std::vector<float> chunk) {
          streamed.insert(streamed.end(), chunk.begin(), chunk.end());
        });
    Require(result.patch_count == 3, "VoiceDesign expected 3 patches");
    Require(result.finish_reason == omni_common::FinishReason::kLength,
            "min_patches == max_patches == 3 hits length finish");
    Require(result.text_token_count >= 0 && result.text_token_count <= 3,
            "VoiceDesign text_token_count within max_text_tokens");
    const std::vector<float> offline =
        model->DecodeLatents(result.generated_latents);
    RequireCloseVec(streamed, offline, 1e-4f,
                    "VoiceDesign streamed audio vs offline DecodeLatents");
  }

  // AcousticEdit & SemanticEdit (<|image_pad|> scatter).
  {
    const auto model = MakeInMemoryModel(Variant::kInstruct, 202);
    std::vector<float> src_audio(128, 0.1f);
    const ReferenceConditioning src =
        model->EncodeReferenceAudio(src_audio, model->SampleRate());
    const std::atomic<bool> cancel(false);

    GenerationOptions acoustic_opts;
    acoustic_opts.task_type = TaskType::kAcousticEdit;
    acoustic_opts.instructions = FormatAcousticInstruction("Speed", 1.2);
    acoustic_opts.n_timesteps = 2;
    acoustic_opts.inference_cfg = 1.2f;
    acoustic_opts.min_patches = 2;
    acoustic_opts.max_patches = 4;
    acoustic_opts.seed = 88;
    std::vector<float> acoustic_wav;
    const SynthesisResult acoustic_res = model->Synthesize(
        acoustic_opts, src, cancel, [&](std::vector<float> chunk) {
          acoustic_wav.insert(acoustic_wav.end(), chunk.begin(), chunk.end());
        });
    Require(acoustic_res.patch_count == 2, "AcousticEdit expected 2 patches");
    RequireCloseVec(acoustic_wav,
                    model->DecodeLatents(acoustic_res.generated_latents), 1e-4f,
                    "AcousticEdit streamed vs offline");

    GenerationOptions semantic_opts;
    semantic_opts.task_type = TaskType::kSemanticEdit;
    semantic_opts.instructions = "Change tone to cheerful";
    semantic_opts.n_timesteps = 2;
    semantic_opts.inference_cfg = 1.2f;
    semantic_opts.min_patches = 2;
    semantic_opts.max_patches = 4;
    semantic_opts.max_text_tokens = 2;
    semantic_opts.seed = 89;
    std::vector<float> semantic_wav;
    const SynthesisResult semantic_res = model->Synthesize(
        semantic_opts, src, cancel, [&](std::vector<float> chunk) {
          semantic_wav.insert(semantic_wav.end(), chunk.begin(), chunk.end());
        });
    Require(semantic_res.patch_count == 2, "SemanticEdit expected 2 patches");
    RequireCloseVec(semantic_wav,
                    model->DecodeLatents(semantic_res.generated_latents), 1e-4f,
                    "SemanticEdit streamed vs offline");
  }
}

void TestBaseVariantEndToEndAndDiskLoader() {
  // Write a complete synthetic Base checkpoint to a temp dir (config.json,
  // tokenizer.json, model.safetensors, redae/model.safetensors, and
  // campp/model.safetensors) and verify FireRedTTS3Model(dir) loads and
  // automatically extracts speaker embeddings end-to-end.
  omni_test::TempDir dir("sglang_omni_firered_tts3_test", "base");
  std::filesystem::create_directories(dir.path() / "redae");
  std::filesystem::create_directories(dir.path() / "campp");
  auto data = MakeSyntheticWeights(Variant::kBase, 301, false);
  {
    std::ofstream out(dir.path() / "config.json");
    out << data.config_json.dump(2);
  }
  {
    std::ofstream out(dir.path() / "tokenizer.json");
    out << MakeByteLevelTokenizerJson().dump(2);
  }
  mx::save_safetensors((dir.path() / "model.safetensors").string(),
                       data.raw_root_weights);
  mx::save_safetensors((dir.path() / "redae" / "model.safetensors").string(),
                       data.redae_weights);

  // Build synthetic 6-dim PyTorch CAM++ state_dict for campp/model.safetensors.
  omni_common::WeightMap campp;
  auto add_bn = [&](const std::string &p, int c, bool affine) {
    campp.emplace(p + ".running_mean", mx::zeros({c}, mx::float32));
    campp.emplace(p + ".running_var", mx::ones({c}, mx::float32));
    if (affine) {
      campp.emplace(p + ".weight", mx::ones({c}, mx::float32));
      campp.emplace(p + ".bias", mx::zeros({c}, mx::float32));
    } else {
    }
  };
  campp.emplace("head.conv1.weight",
                mx::full({32, 1, 3, 3}, 0.02f, mx::float32));
  add_bn("head.bn1", 32, true);
  for (const std::string &layer : {"head.layer1", "head.layer2"}) {
    campp.emplace(layer + ".0.conv1.weight",
                  mx::full({32, 32, 3, 3}, 0.01f, mx::float32));
    add_bn(layer + ".0.bn1", 32, true);
    campp.emplace(layer + ".0.conv2.weight",
                  mx::full({32, 32, 3, 3}, 0.01f, mx::float32));
    add_bn(layer + ".0.bn2", 32, true);
    campp.emplace(layer + ".0.shortcut.0.weight",
                  mx::full({32, 32, 1, 1}, 0.01f, mx::float32));
    add_bn(layer + ".0.shortcut.1", 32, true);
    campp.emplace(layer + ".1.conv1.weight",
                  mx::full({32, 32, 3, 3}, 0.01f, mx::float32));
    add_bn(layer + ".1.bn1", 32, true);
    campp.emplace(layer + ".1.conv2.weight",
                  mx::full({32, 32, 3, 3}, 0.01f, mx::float32));
    add_bn(layer + ".1.bn2", 32, true);
  }
  campp.emplace("head.conv2.weight",
                mx::full({32, 32, 3, 3}, 0.01f, mx::float32));
  add_bn("head.bn2", 32, true);
  campp.emplace("xvector.tdnn.linear.weight",
                mx::full({128, 320, 5}, 0.005f, mx::float32));
  add_bn("xvector.tdnn.nonlinear.batchnorm", 128, true);
  int ch = 128;
  for (int b = 0; b < 3; ++b) {
    for (int l = 0; l < omni_common::kCamPlusBlockLayerCounts[b]; ++l) {
      const std::string p = "xvector.block" + std::to_string(b + 1) + ".tdnnd" +
                            std::to_string(l + 1);
      add_bn(p + ".nonlinear1.batchnorm", ch, true);
      campp.emplace(p + ".linear1.weight",
                    mx::full({128, ch, 1}, 0.005f, mx::float32));
      add_bn(p + ".nonlinear2.batchnorm", 128, true);
      campp.emplace(p + ".cam_layer.linear_local.weight",
                    mx::full({32, 128, 3}, 0.005f, mx::float32));
      campp.emplace(p + ".cam_layer.linear1.weight",
                    mx::full({64, 128, 1}, 0.005f, mx::float32));
      campp.emplace(p + ".cam_layer.linear1.bias",
                    mx::zeros({64}, mx::float32));
      campp.emplace(p + ".cam_layer.linear2.weight",
                    mx::full({32, 64, 1}, 0.005f, mx::float32));
      campp.emplace(p + ".cam_layer.linear2.bias",
                    mx::zeros({32}, mx::float32));
      ch += 32;
    }
    const std::string t = "xvector.transit" + std::to_string(b + 1);
    add_bn(t + ".nonlinear.batchnorm", ch, true);
    campp.emplace(t + ".linear.weight",
                  mx::full({ch / 2, ch, 1}, 0.005f, mx::float32));
    ch /= 2;
  }
  add_bn("xvector.out_nonlinear.batchnorm", ch, true);
  campp.emplace("xvector.dense.linear.weight",
                mx::full({6, ch * 2, 1}, 0.01f, mx::float32));
  add_bn("xvector.dense.nonlinear.batchnorm", 6, false);
  mx::save_safetensors((dir.path() / "campp" / "model.safetensors").string(),
                       campp);

  omni_common::SetLoadTimeQuantization(false);
  const FireRedTTS3Model model(dir.path());
  omni_common::SetLoadTimeQuantization(true);
  Require(model.variant() == Variant::kBase, "expected Base variant from disk");
  Require(model.HasSpeakerEncoder(),
          "Base model must automatically load CAM++ speaker encoder");

  // Encode reference audio without manual speaker_embedding -> CAM++ extracts
  // [1, 6] speaker embedding automatically!
  std::vector<float> ref_samples(8000);
  for (size_t i = 0; i < ref_samples.size(); ++i) {
    ref_samples[i] = 0.2f * std::sin(0.05f * static_cast<float>(i));
  }
  const ReferenceConditioning ref =
      model.EncodeReferenceAudio(ref_samples, model.SampleRate());
  Require(ref.speaker_embedding.has_value() &&
              ref.speaker_embedding->shape() == mx::Shape({1, 6}),
          "CAM++ must automatically extract [1, spk_in_dim] speaker embedding");

  GenerationOptions opts;
  opts.task_type = TaskType::kTts;
  opts.text = "Hello Base.";
  opts.reference_text = "Ref.";
  opts.language = "English";
  opts.n_timesteps = 3;
  opts.inference_cfg = 2.0f;
  opts.min_patches = 3;
  opts.max_patches = 6;
  opts.seed = 99;

  std::vector<float> streamed;
  const std::atomic<bool> cancel(false);
  const SynthesisResult result =
      model.Synthesize(opts, ref, cancel, [&](std::vector<float> chunk) {
        streamed.insert(streamed.end(), chunk.begin(), chunk.end());
      });
  Require(result.patch_count == 3, "Base variant expected 3 patches");
  RequireCloseVec(streamed,
                  model.DecodeLatents(result.generated_latents, ref.latents),
                  1e-4f, "Base disk-loaded streamed vs offline DecodeLatents");
}

void TestCancellationAndValidation() {
  const auto model = MakeInMemoryModel(Variant::kInstruct, 401);
  const ReferenceConditioning ref =
      model->EncodeReferenceAudio(std::vector<float>(64, 0.1f), 24000);

  // Pre-set cancellation throws GenerationCancelled immediately.
  GenerationOptions opts;
  opts.task_type = TaskType::kTts;
  opts.text = "Cancel me";
  opts.reference_text = "Ref";
  opts.n_timesteps = 2;
  opts.min_patches = 2;
  opts.max_patches = 4;
  const std::atomic<bool> cancelled(true);
  RequireThrows<omni_common::GenerationCancelled>(
      [&] {
        model->Synthesize(opts, ref, cancelled, [](std::vector<float>) {});
      },
      "cancelled synthesis must throw GenerationCancelled");

  const std::atomic<bool> active(false);
  // Missing reference for Instruct TTS.
  RequireThrows<std::invalid_argument>(
      [&] {
        model->Synthesize(opts, std::nullopt, active,
                          [](std::vector<float>) {});
      },
      "Instruct TTS without reference audio");
  // VoiceDesign with reference audio.
  GenerationOptions vd_opts = opts;
  vd_opts.task_type = TaskType::kVoiceDesign;
  vd_opts.instructions = "Deep voice";
  RequireThrows<std::invalid_argument>(
      [&] {
        model->Synthesize(vd_opts, ref, active, [](std::vector<float>) {});
      },
      "VoiceDesign rejects reference audio");
  // A Speaker checkpoint fails when its config is read.
  RequireThrows<std::invalid_argument>(
      [] {
        nlohmann::json speaker = MakeSmallModelConfigJson(Variant::kInstruct);
        speaker["text_latent_interleave_ratio"] = {1, 2};
        FireRedTTS3Config::FromJson(speaker);
      },
      "Speaker checkpoint");
  // Invalid task_type strings and HTTP rejection of "tts" alias.
  RequireThrows<std::invalid_argument>(
      [] { (void)ParseTaskType("InvalidTask"); }, "unknown task_type");
  Require(ParseTaskType("tts", /*allow_tts_alias=*/true) == TaskType::kTts,
          "CLI ParseTaskType allows tts alias");
  Require(ParseTaskType("Base", /*allow_tts_alias=*/false) == TaskType::kTts,
          "HTTP ParseTaskType accepts Base");
  RequireThrows<std::invalid_argument>(
      [] { (void)ParseTaskType("tts", /*allow_tts_alias=*/false); },
      "HTTP ParseTaskType rejects tts");
  RequireThrows<std::invalid_argument>(
      [] { (void)ParseTaskType("TTS", /*allow_tts_alias=*/false); },
      "HTTP ParseTaskType rejects TTS");
  // Default text-phase sampling (VoiceDesign vs other tasks).
  const auto vd_sampling =
      firered_tts3::DefaultTextSampling(TaskType::kVoiceDesign);
  Require(std::fabs(vd_sampling.temperature - 0.7f) < 1e-6f &&
              std::fabs(vd_sampling.top_p - 0.8f) < 1e-6f &&
              vd_sampling.top_k == 20,
          "VoiceDesign default text sampling must be 0.7 / 0.8 / 20");
  const auto tts_sampling = firered_tts3::DefaultTextSampling(TaskType::kTts);
  Require(tts_sampling.temperature == 0.0f && tts_sampling.top_p == 1.0f &&
              tts_sampling.top_k == 0,
          "non-VoiceDesign default text sampling must be greedy");
  // Acoustic instruction formatting.
  Require(FormatAcousticInstruction("Speed", 1.25) ==
                  "adjust the speed to 1.2x" ||
              FormatAcousticInstruction("Speed", 1.25) ==
                  "adjust the speed to 1.3x",
          "Speed instruction formatting");
  Require(FormatAcousticInstruction("Pitch", 1.0) ==
              "shift the pitch by 1 step",
          "singular Pitch instruction formatting");
  Require(FormatAcousticInstruction("Pitch", -2.0) ==
              "shift the pitch by -2 steps",
          "plural Pitch instruction formatting");
  Require(FormatAcousticInstruction("Volume", 0.8) ==
              "adjust the volume to 0.8",
          "Volume instruction formatting");
}

void TestBFloat16MixedPrecisionLoadingAndSynthesis() {
  auto data = MakeSyntheticWeights(Variant::kInstruct, 501, false);
  const auto norm_root =
      NormalizeRootWeights(data.raw_root_weights, mx::bfloat16);
  const auto prep_redae =
      firered_tts3::PrepareRedAEWeights(data.redae_weights, mx::bfloat16);

  // Verify heavy compute modules cast to bfloat16 while sensitive heads stay
  // float32.
  Require(norm_root.at("backbone_llm.embed_tokens.weight").dtype() ==
              mx::bfloat16,
          "backbone embed_tokens must cast to bfloat16");
  Require(norm_root.at("dit.in_proj.weight").dtype() == mx::bfloat16,
          "DiT weights must cast to bfloat16");
  Require(norm_root.at("patch_encoder.in_proj.weight").dtype() == mx::bfloat16,
          "PatchEncoder weights must cast to bfloat16");
  Require(norm_root.at("dit_head.weight").dtype() == mx::float32,
          "dit_head must remain float32");
  Require(norm_root.at("stop_head.weight").dtype() == mx::float32,
          "stop_head must remain float32");
  Require(prep_redae.at("encoder.in_proj.0.weight").dtype() == mx::bfloat16,
          "RedAE encoder weights must cast to bfloat16");
  Require(prep_redae.at("decoder.in_proj.weight").dtype() == mx::bfloat16,
          "RedAE decoder backbone weights must cast to bfloat16");
  Require(prep_redae.at("decoder.istft_head.out.weight").dtype() == mx::float32,
          "RedAE istft_head.out must remain float32");

  // Run full Instruct TTS synthesis with mixed bf16/fp32 weights and verify
  // streamed waveform matches offline DecodeLatents.
  FireRedTTS3Config cfg = FireRedTTS3Config::FromJson(data.config_json);
  omni_common::Checkpoint root_ckpt(norm_root, nlohmann::json::object());
  omni_common::Checkpoint redae_ckpt(prep_redae, nlohmann::json::object());
  const FireRedTTS3Model model(std::move(cfg), std::move(root_ckpt),
                               std::move(redae_ckpt),
                               MakeByteLevelTokenizerJson());
  const ReferenceConditioning ref =
      model.EncodeReferenceAudio(std::vector<float>(128, 0.1f), 24000);
  GenerationOptions opts;
  opts.task_type = TaskType::kTts;
  opts.text = "Hello bf16.";
  opts.reference_text = "Ref.";
  opts.n_timesteps = 3;
  opts.inference_cfg = 2.0f;
  opts.min_patches = 3;
  opts.max_patches = 6;
  opts.seed = 123;
  std::vector<float> streamed;
  const std::atomic<bool> cancel(false);
  const SynthesisResult res =
      model.Synthesize(opts, ref, cancel, [&](std::vector<float> chunk) {
        streamed.insert(streamed.end(), chunk.begin(), chunk.end());
      });
  Require(res.patch_count == 3, "bf16 Instruct TTS expected 3 patches");
  const std::vector<float> offline =
      model.DecodeLatents(res.generated_latents, ref.latents);
  RequireCloseVec(streamed, offline, 2e-2f,
                  "bf16 mixed-precision streamed vs offline DecodeLatents");
}

} // namespace

int main() {
  try {
    TestInstructTtsStreamingAndDeterminism();
    TestInstructVoiceDesignAndEdits();
    TestBaseVariantEndToEndAndDiskLoader();
    TestCancellationAndValidation();
    TestBFloat16MixedPrecisionLoadingAndSynthesis();
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "PASS: firered_tts3_model_test\n";
  return 0;
}
