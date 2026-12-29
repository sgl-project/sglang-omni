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
#include "common/campplus.h"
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
using omni_test::AddLinear;
using omni_test::AddQwen3Layers;
using omni_test::NormWeights;
using omni_test::RandomMatrix;
using omni_test::Require;
using omni_test::RequireClose;
using omni_test::RequireThrows;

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

SyntheticCheckpointData MakeSyntheticWeights(Variant variant, uint32_t seed) {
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
    root.emplace(
        "backbone_llm.lm_head.weight",
        RandomMatrix(rng, {cfg.backbone.vocab_size, cfg.backbone.hidden_size},
                     0.25f));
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

// A 6-dim CAM++ as convert_firered_tts3_campp.py writes it.
omni_common::WeightMap MakeCampPlusWeights() {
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
                mx::full({32, 3, 3, 1}, 0.02f, mx::float32));
  add_bn("head.bn1", 32, true);
  for (const std::string &layer : {"head.layer1", "head.layer2"}) {
    campp.emplace(layer + ".0.conv1.weight",
                  mx::full({32, 3, 3, 32}, 0.01f, mx::float32));
    add_bn(layer + ".0.bn1", 32, true);
    campp.emplace(layer + ".0.conv2.weight",
                  mx::full({32, 3, 3, 32}, 0.01f, mx::float32));
    add_bn(layer + ".0.bn2", 32, true);
    campp.emplace(layer + ".0.shortcut.0.weight",
                  mx::full({32, 1, 1, 32}, 0.01f, mx::float32));
    add_bn(layer + ".0.shortcut.1", 32, true);
    campp.emplace(layer + ".1.conv1.weight",
                  mx::full({32, 3, 3, 32}, 0.01f, mx::float32));
    add_bn(layer + ".1.bn1", 32, true);
    campp.emplace(layer + ".1.conv2.weight",
                  mx::full({32, 3, 3, 32}, 0.01f, mx::float32));
    add_bn(layer + ".1.bn2", 32, true);
  }
  campp.emplace("head.conv2.weight",
                mx::full({32, 3, 3, 32}, 0.01f, mx::float32));
  add_bn("head.bn2", 32, true);
  campp.emplace("tdnn.linear.weight",
                mx::full({128, 5, 320}, 0.005f, mx::float32));
  add_bn("tdnn.nonlinear.0", 128, true);
  int ch = 128;
  for (int b = 0; b < 3; ++b) {
    for (int l = 0; l < omni_common::kCamPlusBlockLayerCounts[b]; ++l) {
      const std::string p = omni_common::CamPlusLayerPrefix(b, l);
      add_bn(p + ".nonlinear1.0", ch, true);
      campp.emplace(p + ".linear1.weight",
                    mx::full({128, 1, ch}, 0.005f, mx::float32));
      add_bn(p + ".nonlinear2.0", 128, true);
      campp.emplace(p + ".cam_layer.linear_local.weight",
                    mx::full({32, 3, 128}, 0.005f, mx::float32));
      campp.emplace(p + ".cam_layer.linear1.weight",
                    mx::full({64, 1, 128}, 0.005f, mx::float32));
      campp.emplace(p + ".cam_layer.linear1.bias",
                    mx::zeros({64}, mx::float32));
      campp.emplace(p + ".cam_layer.linear2.weight",
                    mx::full({32, 1, 64}, 0.005f, mx::float32));
      campp.emplace(p + ".cam_layer.linear2.bias",
                    mx::zeros({32}, mx::float32));
      ch += 32;
    }
    const std::string t = "transits." + std::to_string(b);
    add_bn(t + ".nonlinear.0", ch, true);
    campp.emplace(t + ".linear.weight",
                  mx::full({ch / 2, 1, ch}, 0.005f, mx::float32));
    ch /= 2;
  }
  add_bn("out_nonlinear.0", ch, true);
  campp.emplace("dense.linear.weight",
                mx::full({6, 1, ch * 2}, 0.01f, mx::float32));
  add_bn("dense.nonlinear.0", 6, false);
  return campp;
}

// A model loaded from a synthetic checkpoint on disk, and a RedAE decoder of
// its own to check the streamed audio with.
class TestModel {
public:
  TestModel(Variant variant, uint32_t seed, bool full_precision = true)
      : TestModel(MakeSyntheticWeights(variant, seed), variant,
                  full_precision) {}

  const FireRedTTS3Model &operator*() const { return *model_; }
  const FireRedTTS3Model *operator->() const { return model_.get(); }

  ReferenceConditioning Reference(const std::vector<float> &samples,
                                  TaskType task_type = TaskType::kTts) const {
    return model_->EncodeReferenceWav(
        omni_common::WavBytes(omni_common::Pcm16Bytes(samples),
                              model_->SampleRate()),
        task_type);
  }

  // Requires that streamed is result's latents, after reference's when given,
  // decoded in one call.
  void RequireStreamMatches(const std::vector<float> &streamed,
                            const SynthesisResult &result,
                            const std::optional<ReferenceConditioning> &prompt,
                            float atol, std::string_view label) const {
    const mx::array latents =
        prompt.has_value()
            ? mx::concatenate({prompt->latents, result.generated_latents}, 1)
            : result.generated_latents;
    const int prompt_frames = prompt.has_value() ? prompt->latents.shape(1) : 0;
    firered_tts3::RedAEDecoderState state;
    const mx::array audio = redae_decoder_.DecodeStream(
        mx::divide(latents, mx::array(model_->config().side_path.redae_scale)),
        state, /*last_chunk=*/true);
    RequireClose(
        mx::array(streamed.data(), {1, static_cast<int>(streamed.size())},
                  mx::float32),
        mx::slice(audio,
                  {0, prompt_frames * model_->config().redae.DownsampleRate()},
                  audio.shape()),
        atol, label);
  }

private:
  TestModel(SyntheticCheckpointData data, Variant variant, bool full_precision)
      : redae_checkpoint_(firered_tts3::PrepareRedAEWeights(
                              data.redae_weights,
                              full_precision ? mx::float32 : mx::bfloat16),
                          nlohmann::json::object()),
        redae_decoder_(redae_checkpoint_,
                       FireRedTTS3Config::FromJson(data.config_json).redae) {
    const omni_test::TempDir dir("sglang_omni_firered_tts3_test", "model");
    std::filesystem::create_directories(dir.path() / "redae");
    std::ofstream(dir.path() / "config.json") << data.config_json;
    std::ofstream(dir.path() / "tokenizer.json")
        << MakeByteLevelTokenizerJson();
    mx::save_safetensors((dir.path() / "model.safetensors").string(),
                         data.raw_root_weights);
    mx::save_safetensors((dir.path() / "redae" / "model.safetensors").string(),
                         data.redae_weights);
    if (variant == Variant::kBase) {
      std::filesystem::create_directories(dir.path() / "campp");
      mx::save_safetensors(
          (dir.path() / "campp" / "model.safetensors").string(),
          MakeCampPlusWeights());
    } else {
    }
    omni_common::SetLoadTimeQuantization(!full_precision);
    model_ = std::make_unique<FireRedTTS3Model>(dir.path());
    omni_common::SetLoadTimeQuantization(true);
  }

  omni_common::Checkpoint redae_checkpoint_;
  firered_tts3::RedAEAudioDecoder redae_decoder_;
  std::unique_ptr<FireRedTTS3Model> model_;
};

void TestInstructTtsStreamingAndDeterminism() {
  const TestModel model(Variant::kInstruct, 101);

  // Unaligned reference audio length (70 samples -> left-padded to 128 = 2
  // patches of 4 frames * 16 samples/frame).
  std::vector<float> ref_samples(70);
  for (size_t i = 0; i < ref_samples.size(); ++i) {
    ref_samples[i] = 0.25f * std::sin(0.2f * static_cast<float>(i));
  }
  const ReferenceConditioning ref = model.Reference(ref_samples);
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

  model.RequireStreamMatches(streamed_audio, result, ref, 1e-4f,
                             "Instruct TTS streamed vs whole audio");

  // Deterministic reproducibility with the same seed.
  std::vector<float> repeat_audio;
  const SynthesisResult repeat =
      model->Synthesize(opts, ref, cancel, [&](std::vector<float> chunk) {
        repeat_audio.insert(repeat_audio.end(), chunk.begin(), chunk.end());
      });
  Require(repeat.patch_count == result.patch_count,
          "deterministic repeat patch_count mismatch");
  Require(repeat_audio == streamed_audio, "a seed must repeat its audio");
}

void TestInstructVoiceDesignAndEdits() {
  // VoiceDesign: text AR phase -> double <|sosp|> -> audio patch generation.
  {
    const TestModel model(Variant::kInstruct, 201);
    GenerationOptions opts;
    opts.task_type = TaskType::kVoiceDesign;
    opts.text = "Testing voice design.";
    opts.instructions = "Warm calm narrator";
    opts.text_sampling = firered_tts3::DefaultTextSampling(opts.task_type);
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
    model.RequireStreamMatches(streamed, result, std::nullopt, 1e-4f,
                               "VoiceDesign streamed vs whole audio");
  }

  // AcousticEdit & SemanticEdit (<|image_pad|> scatter).
  {
    const TestModel model(Variant::kInstruct, 202);
    const ReferenceConditioning src =
        model.Reference(std::vector<float>(128, 0.1f), TaskType::kAcousticEdit);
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
    model.RequireStreamMatches(acoustic_wav, acoustic_res, std::nullopt, 1e-4f,
                               "AcousticEdit streamed vs whole audio");

    GenerationOptions semantic_opts;
    semantic_opts.task_type = TaskType::kSemanticEdit;
    semantic_opts.instructions = "Change tone to cheerful";
    semantic_opts.text_sampling =
        firered_tts3::DefaultTextSampling(semantic_opts.task_type);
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
    model.RequireStreamMatches(semantic_wav, semantic_res, std::nullopt, 1e-4f,
                               "SemanticEdit streamed vs whole audio");
  }
}

void TestBaseVariant() {
  const TestModel model(Variant::kBase, 301);
  std::vector<float> ref_samples(8000);
  for (size_t i = 0; i < ref_samples.size(); ++i) {
    ref_samples[i] = 0.2f * std::sin(0.05f * static_cast<float>(i));
  }
  const ReferenceConditioning ref = model.Reference(ref_samples);
  Require(ref.speaker_embedding.has_value() &&
              ref.speaker_embedding->shape() == mx::Shape({1, 6}),
          "Base must take a [1, spk_in_dim] speaker embedding");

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
      model->Synthesize(opts, ref, cancel, [&](std::vector<float> chunk) {
        streamed.insert(streamed.end(), chunk.begin(), chunk.end());
      });
  Require(result.patch_count == 3, "Base variant expected 3 patches");
  model.RequireStreamMatches(streamed, result, ref, 1e-4f,
                             "Base streamed vs whole audio");
}

void TestCancellationAndValidation() {
  const TestModel model(Variant::kInstruct, 401);
  const ReferenceConditioning ref =
      model.Reference(std::vector<float>(64, 0.1f));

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
  RequireThrows<std::invalid_argument>(
      [] { (void)ParseTaskType("InvalidTask"); }, "unknown task_type");
  Require(ParseTaskType("voice_design") == TaskType::kVoiceDesign,
          "task_type ignores case, _ and -");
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
  const auto data = MakeSyntheticWeights(Variant::kInstruct, 501);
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

  const TestModel model(Variant::kInstruct, 501, /*full_precision=*/false);
  const ReferenceConditioning ref =
      model.Reference(std::vector<float>(128, 0.1f));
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
      model->Synthesize(opts, ref, cancel, [&](std::vector<float> chunk) {
        streamed.insert(streamed.end(), chunk.begin(), chunk.end());
      });
  Require(res.patch_count == 3, "bf16 Instruct TTS expected 3 patches");
  model.RequireStreamMatches(streamed, res, ref, 2e-2f,
                             "bfloat16 streamed vs whole audio");
}

} // namespace

int main() {
  try {
    TestInstructTtsStreamingAndDeterminism();
    TestInstructVoiceDesignAndEdits();
    TestBaseVariant();
    TestCancellationAndValidation();
    TestBFloat16MixedPrecisionLoadingAndSynthesis();
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "PASS: firered_tts3_model_test\n";
  return 0;
}
