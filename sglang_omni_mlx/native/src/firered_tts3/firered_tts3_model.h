// SPDX-License-Identifier: Apache-2.0
// End-to-end native MLX FireRedTTS3 model: Qwen3 backbone, PatchEncoder, DiT
// flow-matching sampler, and streaming RedAE codec.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/campplus.h"
#include "common/generation.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "common/tokenizer.h"
#include "firered_tts3/firered_tts3_dit.h"
#include "firered_tts3/firered_tts3_redae.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace firered_tts3 {

enum class Variant { kBase, kInstruct };

enum class TaskType { kTts, kVoiceDesign, kSemanticEdit, kAcousticEdit };

std::string VariantName(Variant variant);
std::string TaskTypeName(TaskType task_type);
TaskType ParseTaskType(std::string_view value);
// Whether the task changes a recording rather than speaking new text.
bool IsEdit(TaskType task_type);
float DefaultGuidanceScale(Variant variant, TaskType task_type, float fallback);
bool IsSupportedLanguage(std::string_view language);

struct FireRedTTS3Config {
  Variant variant = Variant::kInstruct;
  omni_common::Qwen3DecoderConfig backbone;
  SidePathConfig side_path;
  RedAEConfig redae;
  bool use_lm_head = false;

  int default_n_timesteps = 10;
  float default_inference_cfg = 2.0f;
  float default_stop_threshold = 0.5f;
  int default_min_patches = 6;
  int default_max_patches = 400;

  static FireRedTTS3Config FromJson(const nlohmann::json &config);
};

struct TextSamplingOptions {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
};

// Returns the reference text-phase sampling defaults (VoiceDesign: 0.7 / 0.8 /
// 20; all other tasks greedy).
TextSamplingOptions DefaultTextSampling(TaskType task_type);

struct GenerationOptions {
  TaskType task_type = TaskType::kTts;
  std::string text;
  std::optional<std::string> instructions;
  std::optional<std::string> reference_text;
  std::string language = "Chinese";

  int n_timesteps = 10;
  float inference_cfg = 2.0f;
  float stop_threshold = 0.5f;
  int min_patches = 6;
  int max_patches = 400;
  int max_text_tokens = 200;
  std::optional<uint64_t> seed = std::nullopt;
  TextSamplingOptions text_sampling;
  // When true, uses (1, 2, 4) patch ramp for incremental RedAE decoding.
  bool stream_ramp = true;
};

// Throws std::invalid_argument unless variant can serve options, with or
// without reference audio. Text fields count as given when not blank.
void ValidateOptions(Variant variant, const GenerationOptions &options,
                     bool has_reference_audio);

struct ReferenceConditioning {
  // Working-domain latents [1, frames, redae_dim] scaled by redae_scale, fp32.
  mlx::core::array latents;
  // Base variant speaker embedding [1, spk_in_dim], fp32, when available.
  std::optional<mlx::core::array> speaker_embedding = std::nullopt;
};

struct SynthesisResult {
  omni_common::FinishReason finish_reason = omni_common::FinishReason::kStop;
  size_t prompt_token_count = 0;
  int patch_count = 0;
  int text_token_count = 0;
  std::string generated_text;
  // Working-domain generated latents [1, patch_count * patch_size, redae_dim],
  // float32 (scaled by redae_scale).
  mlx::core::array generated_latents;
};

// Normalizes root checkpoint keys across Instruct (backbone_llm.model.*) and
// Base (backbone_llm.*) layouts, maps backbone_llm.lm_head.* to
// backbone_llm.output_projection.*, and prepares side-path weights (unfolded
// DiT Conv1d and fused attention QKV). The backbone, PatchEncoder and DiT
// compute in dtype; dit_head, stop_head and the speaker projections stay in
// float32.
omni_common::WeightMap NormalizeRootWeights(omni_common::WeightMap weights,
                                            mlx::core::Dtype dtype);

// Casts RedAE to dtype except istft_head, which stays in float32.
omni_common::WeightMap PrepareRedAEWeights(omni_common::WeightMap weights,
                                           mlx::core::Dtype dtype);

// Formats a FireRedTTS3-Instruct ChatML prompt.
std::string FormatChatMlPrompt(const std::string &input_text,
                               int audio_input_patch_count = 0,
                               const std::string &output_text = "",
                               int audio_output_patch_count = 0);

// Formats an acoustic-edit instruction from attribute ("Speed"/"Pitch"/
// "Volume") and numeric value.
std::string FormatAcousticInstruction(std::string_view attribute, double value);

// The Instruct tokenizer's ids of the tokens the model handles itself; throws
// std::invalid_argument when the tokenizer has no such token.
struct InstructTokens {
  explicit InstructTokens(const omni_common::Tokenizer &tokenizer);

  int latent_in_pad = 0;
  int latent_out_pad = 0;
  int audio_start = 0;
  int text_end = 0;
};

class FireRedTTS3Model {
public:
  // Computes in bfloat16 with 8-bit layers, or in float32 as stored without
  // omni_common::LoadTimeQuantization.
  explicit FireRedTTS3Model(const std::filesystem::path &model_directory);

  FireRedTTS3Model(
      FireRedTTS3Config config, omni_common::Checkpoint root_checkpoint,
      omni_common::Checkpoint redae_checkpoint,
      const nlohmann::json &tokenizer_json,
      std::optional<omni_common::WeightMap> campp_weights = std::nullopt);

  FireRedTTS3Model(const FireRedTTS3Model &) = delete;
  FireRedTTS3Model &operator=(const FireRedTTS3Model &) = delete;

  // Resamples to RedAE sample rate, left-pads to a multiple of
  // DownsampleRate * patch_size, encodes with RedAEAudioEncoder, and scales by
  // redae_scale.
  ReferenceConditioning EncodeReferenceAudio(
      const std::vector<float> &samples, int sample_rate,
      std::optional<double> max_seconds = std::nullopt,
      std::optional<mlx::core::array> speaker_embedding = std::nullopt) const;

  ReferenceConditioning EncodeReferenceWav(
      std::string_view wav_bytes,
      std::optional<double> max_seconds = std::nullopt,
      std::optional<mlx::core::array> speaker_embedding = std::nullopt) const;

  // Runs end-to-end prompt embedding, optional text AR phase (VoiceDesign /
  // SemanticEdit), autoregressive flow-matching patch generation, and
  // incremental RedAE decoding (emitting float32 PCM chunks to on_audio).
  SynthesisResult
  Synthesize(const GenerationOptions &options,
             const std::optional<ReferenceConditioning> &reference,
             const std::atomic<bool> &cancel,
             const std::function<void(std::vector<float>)> &on_audio,
             const std::function<void()> &check_deadline = {}) const;

  // Decodes working-domain generated latents [1, frames, redae_dim] in one
  // pass with optional prompt left-context trimming.
  std::vector<float> DecodeLatents(const mlx::core::array &generated_latents,
                                   const std::optional<mlx::core::array>
                                       &prompt_latents = std::nullopt) const;

  const FireRedTTS3Config &config() const { return config_; }
  Variant variant() const { return config_.variant; }
  int SampleRate() const { return config_.redae.audio_sample_rate; }
  const omni_common::Qwen3Decoder &backbone() const { return backbone_; }
  const PatchEncoder &patch_encoder() const { return patch_encoder_; }
  const DiT &dit() const { return dit_; }
  const SidePathHeads &heads() const { return heads_; }
  const RedAEAudioEncoder &redae_encoder() const { return redae_encoder_; }
  const RedAEAudioDecoder &redae_decoder() const { return redae_decoder_; }
  const omni_common::Tokenizer &tokenizer() const { return tokenizer_; }
  bool HasSpeakerEncoder() const { return campp_.has_value(); }

private:
  struct LoadedBundle {
    FireRedTTS3Config config;
    omni_common::Checkpoint root_checkpoint;
    omni_common::Checkpoint redae_checkpoint;
    std::optional<omni_common::WeightMap> campp_weights;
  };
  static LoadedBundle LoadBundle(const std::filesystem::path &model_directory);
  FireRedTTS3Model(LoadedBundle bundle,
                   const std::filesystem::path &model_directory);

  struct PreparedPrompt {
    mlx::core::array embeddings;
    size_t token_count = 0;
    int prompt_patch_count = 0;
    bool has_text_phase = false;
    std::optional<mlx::core::array> prompt_latents;
    std::optional<mlx::core::array> speaker_dit_conditioning;
  };

  PreparedPrompt
  BuildPrompt(const GenerationOptions &options,
              const std::optional<ReferenceConditioning> &reference) const;

  FireRedTTS3Config config_;
  omni_common::Checkpoint root_checkpoint_;
  omni_common::Checkpoint redae_checkpoint_;
  omni_common::Tokenizer tokenizer_;
  omni_common::Qwen3Decoder backbone_;
  PatchEncoder patch_encoder_;
  DiT dit_;
  SidePathHeads heads_;
  RedAEAudioEncoder redae_encoder_;
  RedAEAudioDecoder redae_decoder_;
  std::optional<omni_common::CamPlusEncoder> campp_;
  mlx::core::Dtype backbone_dtype_;
  // Only Instruct prompts and text phases use these.
  std::optional<InstructTokens> instruct_tokens_;
};

} // namespace firered_tts3
