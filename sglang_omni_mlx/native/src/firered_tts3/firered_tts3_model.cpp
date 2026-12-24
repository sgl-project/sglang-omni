// SPDX-License-Identifier: Apache-2.0
#include "firered_tts3/firered_tts3_model.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "common/kv_cache.h"
#include "common/reference_audio.h"
#include "common/text.h"
#include "firered_tts3/firered_tts3_campp.h"

namespace firered_tts3 {

namespace mx = mlx::core;

namespace {

constexpr const char *kBackbonePrefix = "backbone_llm";
constexpr const char *kChatMlLatentInPad = "<|image_pad|>";
constexpr const char *kChatMlLatentOutPad = "<|video_pad|>";
constexpr int kDefaultLatentInPadId = 151655;
constexpr int kDefaultLatentOutPadId = 151656;
constexpr int kDefaultAudioSosId = 151669;
constexpr int kDefaultTextEotId = 151677;
// Quantize backbone Qwen3, DiT block projections (including unfolded Conv1d),
// PatchEncoder blocks, and RedAE Qwen3 layers to 8-bit at load while keeping
// embeddings, AdaLN, stop/conditioning heads, and RedAE spectral heads
// unquantized.
constexpr int kLayerQuantizationBits = 8;
constexpr int kQuantizationGroupSize = 64;
constexpr int kCamPlusSampleRate = 16000;
constexpr std::array<int, 3> kStreamChunkPatchRamp = {1, 2, 4};

constexpr std::array<const char *, 43> kSupportedLanguages = {
    "Chinese",    "English",    "Cantonese",   "Japanese",    "Korean",
    "Spanish",    "French",     "Russian",     "Arabic",      "Turkish",
    "Indonesian", "Portuguese", "Italian",     "Dutch",       "Vietnamese",
    "German",     "Ukrainian",  "Thai",        "Polish",      "Romanian",
    "Greek",      "Czech",      "Finnish",     "Hindi",       "ZH_Anhui",
    "ZH_Fujian",  "ZH_Gansu",   "ZH_Guizhou",  "ZH_Hebei",    "ZH_Henan",
    "ZH_Hubei",   "ZH_Hunan",   "ZH_Jiangxi",  "ZH_Liaoning", "ZH_Minnan",
    "ZH_Ningxia", "ZH_Shaanxi", "ZH_Shandong", "ZH_Shanghai", "ZH_Shanxi",
    "ZH_Sichuan", "ZH_Tianjin", "ZH_Wenzhou"};
constexpr std::array<const char *, 2> kExtraDialects = {"ZH_Wu", "ZH_Yunnan"};

int RootLayerBits(const std::string &name) {
  if (name.starts_with("backbone_llm.layers.") ||
      name.starts_with("patch_encoder.blocks.")) {
    return kLayerQuantizationBits;
  } else if (name.starts_with("dit.blocks.") &&
             name.find(".adaLN_modulation.") == std::string::npos) {
    return kLayerQuantizationBits;
  } else {
    return 0;
  }
}

int RedAELayerBits(const std::string &name) {
  if (name.starts_with("encoder.model.layers.") ||
      name.starts_with("decoder.model.layers.")) {
    return kLayerQuantizationBits;
  } else {
    return 0;
  }
}

Variant DetectVariant(const nlohmann::json &config) {
  if (config.contains("text_latent_interleave_ratio") &&
      !config.at("text_latent_interleave_ratio").is_null()) {
    return Variant::kSpeaker;
  } else if (config.contains("spk_in_dim") &&
             !config.at("spk_in_dim").is_null()) {
    return Variant::kBase;
  } else if (config.value("use_lm_head", false)) {
    return Variant::kInstruct;
  } else {
    throw std::invalid_argument(
        "unrecognized FireRedTTS3 checkpoint: none of "
        "text_latent_interleave_ratio, spk_in_dim, or use_lm_head is set");
  }
}

std::string StripSuffix(std::string text, std::string_view suffix) {
  if (text.size() >= suffix.size() &&
      text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0) {
    text.erase(text.size() - suffix.size());
  } else {
  }
  return text;
}

std::string RepeatString(std::string_view unit, int count) {
  std::string out;
  out.reserve(unit.size() * static_cast<size_t>(std::max(0, count)));
  for (int i = 0; i < count; ++i) {
    out.append(unit);
  }
  return out;
}

mx::Dtype EmbeddingDtype(const omni_common::Checkpoint &checkpoint) {
  const std::string name = std::string(kBackbonePrefix) + ".embed_tokens";
  if (checkpoint.Has(name + ".scales")) {
    return checkpoint.Weight(name + ".scales").dtype();
  } else {
    return checkpoint.Weight(name + ".weight").dtype();
  }
}

// Replaces every position in token_ids equal to pad_token_id with the
// corresponding row of patch_embeddings [1, patch_count, hidden].
mx::array ScatterPatchEmbeddings(const std::vector<int> &token_ids,
                                 const mx::array &token_embeddings,
                                 int pad_token_id,
                                 const mx::array &patch_embeddings,
                                 std::string_view label) {
  const int hidden = token_embeddings.shape(2);
  const mx::array cast_patches =
      mx::astype(patch_embeddings, token_embeddings.dtype());
  const int expected_patches = cast_patches.shape(1);
  int slot_count = 0;
  for (int id : token_ids) {
    if (id == pad_token_id) {
      ++slot_count;
    } else {
    }
  }
  if (slot_count != expected_patches) {
    throw std::runtime_error(
        "FireRedTTS3 " + std::string(label) + " slot mismatch: prompt has " +
        std::to_string(slot_count) + " placeholder tokens but audio has " +
        std::to_string(expected_patches) + " patches");
  } else {
  }

  std::vector<mx::array> segments;
  const int total = static_cast<int>(token_ids.size());
  int cursor = 0;
  int patch_cursor = 0;
  while (cursor < total) {
    if (token_ids[static_cast<size_t>(cursor)] == pad_token_id) {
      int run_end = cursor;
      while (run_end < total &&
             token_ids[static_cast<size_t>(run_end)] == pad_token_id) {
        ++run_end;
      }
      const int run_len = run_end - cursor;
      segments.push_back(mx::slice(cast_patches, {0, patch_cursor, 0},
                                   {1, patch_cursor + run_len, hidden}));
      patch_cursor += run_len;
      cursor = run_end;
    } else {
      int run_end = cursor;
      while (run_end < total &&
             token_ids[static_cast<size_t>(run_end)] != pad_token_id) {
        ++run_end;
      }
      segments.push_back(
          mx::slice(token_embeddings, {0, cursor, 0}, {1, run_end, hidden}));
      cursor = run_end;
    }
  }
  return segments.size() == 1 ? segments[0] : mx::concatenate(segments, 1);
}

int SampleTextToken(const mx::array &last_logits,
                    const TextSamplingOptions &options, std::mt19937_64 &rng) {
  if (options.temperature <= 0.0f) {
    const mx::array id = mx::argmax(last_logits, -1);
    mx::eval(id);
    return static_cast<int>(id.item<uint32_t>());
  } else {
  }
  const mx::array neg_inf =
      mx::array(-std::numeric_limits<float>::infinity(), mx::float32);
  mx::array logits = mx::reshape(mx::astype(last_logits, mx::float32),
                                 {1, static_cast<int>(last_logits.size())});
  if (options.temperature != 1.0f) {
    logits = mx::multiply(logits, mx::array(1.0f / options.temperature));
  } else {
  }
  const int vocab = logits.shape(1);
  if (options.top_k > 0 && options.top_k < vocab) {
    const int kth = vocab - options.top_k;
    const mx::array threshold =
        mx::slice(mx::partition(logits, kth, -1), {0, kth}, {1, kth + 1});
    logits = mx::where(mx::less(logits, threshold), neg_inf, logits);
  } else {
  }
  if (options.top_p > 0.0f && options.top_p < 1.0f) {
    const mx::array log_probs =
        mx::subtract(logits, mx::logsumexp(logits, -1, true));
    const mx::array sorted_ids = mx::argsort(log_probs, -1);
    const mx::array cumulative =
        mx::cumsum(mx::take_along_axis(mx::exp(log_probs), sorted_ids, -1), -1);
    const mx::array inverse_ids = mx::put_along_axis(
        mx::zeros_like(sorted_ids), sorted_ids,
        mx::reshape(mx::arange(vocab, sorted_ids.dtype()), {1, vocab}), -1);
    const mx::array kept = mx::logical_or(
        mx::greater(mx::take_along_axis(cumulative, inverse_ids, -1),
                    mx::array(1.0f - options.top_p)),
        mx::equal(log_probs, mx::max(log_probs, -1, true)));
    logits = mx::where(kept, logits, neg_inf);
  } else {
  }
  const mx::array probs =
      mx::exp(mx::subtract(logits, mx::logsumexp(logits, -1, true)));
  mx::eval(probs);
  const float *p = probs.data<float>();
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  double draw = uniform(rng);
  int chosen = vocab - 1;
  for (int i = 0; i < vocab; ++i) {
    draw -= static_cast<double>(p[i]);
    if (draw <= 0.0) {
      chosen = i;
      break;
    } else {
    }
  }
  return chosen;
}

mx::array DrawStandardNormal(std::mt19937_64 &rng, const mx::Shape &shape) {
  size_t count = 1;
  for (int dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> values(count);
  for (float &v : values) {
    v = dist(rng);
  }
  return mx::array(values.data(), shape, mx::float32);
}

std::vector<float> ArrayToVector(const mx::array &waveform) {
  const mx::array flat = mx::reshape(mx::astype(waveform, mx::float32), {-1});
  mx::eval(flat);
  if (flat.size() == 0) {
    return {};
  } else {
    const float *data = flat.data<float>();
    return std::vector<float>(data, data + flat.size());
  }
}

class IncrementalRedAEStreamer {
public:
  IncrementalRedAEStreamer(const RedAEAudioDecoder &decoder, float redae_scale,
                           int patch_size, bool use_ramp,
                           std::optional<mx::array> prompt_latents,
                           std::function<void(std::vector<float>)> on_audio)
      : decoder_(decoder), redae_scale_(redae_scale), patch_size_(patch_size),
        use_ramp_(use_ramp), prompt_latents_(std::move(prompt_latents)),
        on_audio_(std::move(on_audio)), decoder_state_(decoder_.NewState()) {
    if (prompt_latents_.has_value() && prompt_latents_->shape(1) > 0) {
      stream_start_sample_ =
          prompt_latents_->shape(1) * decoder_.config().DownsampleRate();
    } else {
      prompt_latents_.reset();
    }
    const int min_decoder_frames =
        decoder_.config().FftSize() / decoder_.config().HopLength() - 1;
    const int decoder_frames_per_patch =
        patch_size_ * decoder_.config().enc_extra_downsample_rate;
    min_first_patches_ =
        std::max(1, (min_decoder_frames + decoder_frames_per_patch - 1) /
                        decoder_frames_per_patch);
  }

  void PushPatch(const mx::array &patch) {
    pending_.push_back(patch);
    const int target = TargetChunkPatches();
    if (static_cast<int>(pending_.size()) >= target) {
      DecodePending(/*last_chunk=*/false);
      if (ramp_index_ + 1 < static_cast<int>(kStreamChunkPatchRamp.size())) {
        ++ramp_index_;
      } else {
      }
    } else {
    }
  }

  void Finish() {
    if (!pending_.empty()) {
      DecodePending(/*last_chunk=*/true);
    } else if (has_decoded_generated_) {
      EmitTrimmed(decoder_.FlushStream(decoder_state_));
    } else {
    }
  }

private:
  int TargetChunkPatches() const {
    const int base =
        use_ramp_ ? kStreamChunkPatchRamp[static_cast<size_t>(ramp_index_)] : 1;
    if (!has_decoded_generated_ && !prompt_latents_.has_value()) {
      return std::max(base, min_first_patches_);
    } else {
      return base;
    }
  }

  void EnsurePromptPredecoded() {
    if (prompt_predecoded_ || !prompt_latents_.has_value()) {
      return;
    } else {
    }
    const mx::array scaled =
        mx::divide(mx::astype(*prompt_latents_, mx::float32),
                   mx::array(redae_scale_, mx::float32));
    const mx::array prompt_wav =
        decoder_.DecodeStream(scaled, decoder_state_, /*last_chunk=*/false);
    emitted_samples_ += prompt_wav.shape(1);
    prompt_predecoded_ = true;
  }

  void DecodePending(bool last_chunk) {
    EnsurePromptPredecoded();
    const mx::array chunk =
        pending_.size() == 1 ? pending_[0] : mx::concatenate(pending_, 1);
    pending_.clear();
    const mx::array scaled = mx::divide(mx::astype(chunk, mx::float32),
                                        mx::array(redae_scale_, mx::float32));
    const mx::array wav =
        decoder_.DecodeStream(scaled, decoder_state_, last_chunk);
    has_decoded_generated_ = true;
    EmitTrimmed(wav);
  }

  void EmitTrimmed(const mx::array &wav) {
    std::vector<float> samples = ArrayToVector(wav);
    const int chunk_start = emitted_samples_;
    const int chunk_end = chunk_start + static_cast<int>(samples.size());
    emitted_samples_ = chunk_end;
    if (chunk_end <= stream_start_sample_) {
      return;
    } else if (chunk_start < stream_start_sample_) {
      const int skip = stream_start_sample_ - chunk_start;
      samples.erase(samples.begin(), samples.begin() + skip);
    } else {
    }
    if (!samples.empty() && on_audio_) {
      on_audio_(std::move(samples));
    } else {
    }
  }

  const RedAEAudioDecoder &decoder_;
  float redae_scale_ = 1.0f;
  int patch_size_ = 4;
  bool use_ramp_ = true;
  std::optional<mx::array> prompt_latents_;
  std::function<void(std::vector<float>)> on_audio_;
  RedAEDecoderState decoder_state_;
  std::vector<mx::array> pending_;
  int stream_start_sample_ = 0;
  int emitted_samples_ = 0;
  int min_first_patches_ = 1;
  int ramp_index_ = 0;
  bool prompt_predecoded_ = false;
  bool has_decoded_generated_ = false;
};

} // namespace

std::string VariantName(Variant variant) {
  switch (variant) {
  case Variant::kBase:
    return "base";
  case Variant::kInstruct:
    return "instruct";
  case Variant::kSpeaker:
    return "speaker";
  }
  return "unknown";
}

std::string TaskTypeName(TaskType task_type) {
  switch (task_type) {
  case TaskType::kTts:
    return "tts";
  case TaskType::kVoiceDesign:
    return "voice_design";
  case TaskType::kSemanticEdit:
    return "semantic_edit";
  case TaskType::kAcousticEdit:
    return "acoustic_edit";
  }
  return "tts";
}

std::string PrecisionName(ComputePrecision precision) {
  return precision == ComputePrecision::kBFloat16 ? "bf16" : "fp32";
}

ComputePrecision ParseComputePrecision(std::string_view value) {
  const std::string lowered = omni_common::AsciiLowercase(
      omni_common::StripUnicodeWhitespace(std::string(value)));
  if (lowered == "bf16" || lowered == "bfloat16") {
    return ComputePrecision::kBFloat16;
  } else if (lowered == "fp32" || lowered == "float32") {
    return ComputePrecision::kFloat32;
  } else {
    throw std::invalid_argument("precision must be one of: bf16, fp32");
  }
}

TaskType ParseTaskType(std::string_view value, bool allow_tts_alias) {
  std::string normalized;
  for (const char ch :
       omni_common::StripUnicodeWhitespace(std::string(value))) {
    if (ch != '_' && ch != '-') {
      normalized.push_back(
          static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    } else {
    }
  }
  if (normalized.empty() || normalized == "base" ||
      (allow_tts_alias && normalized == "tts")) {
    return TaskType::kTts;
  } else if (normalized == "voicedesign") {
    return TaskType::kVoiceDesign;
  } else if (normalized == "semanticedit") {
    return TaskType::kSemanticEdit;
  } else if (normalized == "acousticedit") {
    return TaskType::kAcousticEdit;
  } else {
    throw std::invalid_argument(
        "task_type must be one of: Base, VoiceDesign, SemanticEdit, "
        "AcousticEdit");
  }
}

TextSamplingOptions DefaultTextSampling(TaskType task_type) {
  if (task_type == TaskType::kVoiceDesign) {
    return TextSamplingOptions{0.7f, 0.8f, 20};
  } else {
    return TextSamplingOptions{0.0f, 1.0f, 0};
  }
}

float DefaultGuidanceScale(Variant variant, TaskType task_type,
                           float fallback) {
  if (variant != Variant::kInstruct) {
    return fallback;
  } else {
  }
  switch (task_type) {
  case TaskType::kTts:
    return 2.0f;
  case TaskType::kVoiceDesign:
  case TaskType::kSemanticEdit:
  case TaskType::kAcousticEdit:
    return 1.2f;
  }
  return fallback;
}

bool IsSupportedLanguage(std::string_view language) {
  for (const char *tag : kSupportedLanguages) {
    if (language == tag) {
      return true;
    } else {
    }
  }
  for (const char *tag : kExtraDialects) {
    if (language == tag) {
      return true;
    } else {
    }
  }
  return false;
}

FireRedTTS3Config FireRedTTS3Config::FromJson(const nlohmann::json &config) {
  FireRedTTS3Config parsed;
  parsed.variant = DetectVariant(config);
  parsed.backbone = omni_common::Qwen3DecoderConfig::FromJson(config);
  parsed.side_path = SidePathConfig::FromJson(config);
  parsed.redae = RedAEConfig::FromJson(config);
  parsed.use_lm_head = config.value("use_lm_head", false);
  if (parsed.side_path.hidden_size != parsed.backbone.hidden_size) {
    throw std::invalid_argument(
        "FireRedTTS3Config side_path.hidden_size must match backbone "
        "hidden_size");
  } else if (parsed.side_path.redae_dim != parsed.redae.bottleneck_dim) {
    throw std::invalid_argument(
        "FireRedTTS3Config redae_dim must match bottleneck_dim");
  } else {
  }
  if (config.contains("generation_defaults") &&
      config.at("generation_defaults").is_object()) {
    const auto &gen = config.at("generation_defaults");
    parsed.default_n_timesteps =
        gen.value("n_timesteps", parsed.default_n_timesteps);
    parsed.default_inference_cfg =
        gen.value("inference_cfg", parsed.default_inference_cfg);
    parsed.default_stop_threshold =
        gen.value("stop_threshold", parsed.default_stop_threshold);
    parsed.default_min_patches =
        gen.value("min_patches", parsed.default_min_patches);
    parsed.default_max_patches =
        gen.value("max_patches", parsed.default_max_patches);
  } else {
  }
  return parsed;
}

omni_common::WeightMap NormalizeRootWeights(omni_common::WeightMap weights,
                                            ComputePrecision precision) {
  const bool to_bf16 = precision == ComputePrecision::kBFloat16;
  omni_common::WeightMap normalized;
  normalized.reserve(weights.size());
  while (!weights.empty()) {
    auto node = weights.extract(weights.begin());
    std::string key = std::move(node.key());
    if (key.starts_with("backbone_llm.lm_head.")) {
      key = "backbone_llm.output_projection." +
            key.substr(std::string("backbone_llm.lm_head.").size());
    } else if (key.starts_with("backbone_llm.model.")) {
      key = "backbone_llm." +
            key.substr(std::string("backbone_llm.model.").size());
    } else {
    }
    mx::array tensor = std::move(node.mapped());
    // Keep lightweight conditioning and stop heads in float32 while casting
    // heavy backbone, PatchEncoder, and DiT tensors to bfloat16 when enabled.
    const bool keep_fp32 =
        key.starts_with("dit_head.") || key.starts_with("stop_head.") ||
        key.starts_with("spk_proj_llm.") || key.starts_with("spk_proj_dit.");
    if (to_bf16 && !keep_fp32 && tensor.dtype() == mx::float32) {
      tensor = mx::astype(tensor, mx::bfloat16);
    } else {
    }
    normalized.insert_or_assign(std::move(key), std::move(tensor));
  }
  return PrepareSidePathWeights(std::move(normalized), "dit");
}

omni_common::WeightMap PrepareRedAEWeights(omni_common::WeightMap weights,
                                           ComputePrecision precision) {
  if (precision != ComputePrecision::kBFloat16) {
    return weights;
  } else {
  }
  for (auto &[key, tensor] : weights) {
    // Keep spectral head and Hann window in float32 to preserve phase accuracy.
    const bool keep_fp32 = key.starts_with("decoder.istft_head.");
    if (!keep_fp32 && tensor.dtype() == mx::float32) {
      tensor = mx::astype(tensor, mx::bfloat16);
    } else {
    }
  }
  return weights;
}

std::string FormatChatMlPrompt(const std::string &input_text,
                               int audio_input_patch_count,
                               const std::string &output_text,
                               int audio_output_patch_count) {
  const std::string audio_input =
      audio_input_patch_count > 0
          ? "<|sosp|>" +
                RepeatString(kChatMlLatentInPad, audio_input_patch_count) +
                "<|eosp|>\n"
          : "";
  const std::string audio_output =
      audio_output_patch_count > 0
          ? "<|sosp|>" +
                RepeatString(kChatMlLatentOutPad, audio_output_patch_count) +
                "<|eosp|>\n"
          : "";
  return "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
         "<|im_start|>user\n" +
         audio_input + input_text +
         " /no_think<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n\n" +
         output_text + audio_output + "<|im_end|>\n";
}

std::string FormatAcousticInstruction(std::string_view attribute,
                                      double value) {
  const std::string lowered = omni_common::AsciiLowercase(
      omni_common::StripUnicodeWhitespace(std::string(attribute)));
  std::ostringstream out;
  out << std::fixed << std::setprecision(1);
  if (lowered.empty() || lowered == "speed") {
    out << "adjust the speed to " << value << "x";
    return out.str();
  } else if (lowered == "volume") {
    out << "adjust the volume to " << value;
    return out.str();
  } else if (lowered == "pitch") {
    const int steps = static_cast<int>(std::llround(value));
    return "shift the pitch by " + std::to_string(steps) +
           (std::abs(steps) == 1 ? " step" : " steps");
  } else {
    throw std::invalid_argument(
        "acoustic_attribute must be one of: Speed, Pitch, Volume");
  }
}

FireRedTTS3Model::LoadedBundle
FireRedTTS3Model::LoadBundle(const std::filesystem::path &model_directory,
                             LoadOptions load_options) {
  const nlohmann::json raw_config =
      omni_common::ReadJson(model_directory / "config.json");
  FireRedTTS3Config cfg = FireRedTTS3Config::FromJson(raw_config);
  auto root_weights = NormalizeRootWeights(
      omni_common::LoadSafetensors(model_directory), load_options.precision);
  omni_common::Checkpoint root_ckpt =
      omni_common::QuantizedCheckpoint(std::move(root_weights), raw_config,
                                       kQuantizationGroupSize, RootLayerBits);
  omni_common::Checkpoint redae_ckpt = omni_common::QuantizedCheckpoint(
      PrepareRedAEWeights(
          omni_common::LoadSafetensors(model_directory / "redae"),
          load_options.precision),
      nlohmann::json::object(), kQuantizationGroupSize, RedAELayerBits);
  std::optional<omni_common::WeightMap> campp_weights;
  if (cfg.side_path.spk_in_dim.has_value()) {
    const std::filesystem::path campp_dir = model_directory / "campp";
    const std::filesystem::path bin_path = campp_dir / "campplus_voxceleb.bin";
    const std::filesystem::path safetensors_path =
        campp_dir / "model.safetensors";
    if (std::filesystem::is_regular_file(bin_path)) {
      campp_weights = LoadFireRedCamPlusWeights(bin_path);
    } else if (std::filesystem::is_regular_file(safetensors_path)) {
      campp_weights = LoadFireRedCamPlusWeights(safetensors_path);
    } else {
      throw std::runtime_error(
          "FireRedTTS3 Base model requires CAM++ weights at " +
          bin_path.string() + " or " + safetensors_path.string());
    }
  } else {
  }
  return LoadedBundle{std::move(cfg), std::move(root_ckpt),
                      std::move(redae_ckpt), std::move(campp_weights)};
}

FireRedTTS3Model::FireRedTTS3Model(LoadedBundle bundle,
                                   const std::filesystem::path &model_directory)
    : config_(std::move(bundle.config)),
      root_checkpoint_(std::move(bundle.root_checkpoint)),
      redae_checkpoint_(std::move(bundle.redae_checkpoint)),
      tokenizer_(model_directory),
      backbone_(root_checkpoint_, kBackbonePrefix, config_.backbone),
      patch_encoder_(root_checkpoint_, config_.side_path, "patch_encoder"),
      dit_(root_checkpoint_, config_.side_path, "dit"),
      heads_(root_checkpoint_, config_.side_path),
      redae_encoder_(redae_checkpoint_, config_.redae, "encoder"),
      redae_decoder_(redae_checkpoint_, config_.redae, "decoder"),
      backbone_dtype_(EmbeddingDtype(root_checkpoint_)) {
  if (bundle.campp_weights.has_value()) {
    campp_.emplace(std::move(*bundle.campp_weights));
  } else {
  }
  ResolveSpecialTokenIds();
}

FireRedTTS3Model::FireRedTTS3Model(const std::filesystem::path &model_directory,
                                   LoadOptions load_options)
    : FireRedTTS3Model(LoadBundle(model_directory, load_options),
                       model_directory) {}

FireRedTTS3Model::FireRedTTS3Model(
    FireRedTTS3Config config, omni_common::Checkpoint root_checkpoint,
    omni_common::Checkpoint redae_checkpoint,
    const nlohmann::json &tokenizer_json,
    std::optional<omni_common::WeightMap> campp_weights)
    : config_(std::move(config)), root_checkpoint_(std::move(root_checkpoint)),
      redae_checkpoint_(std::move(redae_checkpoint)),
      tokenizer_(omni_common::Tokenizer::FromJson(tokenizer_json)),
      backbone_(root_checkpoint_, kBackbonePrefix, config_.backbone),
      patch_encoder_(root_checkpoint_, config_.side_path, "patch_encoder"),
      dit_(root_checkpoint_, config_.side_path, "dit"),
      heads_(root_checkpoint_, config_.side_path),
      redae_encoder_(redae_checkpoint_, config_.redae, "encoder"),
      redae_decoder_(redae_checkpoint_, config_.redae, "decoder"),
      backbone_dtype_(EmbeddingDtype(root_checkpoint_)) {
  if (campp_weights.has_value()) {
    campp_.emplace(std::move(*campp_weights));
  } else {
  }
  ResolveSpecialTokenIds();
}

void FireRedTTS3Model::ResolveSpecialTokenIds() {
  latent_in_pad_id_ = ResolveTokenId(kChatMlLatentInPad, kDefaultLatentInPadId);
  latent_out_pad_id_ =
      ResolveTokenId(kChatMlLatentOutPad, kDefaultLatentOutPadId);
  audio_sos_id_ = ResolveTokenId("<|sosp|>", kDefaultAudioSosId);
  text_eot_id_ = ResolveTokenId("<|eot|>", kDefaultTextEotId);
}

int FireRedTTS3Model::ResolveTokenId(const std::string &token,
                                     int fallback) const {
  const int id = tokenizer_.AddedTokenId(token);
  return id >= 0 ? id : fallback;
}

ReferenceConditioning FireRedTTS3Model::EncodeReferenceAudio(
    const std::vector<float> &samples, int sample_rate,
    std::optional<double> max_seconds,
    std::optional<mx::array> speaker_embedding) const {
  if (samples.empty() || sample_rate <= 0) {
    throw std::invalid_argument(
        "reference audio must be non-empty with a positive sample rate");
  } else {
  }
  std::vector<float> resampled =
      sample_rate == SampleRate()
          ? samples
          : omni_common::Resample(samples, sample_rate, SampleRate());
  if (max_seconds.has_value()) {
    if (!(*max_seconds > 0.0)) {
      throw std::invalid_argument("max_seconds must be positive");
    } else {
    }
    const size_t max_samples =
        static_cast<size_t>(static_cast<double>(SampleRate()) * (*max_seconds));
    if (resampled.size() > max_samples) {
      resampled.resize(max_samples);
    } else {
    }
  } else {
  }
  if (resampled.empty()) {
    throw std::invalid_argument("reference audio has zero samples after cap");
  } else {
  }
  const int pad_multiple =
      config_.redae.DownsampleRate() * config_.side_path.patch_size;
  const int count = static_cast<int>(resampled.size());
  const int padded = ((count + pad_multiple - 1) / pad_multiple) * pad_multiple;
  const int pad_left = padded - count;
  std::vector<float> padded_audio(static_cast<size_t>(padded), 0.0f);
  std::copy(resampled.begin(), resampled.end(),
            padded_audio.begin() + pad_left);

  const mx::array audio_arr(padded_audio.data(), {1, padded}, mx::float32);
  const mx::array latents =
      mx::multiply(mx::astype(redae_encoder_.Encode(audio_arr), mx::float32),
                   mx::array(config_.side_path.redae_scale, mx::float32));
  mx::eval(latents);

  if (!speaker_embedding.has_value() && campp_.has_value()) {
    const std::vector<float> samples_16k =
        SampleRate() == kCamPlusSampleRate
            ? padded_audio
            : omni_common::Resample(padded_audio, SampleRate(),
                                    kCamPlusSampleRate);
    speaker_embedding = campp_->Embed(samples_16k);
  } else {
  }

  if (speaker_embedding.has_value()) {
    if (!config_.side_path.spk_in_dim.has_value()) {
      throw std::invalid_argument(
          "speaker_embedding provided for model without spk_in_dim");
    } else if (speaker_embedding->ndim() != 2 ||
               speaker_embedding->shape(0) != 1 ||
               speaker_embedding->shape(1) != *config_.side_path.spk_in_dim) {
      throw std::invalid_argument(
          "speaker_embedding must have shape [1, spk_in_dim]");
    } else {
    }
    speaker_embedding = mx::astype(*speaker_embedding, mx::float32);
    mx::eval(*speaker_embedding);
  } else {
  }
  return ReferenceConditioning{latents, std::move(speaker_embedding)};
}

ReferenceConditioning FireRedTTS3Model::EncodeReferenceWav(
    std::string_view wav_bytes, std::optional<double> max_seconds,
    std::optional<mx::array> speaker_embedding) const {
  const omni_common::DecodedAudio decoded =
      omni_common::DecodeAnyWav(wav_bytes);
  return EncodeReferenceAudio(decoded.samples, decoded.sample_rate, max_seconds,
                              std::move(speaker_embedding));
}

FireRedTTS3Model::PreparedPrompt FireRedTTS3Model::BuildPrompt(
    const GenerationOptions &options,
    const std::optional<ReferenceConditioning> &reference) const {
  const std::string text = omni_common::StripUnicodeWhitespace(options.text);
  const std::string instructions =
      options.instructions.has_value()
          ? omni_common::StripUnicodeWhitespace(*options.instructions)
          : "";
  const std::string ref_text =
      options.reference_text.has_value()
          ? omni_common::StripUnicodeWhitespace(*options.reference_text)
          : "";

  if (config_.variant == Variant::kSpeaker) {
    throw std::invalid_argument(
        "FireRedTTS3 Speaker variant is not yet supported by the native MLX "
        "runtime");
  } else if (config_.variant == Variant::kBase) {
    if (options.task_type != TaskType::kTts) {
      throw std::invalid_argument(
          "FireRedTTS3-Base supports only task_type=Base/tts");
    } else if (text.empty()) {
      throw std::invalid_argument("FireRedTTS3-Base requires non-empty text");
    } else if (!reference.has_value()) {
      throw std::invalid_argument(
          "FireRedTTS3-Base requires reference audio conditioning");
    } else if (!reference->speaker_embedding.has_value()) {
      throw std::invalid_argument(
          "FireRedTTS3-Base requires a CAM++ speaker_embedding");
    } else if (ref_text.empty()) {
      throw std::invalid_argument(
          "FireRedTTS3-Base requires reference_text transcript");
    } else if (!IsSupportedLanguage(options.language)) {
      throw std::invalid_argument("unsupported FireRedTTS3 language: " +
                                  options.language);
    } else {
    }
    const int frames = reference->latents.shape(1);
    if (frames <= 0 || frames % config_.side_path.patch_size != 0) {
      throw std::invalid_argument(
          "reference latents frame count must be a positive multiple of "
          "patch_size");
    } else {
    }
    const std::string prompt_str =
        "<|" + options.language + "|><|sot|>" + ref_text + text + "<|eot|>";
    const std::vector<int> token_ids = tokenizer_.Encode(prompt_str);
    const mx::array ids(token_ids.data(),
                        {1, static_cast<int>(token_ids.size())}, mx::int32);
    const mx::array spk_llm = mx::expand_dims(
        mx::astype(heads_.ProjectSpeakerForLlm(*reference->speaker_embedding),
                   backbone_dtype_),
        1);
    const mx::array text_embeds = backbone_.EmbedTokens(ids);
    const mx::array prompt_patches =
        mx::astype(patch_encoder_.Encode(reference->latents), backbone_dtype_);
    const mx::array embeddings =
        mx::concatenate({spk_llm, text_embeds, prompt_patches}, 1);
    const mx::array spk_dit =
        heads_.ProjectSpeakerForDit(*reference->speaker_embedding);
    return PreparedPrompt{embeddings,
                          static_cast<size_t>(embeddings.shape(1)),
                          frames / config_.side_path.patch_size,
                          /*has_text_phase=*/false,
                          reference->latents,
                          spk_dit};
  } else {
  }

  // Instruct variant.
  std::string prompt_str;
  bool has_text_phase = false;
  int prompt_patch_count = 0;
  std::optional<mx::array> prompt_latents;
  std::optional<mx::array> scatter_latents;
  int scatter_pad_id = -1;
  std::string scatter_label;

  switch (options.task_type) {
  case TaskType::kTts: {
    if (text.empty()) {
      throw std::invalid_argument("FireRedTTS3 tts requires non-empty text");
    } else if (!reference.has_value()) {
      throw std::invalid_argument(
          "FireRedTTS3-Instruct tts requires reference audio");
    } else if (ref_text.empty()) {
      throw std::invalid_argument(
          "FireRedTTS3-Instruct tts requires reference_text transcript");
    } else {
    }
    const int frames = reference->latents.shape(1);
    if (frames <= 0 || frames % config_.side_path.patch_size != 0) {
      throw std::invalid_argument(
          "reference latents frame count must be a positive multiple of "
          "patch_size");
    } else {
    }
    prompt_patch_count = frames / config_.side_path.patch_size;
    prompt_latents = reference->latents;
    scatter_latents = reference->latents;
    scatter_pad_id = latent_out_pad_id_;
    scatter_label = "ICL audio";
    prompt_str = StripSuffix(
        FormatChatMlPrompt("Convert text to speech.\n" + ref_text + text, 0, "",
                           prompt_patch_count),
        "<|eosp|>\n<|im_end|>\n");
    break;
  }
  case TaskType::kVoiceDesign: {
    if (text.empty()) {
      throw std::invalid_argument(
          "FireRedTTS3 voice_design requires non-empty text");
    } else if (instructions.empty()) {
      throw std::invalid_argument(
          "FireRedTTS3 voice_design requires instructions");
    } else if (reference.has_value()) {
      throw std::invalid_argument(
          "FireRedTTS3 voice_design does not accept reference audio");
    } else {
    }
    has_text_phase = true;
    prompt_str = StripSuffix(
        FormatChatMlPrompt(instructions +
                               "\n\n根据上述音色描述，首先整理成语音属性，"
                               "再合成以下文本对应的音频：\n" +
                               text,
                           0, "<|sot|>", 0),
        "<|im_end|>\n");
    break;
  }
  case TaskType::kSemanticEdit: {
    if (instructions.empty()) {
      throw std::invalid_argument(
          "FireRedTTS3 semantic_edit requires instructions");
    } else if (!reference.has_value()) {
      throw std::invalid_argument(
          "FireRedTTS3 semantic_edit requires source reference audio");
    } else {
    }
    const int frames = reference->latents.shape(1);
    if (frames <= 0 || frames % config_.side_path.patch_size != 0) {
      throw std::invalid_argument(
          "source audio latents frame count must be a positive multiple of "
          "patch_size");
    } else {
    }
    has_text_phase = true;
    scatter_latents = reference->latents;
    scatter_pad_id = latent_in_pad_id_;
    scatter_label = "audio input";
    prompt_str = StripSuffix(
        FormatChatMlPrompt("Identify the content of the audio. " + instructions,
                           frames / config_.side_path.patch_size, "<|sot|>", 0),
        "<|im_end|>\n");
    break;
  }
  case TaskType::kAcousticEdit: {
    if (!reference.has_value()) {
      throw std::invalid_argument(
          "FireRedTTS3 acoustic_edit requires source reference audio");
    } else {
    }
    const std::string resolved_instruction =
        instructions.empty() ? FormatAcousticInstruction("Speed", 1.0)
                             : instructions;
    const int frames = reference->latents.shape(1);
    if (frames <= 0 || frames % config_.side_path.patch_size != 0) {
      throw std::invalid_argument(
          "source audio latents frame count must be a positive multiple of "
          "patch_size");
    } else {
    }
    scatter_latents = reference->latents;
    scatter_pad_id = latent_in_pad_id_;
    scatter_label = "audio input";
    prompt_str = StripSuffix(
        FormatChatMlPrompt(resolved_instruction,
                           frames / config_.side_path.patch_size, "", 1),
        std::string(kChatMlLatentOutPad) + "<|eosp|>\n<|im_end|>\n");
    break;
  }
  }

  const std::vector<int> token_ids = tokenizer_.Encode(prompt_str);
  const mx::array ids(token_ids.data(), {1, static_cast<int>(token_ids.size())},
                      mx::int32);
  mx::array embeddings = backbone_.EmbedTokens(ids);
  if (scatter_latents.has_value()) {
    const mx::array patch_embeds = patch_encoder_.Encode(*scatter_latents);
    embeddings = ScatterPatchEmbeddings(token_ids, embeddings, scatter_pad_id,
                                        patch_embeds, scatter_label);
  } else {
  }
  return PreparedPrompt{
      embeddings,     token_ids.size(),          prompt_patch_count,
      has_text_phase, std::move(prompt_latents), std::nullopt};
}

SynthesisResult FireRedTTS3Model::Synthesize(
    const GenerationOptions &options,
    const std::optional<ReferenceConditioning> &reference,
    const std::atomic<bool> &cancel,
    const std::function<void(std::vector<float>)> &on_audio,
    const std::function<void()> &check_deadline) const {
  if (options.n_timesteps <= 0) {
    throw std::invalid_argument("n_timesteps must be positive");
  } else if (options.min_patches < 0 || options.max_patches <= 0) {
    throw std::invalid_argument(
        "min_patches must be non-negative and max_patches must be positive");
  } else if (options.max_text_tokens <= 0) {
    throw std::invalid_argument("max_text_tokens must be positive");
  } else {
  }

  const auto check_active = [&] {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    if (check_deadline) {
      check_deadline();
    } else {
    }
  };

  check_active();
  const PreparedPrompt prompt = BuildPrompt(options, reference);
  const uint64_t seed =
      options.seed.has_value() ? *options.seed : std::random_device{}();
  std::mt19937_64 text_rng(seed);
  std::mt19937_64 flow_rng(seed ^ 0x9e3779b97f4a7c15ULL);

  std::vector<omni_common::KVCache> caches = backbone_.NewCaches();
  mx::array raw_hidden =
      backbone_.Forward(prompt.embeddings, caches, {}, nullptr, &cancel);
  mx::array normed_hidden = backbone_.Normalize(raw_hidden);
  check_active();

  SynthesisResult result{
      omni_common::FinishReason::kStop,
      prompt.token_count,
      0,
      0,
      "",
      mx::zeros({1, 0, config_.side_path.redae_dim}, mx::float32)};

  const auto feed_token = [&](int token_id) {
    const mx::array tok(&token_id, {1, 1}, mx::int32);
    raw_hidden = backbone_.Forward(backbone_.EmbedTokens(tok), caches, {},
                                   nullptr, &cancel);
    normed_hidden = backbone_.Normalize(raw_hidden);
  };

  // Optional text autoregressive phase (VoiceDesign / SemanticEdit), followed
  // by two <|sosp|> transition tokens before patch 0 (model_runner.py:630-642).
  if (prompt.has_text_phase) {
    std::vector<int> generated_text_ids;
    for (int step = 0; step < options.max_text_tokens; ++step) {
      check_active();
      const mx::array logits = backbone_.LastLogits(raw_hidden);
      const int sampled =
          SampleTextToken(logits, options.text_sampling, text_rng);
      feed_token(sampled);
      if (sampled == text_eot_id_) {
        break;
      } else {
        generated_text_ids.push_back(sampled);
      }
    }
    result.text_token_count = static_cast<int>(generated_text_ids.size());
    if (!generated_text_ids.empty()) {
      result.generated_text = tokenizer_.Decode(generated_text_ids, true);
    } else {
    }
    check_active();
    feed_token(audio_sos_id_);
    check_active();
    feed_token(audio_sos_id_);
  } else {
  }

  const int hidden_size = config_.side_path.hidden_size;
  const int redae_dim = config_.side_path.redae_dim;
  const int patch_size = config_.side_path.patch_size;
  const int history_patches = config_.side_path.num_history_patches;
  const int history_len = config_.side_path.HistoryLength();

  mx::array backbone_conditioning =
      mx::zeros({1, history_patches, hidden_size}, mx::float32);
  mx::array latent_history =
      prompt.prompt_latents.has_value()
          ? mx::concatenate(
                {mx::zeros({1, history_len, redae_dim}, mx::float32),
                 mx::astype(*prompt.prompt_latents, mx::float32)},
                1)
          : mx::zeros({1, history_len, redae_dim}, mx::float32);

  const FlowSchedule schedule = dit_.PrecomputeSchedule(options.n_timesteps);
  IncrementalRedAEStreamer streamer(
      redae_decoder_, config_.side_path.redae_scale, patch_size,
      options.stream_ramp, prompt.prompt_latents, on_audio);
  std::vector<mx::array> generated_patches;

  mx::array current_hidden = mx::astype(normed_hidden, mx::float32);
  for (int patch_index = 0; patch_index < options.max_patches; ++patch_index) {
    check_active();
    const int seq_len = current_hidden.shape(1);
    const mx::array last_row = mx::slice(current_hidden, {0, seq_len - 1, 0},
                                         {1, seq_len, hidden_size});
    if (heads_.ShouldStop(last_row, patch_index, options.min_patches,
                          options.max_patches, options.stop_threshold)) {
      result.finish_reason = omni_common::FinishReason::kStop;
      break;
    } else {
    }

    mx::array conditioning_rows = last_row;
    if (patch_index == 0 && prompt.prompt_patch_count > 0) {
      const int start = std::max(0, seq_len - prompt.prompt_patch_count);
      conditioning_rows =
          mx::slice(current_hidden, {0, start, 0}, {1, seq_len, hidden_size});
    } else {
    }
    backbone_conditioning =
        mx::concatenate({backbone_conditioning, conditioning_rows}, 1);
    const int cond_total = backbone_conditioning.shape(1);
    const int window_len = history_patches + 1;
    const mx::array conditioning_window =
        mx::slice(backbone_conditioning, {0, cond_total - window_len, 0},
                  {1, cond_total, hidden_size});
    const mx::array dit_conditioning = heads_.ProjectDitConditioning(
        conditioning_window, prompt.speaker_dit_conditioning);

    const int lat_total = latent_history.shape(1);
    const std::optional<mx::array> history_tail =
        history_len > 0 ? std::optional<mx::array>(mx::slice(
                              latent_history, {0, lat_total - history_len, 0},
                              {1, lat_total, redae_dim}))
                        : std::nullopt;
    const mx::array noise =
        DrawStandardNormal(flow_rng, {1, patch_size, redae_dim});
    const mx::array patch = dit_.SamplePatch(
        history_tail, noise, dit_conditioning, schedule, options.inference_cfg);

    latent_history = mx::concatenate({latent_history, patch}, 1);
    generated_patches.push_back(patch);
    result.patch_count = static_cast<int>(generated_patches.size());
    streamer.PushPatch(patch);

    if (result.patch_count >= options.max_patches) {
      result.finish_reason = omni_common::FinishReason::kLength;
      break;
    } else {
    }

    const mx::array feedback =
        mx::astype(patch_encoder_.Encode(patch), backbone_dtype_);
    raw_hidden = backbone_.Forward(feedback, caches, {}, nullptr, &cancel);
    current_hidden = mx::astype(backbone_.Normalize(raw_hidden), mx::float32);
    mx::async_eval(current_hidden);
  }

  check_active();
  streamer.Finish();
  if (!generated_patches.empty()) {
    result.generated_latents = generated_patches.size() == 1
                                   ? generated_patches[0]
                                   : mx::concatenate(generated_patches, 1);
    mx::eval(result.generated_latents);
  } else {
  }
  return result;
}

std::vector<float> FireRedTTS3Model::DecodeLatents(
    const mx::array &generated_latents,
    const std::optional<mx::array> &prompt_latents) const {
  if (generated_latents.ndim() != 3 || generated_latents.shape(0) != 1 ||
      generated_latents.shape(1) == 0 ||
      generated_latents.shape(2) != config_.side_path.redae_dim) {
    throw std::invalid_argument(
        "DecodeLatents expects non-empty [1, frames, redae_dim] latents");
  } else {
  }
  int left_context_frames = 0;
  mx::array combined = mx::astype(generated_latents, mx::float32);
  if (prompt_latents.has_value() && prompt_latents->shape(1) > 0) {
    left_context_frames = prompt_latents->shape(1);
    combined = mx::concatenate(
        {mx::astype(*prompt_latents, mx::float32), combined}, 1);
  } else {
  }
  const mx::array scaled = mx::divide(
      combined, mx::array(config_.side_path.redae_scale, mx::float32));
  mx::array wav = redae_decoder_.Decode(scaled);
  const int prompt_samples =
      left_context_frames * config_.redae.DownsampleRate();
  if (prompt_samples > 0) {
    wav = mx::slice(wav, {0, prompt_samples}, {1, wav.shape(1)});
  } else {
  }
  return ArrayToVector(wav);
}

} // namespace firered_tts3
