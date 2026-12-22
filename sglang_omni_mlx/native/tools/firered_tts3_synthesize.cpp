// SPDX-License-Identifier: Apache-2.0
// Synthesizes speech with the native FireRedTTS3 MLX runtime and prints one
// JSON timing summary line.
//
//   firered_tts3_synthesize --model-path DIR --text TEXT
//       [--task-type tts|voice_design|semantic_edit|acoustic_edit]
//       [--instructions TEXT] [--language Chinese]
//       [--reference-audio ref.wav [--reference-text TEXT]]
//       [--n-timesteps N] [--cfg FLOAT] [--stop-threshold FLOAT]
//       [--min-patches N] [--max-patches N] [--seed N]
//       [--text-temperature FLOAT] [--text-top-p FLOAT] [--text-top-k N]
//       [--output out.wav] [--latents-output latents.npy] [--full-precision]
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/audio.h"
#include "common/generation.h"
#include "common/layers.h"
#include "common/text.h"
#include "firered_tts3/firered_tts3_model.h"
#include "nlohmann/json.hpp"

namespace {

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

} // namespace

int main(int argc, char **argv) {
  namespace mx = mlx::core;
  std::string model_path;
  firered_tts3::LoadOptions load_options;
  bool precision_overridden = false;
  firered_tts3::GenerationOptions options;
  bool cfg_overridden = false;
  bool timesteps_overridden = false;
  bool stop_overridden = false;
  bool min_patches_overridden = false;
  bool max_patches_overridden = false;
  bool text_temperature_overridden = false;
  bool text_top_p_overridden = false;
  bool text_top_k_overridden = false;
  std::string reference_audio_path;
  std::string output_path;
  std::string latents_output_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--full-precision") {
      omni_common::SetLoadTimeQuantization(false);
      if (!precision_overridden) {
        load_options.precision = firered_tts3::ComputePrecision::kFloat32;
      } else {
      }
      continue;
    } else if (arg == "--help" || arg == "-h") {
      std::cout
          << "Usage: firered_tts3_synthesize --model-path DIR [--text TEXT]\n"
          << "  [--task-type tts|voice_design|semantic_edit|acoustic_edit]\n"
          << "  [--instructions TEXT] [--language Chinese]\n"
          << "  [--reference-audio WAV [--reference-text TEXT]]\n"
          << "  [--n-timesteps N] [--cfg FLOAT] [--stop-threshold FLOAT]\n"
          << "  [--min-patches N] [--max-patches N] [--seed N]\n"
          << "  [--text-temperature FLOAT] [--text-top-p FLOAT] [--text-top-k "
             "N]\n"
          << "  [--precision bf16|fp32] [--full-precision]\n"
          << "  [--output out.wav] [--latents-output latents.npy]\n";
      return 0;
    } else if (i + 1 >= argc) {
      std::cerr << argv[0] << ": missing value for " << arg << "\n";
      return 2;
    } else {
    }
    const std::string value = argv[++i];
    try {
      if (arg == "--model-path") {
        model_path = value;
      } else if (arg == "--text") {
        options.text = value;
      } else if (arg == "--task-type") {
        options.task_type = firered_tts3::ParseTaskType(value);
      } else if (arg == "--instructions") {
        options.instructions = omni_common::StripUnicodeWhitespace(value);
      } else if (arg == "--language") {
        options.language = value;
      } else if (arg == "--reference-audio") {
        reference_audio_path = value;
      } else if (arg == "--reference-text") {
        options.reference_text = omni_common::StripUnicodeWhitespace(value);
      } else if (arg == "--n-timesteps") {
        options.n_timesteps = std::stoi(value);
        timesteps_overridden = true;
      } else if (arg == "--cfg") {
        options.inference_cfg = std::stof(value);
        cfg_overridden = true;
      } else if (arg == "--stop-threshold") {
        options.stop_threshold = std::stof(value);
        stop_overridden = true;
      } else if (arg == "--min-patches") {
        options.min_patches = std::stoi(value);
        min_patches_overridden = true;
      } else if (arg == "--max-patches") {
        options.max_patches = std::stoi(value);
        max_patches_overridden = true;
      } else if (arg == "--seed") {
        options.seed = std::stoull(value);
      } else if (arg == "--text-temperature") {
        options.text_sampling.temperature = std::stof(value);
        text_temperature_overridden = true;
      } else if (arg == "--text-top-p") {
        options.text_sampling.top_p = std::stof(value);
        text_top_p_overridden = true;
      } else if (arg == "--text-top-k") {
        options.text_sampling.top_k = std::stoi(value);
        text_top_k_overridden = true;
      } else if (arg == "--precision") {
        load_options.precision = firered_tts3::ParseComputePrecision(value);
        precision_overridden = true;
      } else if (arg == "--output") {
        output_path = value;
      } else if (arg == "--latents-output") {
        latents_output_path = value;
      } else {
        std::cerr << argv[0] << ": unknown option " << arg << "\n";
        return 2;
      }
    } catch (const std::exception &error) {
      std::cerr << argv[0] << ": invalid value for " << arg << ": "
                << error.what() << "\n";
      return 2;
    }
  }
  if (model_path.empty()) {
    std::cerr << argv[0] << ": --model-path is required\n";
    return 2;
  } else {
  }
  if (options.instructions.has_value() && options.instructions->empty()) {
    options.instructions.reset();
  } else {
  }
  if (options.reference_text.has_value() && options.reference_text->empty()) {
    options.reference_text.reset();
  } else {
  }

  try {
    const auto load_started = std::chrono::steady_clock::now();
    const firered_tts3::FireRedTTS3Model model(model_path, load_options);
    const double load_seconds = SecondsSince(load_started);

    const auto &cfg = model.config();
    if (!timesteps_overridden) {
      options.n_timesteps = cfg.default_n_timesteps;
    } else {
    }
    if (!cfg_overridden) {
      options.inference_cfg = firered_tts3::DefaultGuidanceScale(
          cfg.variant, options.task_type, cfg.default_inference_cfg);
    } else {
    }
    if (!stop_overridden) {
      options.stop_threshold = cfg.default_stop_threshold;
    } else {
    }
    if (!min_patches_overridden) {
      options.min_patches = cfg.default_min_patches;
    } else {
    }
    if (!max_patches_overridden) {
      options.max_patches = cfg.default_max_patches;
    } else {
    }
    const firered_tts3::TextSamplingOptions default_sampling =
        firered_tts3::DefaultTextSampling(options.task_type);
    if (!text_temperature_overridden) {
      options.text_sampling.temperature = default_sampling.temperature;
    } else {
    }
    if (!text_top_p_overridden) {
      options.text_sampling.top_p = default_sampling.top_p;
    } else {
    }
    if (!text_top_k_overridden) {
      options.text_sampling.top_k = default_sampling.top_k;
    } else {
    }

    std::optional<firered_tts3::ReferenceConditioning> reference;
    double reference_seconds = 0.0;
    if (!reference_audio_path.empty()) {
      const auto ref_started = std::chrono::steady_clock::now();
      std::ifstream file(reference_audio_path, std::ios::binary);
      if (!file) {
        throw std::runtime_error("cannot open reference audio: " +
                                 reference_audio_path);
      } else {
      }
      const std::string bytes((std::istreambuf_iterator<char>(file)),
                              std::istreambuf_iterator<char>());
      const std::optional<double> max_seconds =
          (options.task_type == firered_tts3::TaskType::kSemanticEdit ||
           options.task_type == firered_tts3::TaskType::kAcousticEdit)
              ? std::optional<double>(20.0)
              : std::nullopt;
      reference = model.EncodeReferenceWav(bytes, max_seconds);
      reference_seconds = SecondsSince(ref_started);
    } else {
    }

    const auto synth_started = std::chrono::steady_clock::now();
    const std::atomic<bool> cancel(false);
    std::vector<float> audio;
    const firered_tts3::SynthesisResult result = model.Synthesize(
        options, reference, cancel, [&](std::vector<float> chunk) {
          audio.insert(audio.end(), chunk.begin(), chunk.end());
        });
    const double seconds = SecondsSince(synth_started);
    const double audio_seconds =
        static_cast<double>(audio.size()) / model.SampleRate();

    if (!output_path.empty()) {
      std::ofstream out(output_path, std::ios::binary);
      out << omni_common::WavBytes(omni_common::Pcm16Bytes(audio),
                                   model.SampleRate());
    } else {
    }
    if (!latents_output_path.empty() && result.generated_latents.shape(1) > 0) {
      mx::save(latents_output_path, result.generated_latents);
    } else {
    }

    const nlohmann::json summary = {
        {"variant", firered_tts3::VariantName(model.variant())},
        {"precision", firered_tts3::PrecisionName(load_options.precision)},
        {"task_type", firered_tts3::TaskTypeName(options.task_type)},
        {"prompt_token_count", result.prompt_token_count},
        {"text_token_count", result.text_token_count},
        {"generated_text", result.generated_text},
        {"patch_count", result.patch_count},
        {"finish_reason", omni_common::FinishReasonName(result.finish_reason)},
        {"load_seconds", load_seconds},
        {"reference_seconds", reference_seconds},
        {"seconds", seconds},
        {"audio_seconds", audio_seconds},
        {"real_time_factor",
         audio_seconds > 0.0 ? seconds / audio_seconds : 0.0},
        {"peak_memory_bytes", mx::get_peak_memory()},
    };
    std::cout << summary.dump() << std::endl;
    return 0;
  } catch (const std::exception &error) {
    std::cerr << argv[0] << ": " << error.what() << "\n";
    return 1;
  }
}
