// SPDX-License-Identifier: Apache-2.0
// Transcribes 16 kHz mono WAV files with the native Cohere Transcribe 2
// runtime and prints one JSON line each, for accuracy and speed checks
// against the reference.
//
//   cohere2_transcribe --model-path DIR [--language L]
//     [--transcript-mode verbatim|clean]
//     [--max-new-tokens N] [--chunk-duration S] [--dtype float16|bfloat16]
//     [--encoder-bits 0|8] [--repeat N] a.wav...
//
// --full-precision loads the weights as stored, without load-time
// quantization. --repeat transcribes each file N times and reports the last
// run's time, after the first warmed the kernels up.
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cohere2/cohere2_transcriber.h"
#include "common/audio.h"
#include "common/generation.h"
#include "common/layers.h"
#include "nlohmann/json.hpp"

int main(int argc, char **argv) {
  std::string model_path;
  cohere2_transcribe::Cohere2Options options;
  mlx::core::Dtype dtype = mlx::core::float16;
  int repeat = 1;
  int encoder_bits = 0;
  std::vector<std::string> files;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--full-precision") {
      omni_common::SetLoadTimeQuantization(false);
      continue;
    } else if (argument.rfind("--", 0) == 0 && i + 1 >= argc) {
      std::cerr << argv[0] << ": missing value for " << argument << "\n";
      return 2;
    } else {
    }
    const auto value = [&]() { return std::string(argv[++i]); };
    if (argument == "--model-path") {
      model_path = value();
    } else if (argument == "--language") {
      options.language = value();
    } else if (argument == "--transcript-mode") {
      options.transcript_mode = value();
    } else if (argument == "--max-new-tokens") {
      options.max_new_tokens = std::stoi(value());
    } else if (argument == "--chunk-duration") {
      options.chunk_duration_seconds = std::stof(value());
    } else if (argument == "--dtype") {
      dtype = value() == "bfloat16" ? mlx::core::bfloat16 : mlx::core::float16;
    } else if (argument == "--encoder-bits") {
      encoder_bits = std::stoi(value());
    } else if (argument == "--repeat") {
      repeat = std::max(1, std::stoi(value()));
    } else if (argument.rfind("--", 0) == 0) {
      std::cerr << argv[0] << ": unknown option " << argument << "\n";
      return 2;
    } else {
      files.push_back(argument);
    }
  }
  if (model_path.empty()) {
    std::cerr << argv[0] << ": --model-path is required\n";
    return 2;
  }
  const auto load_started = std::chrono::steady_clock::now();
  const cohere2_transcribe::Cohere2Transcriber transcriber(model_path, dtype,
                                                           encoder_bits);
  try {
    options.Validate();
  } catch (const std::invalid_argument &error) {
    std::cerr << error.what() << "\n";
    return 2;
  }
  std::cerr << "loaded in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             load_started)
                   .count()
            << " s\n";
  const std::atomic<bool> cancel(false);
  for (const auto &file : files) {
    std::ifstream stream(file, std::ios::binary);
    std::ostringstream bytes;
    bytes << stream.rdbuf();
    const std::vector<float> samples = omni_common::DecodeWav(bytes.str());
    omni_common::TranscriptionResult result;
    double seconds = 0.0;
    for (int run = 0; run < repeat; ++run) {
      const auto started = std::chrono::steady_clock::now();
      result = transcriber.Transcribe(samples, options, cancel);
      seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              started)
                    .count();
      mlx::core::clear_cache();
    }
    const double audio_seconds =
        static_cast<double>(samples.size()) / omni_common::kSampleRate;
    const nlohmann::json line = {
        {"file", file},
        {"text", result.text},
        {"language", result.language.has_value()
                         ? nlohmann::json(*result.language)
                         : nlohmann::json()},
        {"generated_token_count", result.generated_token_count},
        {"finish_reason", omni_common::FinishReasonName(result.finish_reason)},
        {"audio_seconds", audio_seconds},
        {"seconds", seconds},
        {"rtf", seconds / audio_seconds},
    };
    std::cout << line.dump() << std::endl;
  }
  return 0;
}
