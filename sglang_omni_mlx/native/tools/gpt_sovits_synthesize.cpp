// SPDX-License-Identifier: Apache-2.0
// Synthesizes speech with the native GPT-SoVITS runtime and prints one JSON
// line of timings per request.
//
//   gpt_sovits_synthesize --model-path DIR --text TEXT
//       --reference-audio ref.wav --reference-text T [--output out.wav]
//       [--language zh|en] [--no-split] [--stream] [--seed N]
//       [--temperature T] [--top-p P] [--top-k K] [--repetition-penalty R]
//       [--max-new-tokens N] [--speed S] [--noise-scale N] [--sample-steps N]
//       [--cfg-rate R] [--semantic-batch N] [--decode-batch N]
//       [--text-data DIR] [--repeat N] [--semantic-bits 6|16]
//       [--full-precision]
//   gpt_sovits_synthesize --model-path DIR --requests requests.jsonl
//
// Each line of --requests is an object of id, text, reference_audio,
// reference_text, output and, optionally, language, seed and stream; the other
// options apply to every line. --repeat runs each request N times and reports
// every run. --semantic-bits 16 keeps the text-to-semantic layers in float16,
// rather than in 6 bits, and --full-precision computes everything in float32.

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/audio.h"
#include "common/generation.h"
#include "common/layers.h"
#include "gpt_sovits/gpt_sovits_model.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

namespace mx = mlx::core;

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

gpt_sovits::TextLanguage ParseLanguage(const std::string &name) {
  if (name == "zh") {
    return gpt_sovits::TextLanguage::kChinese;
  } else if (name == "en") {
    return gpt_sovits::TextLanguage::kEnglish;
  } else {
    throw std::runtime_error("--language takes zh or en, not " + name);
  }
}

struct NamedRequest {
  std::string id;
  std::string output_path;
  gpt_sovits::SynthesisRequest synthesis;
};

} // namespace

int main(int argc, char **argv) {
  std::string model_path;
  std::string requests_path;
  std::string reference_audio_path;
  gpt_sovits::ModelOptions model_options;
  NamedRequest base;
  std::vector<std::pair<std::string, std::string>> decode_arguments;
  int repeat_count = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--no-split") {
      base.synthesis.split_sentences = false;
      continue;
    } else if (argument == "--stream") {
      base.synthesis.stream = true;
      continue;
    } else if (argument == "--full-precision") {
      model_options.use_half_precision = false;
      continue;
    } else if (i + 1 >= argc) {
      std::cerr << argv[0] << ": missing value for " << argument << "\n";
      return 2;
    } else {
    }
    const std::string value = argv[++i];
    if (argument == "--model-path") {
      model_path = value;
    } else if (argument == "--requests") {
      requests_path = value;
    } else if (argument == "--text") {
      base.synthesis.text = value;
    } else if (argument == "--reference-audio") {
      reference_audio_path = value;
    } else if (argument == "--reference-text") {
      base.synthesis.reference_text = value;
    } else if (argument == "--output") {
      base.output_path = value;
    } else if (argument == "--language") {
      base.synthesis.language = ParseLanguage(value);
    } else if (argument == "--seed") {
      base.synthesis.seed = std::stoull(value);
    } else if (argument == "--temperature") {
      base.synthesis.sampling.temperature = std::stof(value);
    } else if (argument == "--top-p") {
      base.synthesis.sampling.top_p = std::stof(value);
    } else if (argument == "--top-k") {
      base.synthesis.sampling.top_k = std::stoi(value);
    } else if (argument == "--repetition-penalty") {
      base.synthesis.sampling.repetition_penalty = std::stof(value);
    } else if (argument == "--max-new-tokens") {
      base.synthesis.max_new_tokens = std::stoi(value);
    } else if (argument == "--speed" || argument == "--noise-scale" ||
               argument == "--sample-steps" || argument == "--cfg-rate") {
      decode_arguments.emplace_back(argument, value);
    } else if (argument == "--semantic-batch") {
      model_options.max_semantic_batch = std::stoi(value);
    } else if (argument == "--decode-batch") {
      model_options.max_decode_batch = std::stoi(value);
    } else if (argument == "--semantic-bits") {
      model_options.semantic_bits = gpt_sovits::ParseSemanticBits(value);
    } else if (argument == "--text-data") {
      model_options.text_data_directory = value;
    } else if (argument == "--repeat") {
      repeat_count = std::stoi(value);
    } else {
      std::cerr << argv[0] << ": unknown option " << argument << "\n";
      return 2;
    }
  }

  mx::set_cache_limit(gpt_sovits::kCacheLimitBytes);
  const auto load_started = std::chrono::steady_clock::now();
  const gpt_sovits::GptSovitsModel model(model_path, model_options);
  const double load_seconds = SecondsSince(load_started);
  gpt_sovits::DecodeOptions &decode = base.synthesis.decode;
  decode = model.default_decode_options();
  for (const auto &[argument, value] : decode_arguments) {
    if (argument == "--speed") {
      decode.speed = std::stof(value);
    } else if (argument == "--noise-scale") {
      decode.noise_scale = std::stof(value);
    } else if (argument == "--sample-steps") {
      decode.flow_steps = std::stoi(value);
    } else {
      decode.guidance_rate = std::stof(value);
    }
  }

  std::vector<NamedRequest> requests;
  if (requests_path.empty()) {
    base.synthesis.reference_wav = omni_common::ReadFile(reference_audio_path);
    requests.push_back(std::move(base));
  } else {
    std::ifstream lines(requests_path);
    for (std::string line; std::getline(lines, line);) {
      if (line.empty()) {
        continue;
      } else {
      }
      const nlohmann::json given = nlohmann::json::parse(line);
      NamedRequest request = base;
      request.id = given.at("id");
      request.output_path = given.at("output");
      request.synthesis.text = given.at("text");
      request.synthesis.reference_wav =
          omni_common::ReadFile(given.at("reference_audio").get<std::string>());
      request.synthesis.reference_text = given.at("reference_text");
      if (given.contains("language")) {
        request.synthesis.language = ParseLanguage(given["language"]);
      } else {
      }
      request.synthesis.seed = given.value("seed", request.synthesis.seed);
      request.synthesis.stream =
          given.value("stream", request.synthesis.stream);
      requests.push_back(std::move(request));
    }
  }

  for (const NamedRequest &request : requests) {
    for (int repeat = 0; repeat < repeat_count; ++repeat) {
      mx::reset_peak_memory();
      std::vector<float> audio;
      const auto started = std::chrono::steady_clock::now();
      const gpt_sovits::SynthesisResult result = model.Synthesize(
          request.synthesis,
          [&audio](std::vector<float> samples) {
            audio.insert(audio.end(), samples.begin(), samples.end());
          },
          [] {});
      const double seconds = SecondsSince(started);
      const double audio_seconds =
          static_cast<double>(audio.size()) / model.sample_rate();
      if (!request.output_path.empty()) {
        std::ofstream(request.output_path, std::ios::binary)
            << omni_common::WavBytes(omni_common::Pcm16Bytes(audio),
                                     model.sample_rate());
      } else {
      }
      const nlohmann::json line = {
          {"id", request.id},
          {"version", gpt_sovits::VersionName(model.version())},
          {"prompt_token_count", result.prompt_token_count},
          {"completion_token_count", result.completion_token_count},
          {"finish_reason",
           omni_common::FinishReasonName(result.finish_reason)},
          {"load_seconds", load_seconds},
          {"voice_seconds", result.seconds.voice},
          {"frontend_seconds", result.seconds.frontend},
          {"semantic_seconds", result.seconds.semantic},
          {"decode_seconds", result.seconds.decode},
          {"first_audio_seconds", result.seconds.first_audio},
          {"seconds", seconds},
          {"audio_seconds", audio_seconds},
          {"real_time_factor",
           audio_seconds > 0 ? seconds / audio_seconds : 0.0},
          {"peak_memory_bytes", mx::get_peak_memory()},
          {"cache_memory_bytes", mx::get_cache_memory()},
      };
      std::cout << line.dump() << std::endl;
    }
  }
  return 0;
}
