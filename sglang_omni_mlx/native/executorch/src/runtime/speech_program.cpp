// SPDX-License-Identifier: Apache-2.0
#include "runtime/speech_program.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "common/text.h"
#include "common/wav.h"

namespace omni_executorch {

namespace {

constexpr int kFrameSamples = omni_common::kSampleRate / 100;
constexpr int kRowFrames = 8;
// Half a window of 25 ms, and one more for the preemphasis.
constexpr int kSamplesBefore = 201;
constexpr int kSamplesAfter = 40;
constexpr int kLeastRows = 2;
// Of a transducer's step: a token or -1, its frame and how far it moved on.
constexpr size_t kStepNumbers = 3;

} // namespace

SpeechProgram::SpeechProgram(const std::filesystem::path &directory,
                             const std::vector<std::string> &methods)
    : settings_(ConfigurePrograms(directory)), program_(directory, "model") {
  for (const std::string &method : methods) {
    program_.LoadMethod(method);
  }
}

std::vector<int>
SpeechProgram::Run(const std::string &method, const std::vector<float> &samples,
                   const std::vector<std::vector<int>> &numbers) {
  size_t byte_count = Aligned(samples.size() * sizeof(float));
  for (const std::vector<int> &values : numbers) {
    byte_count += Aligned(values.size() * sizeof(int64_t));
  }
  const auto reserve = [&](size_t needed) {
    if (needed > byte_count_) {
      host_ = AllocatePinned(needed);
      device_ = AllocateOnDevice(needed);
      byte_count_ = needed;
    } else {
    }
  };
  reserve(byte_count);
  auto *const host = static_cast<char *>(host_.get());
  const auto *const device = static_cast<const char *>(device_.get());
  std::vector<executorch::extension::TensorPtr> inputs;
  size_t offset = 0;
  if (!samples.empty()) {
    std::memcpy(host, samples.data(), samples.size() * sizeof(float));
    inputs.push_back(DeviceTensor(device, {static_cast<int>(samples.size())},
                                  ElementType::kFloat32));
    offset += Aligned(samples.size() * sizeof(float));
  } else {
  }
  for (const std::vector<int> &values : numbers) {
    std::copy(values.begin(), values.end(),
              reinterpret_cast<int64_t *>(host + offset));
    inputs.push_back(DeviceTensor(device + offset,
                                  {static_cast<int>(values.size())},
                                  ElementType::kInt64));
    offset += Aligned(values.size() * sizeof(int64_t));
  }
  CopyToDevice(device_.get(), host_.get(), byte_count);
  const executorch::aten::Tensor output = program_.Run(method, inputs);
  if (output.nbytes() > byte_count_) {
    WaitForDevice();
    reserve(output.nbytes());
  } else {
  }
  CopyToHost(host_.get(), output.const_data_ptr(), output.nbytes());
  const auto *const first = static_cast<const int64_t *>(host_.get());
  return {first, first + output.numel()};
}

omni_common::ChunkTokens SpeechProgram::DecodeText(
    int encoded_rows, const omni_common::ChunkDecodeOptions &options,
    int max_new_tokens, int end_of_text_id, const std::atomic<bool> &cancel) {
  if (options.temperature > 0.0f) {
    throw std::invalid_argument(
        "exported programs always take the most likely token, so temperature "
        "must be 0");
  } else {
  }
  const int prompt_length = static_cast<int>(options.prompt_ids.size());
  const int limit = std::min(
      max_new_tokens, settings_.at("cache_length").get<int>() - prompt_length);
  omni_common::ChunkTokens result;
  if (limit <= 0) {
    return result;
  } else {
  }
  std::vector<int> &token_ids = result.token_ids;
  std::vector<int> predicted =
      Run("begin", {}, {options.prompt_ids, {encoded_rows}});
  while (true) {
    for (const int token_id : predicted) {
      if (token_id == end_of_text_id) {
        return result;
      } else {
      }
      token_ids.push_back(token_id);
      if (options.stop_on_token_loop && omni_common::IsTokenLoop(token_ids)) {
        token_ids = omni_common::CollapseTokenLoop(token_ids);
        return result;
      } else if (static_cast<int>(token_ids.size()) == limit) {
        result.reached_token_limit = true;
        return result;
      } else {
      }
    }
    ThrowIfCancelled(cancel);
    const int position = prompt_length + static_cast<int>(token_ids.size()) - 1;
    predicted =
        Run("round", {}, {{token_ids.back()}, {position}, {encoded_rows}});
  }
}

std::vector<omni_common::TransducerToken>
SpeechProgram::DecodeFrames(int stream, int first_frame,
                            const std::atomic<bool> &cancel) {
  std::vector<omni_common::TransducerToken> tokens;
  int frames_left = 1;
  while (frames_left > 0) {
    ThrowIfCancelled(cancel);
    const std::vector<int> round = Run("round", {}, {{stream}});
    frames_left = round.front();
    for (size_t step = 1; step < round.size(); step += kStepNumbers) {
      if (round[step] >= 0) {
        tokens.push_back(
            {round[step], first_frame + round[step + 1], round[step + 2]});
      } else {
      }
    }
  }
  return tokens;
}

std::vector<float> Padded(const std::vector<float> &samples, size_t before,
                          size_t sample_count) {
  std::vector<float> padded(sample_count, 0.0f);
  const size_t copied = std::min(samples.size(), sample_count - before);
  std::copy(samples.begin(), samples.begin() + copied, padded.begin() + before);
  return padded;
}

NemoInput NemoInputOf(const std::vector<float> &samples, int most_rows) {
  const int frame_count = 1 + static_cast<int>(samples.size()) / kFrameSamples;
  const int rows =
      std::max(kLeastRows, RoundUp(frame_count, kRowFrames) / kRowFrames);
  if (rows > most_rows) {
    throw std::invalid_argument("the audio is longer than the " +
                                std::to_string(most_rows * kRowFrames / 100) +
                                " s that these programs take at once");
  } else {
  }
  const size_t sample_count =
      static_cast<size_t>(rows) * kRowFrames * kFrameSamples + kSamplesBefore +
      kSamplesAfter;
  return {Padded(samples, kSamplesBefore, sample_count), frame_count};
}

} // namespace omni_executorch
