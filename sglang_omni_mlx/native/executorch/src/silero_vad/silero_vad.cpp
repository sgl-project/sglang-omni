// SPDX-License-Identifier: Apache-2.0
#include "silero_vad/silero_vad.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <stdexcept>

#include "common/files.h"
#include "nlohmann/json.hpp"

namespace silero_vad {

namespace {

constexpr int kWindowSamples = kContextSamples + kChunkSamples;
constexpr int kReflectedSamples = 64;
constexpr int kStftHop = 128;
constexpr int kFrequencies = 129;
// A thread takes about as long to start as a chunk.
constexpr int kChunksPerThread = 16;
constexpr int kMostThreads = 4;

float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// The input [steps, size] with one step of zeros on both ends.
std::vector<float> Padded(const std::vector<float> &input, int size) {
  std::vector<float> padded(input.size() + 2 * size);
  std::copy(input.begin(), input.end(), padded.begin() + size);
  return padded;
}

// The weights [outputs, values] of a layer as [values, outputs].
std::vector<float> Transposed(const std::vector<float> &weights, int outputs) {
  const size_t values = weights.size() / outputs;
  std::vector<float> transposed(weights.size());
  for (size_t i = 0; i < weights.size(); ++i) {
    transposed[i % values * outputs + i / values] = weights[i];
  }
  return transposed;
}

} // namespace

std::vector<float> SileroVAD::Layer::Convolve(const std::vector<float> &input,
                                              int stride) const {
  const int kernel_values = kernel_size * inputs;
  const int steps =
      (static_cast<int>(input.size()) - kernel_values) / (stride * inputs) + 1;
  std::vector<float> output;
  output.reserve(static_cast<size_t>(steps) * outputs);
  for (int step = 0; step < steps; ++step) {
    const float *values = &input[static_cast<size_t>(step) * stride * inputs];
    output.insert(output.end(), biases.begin(), biases.end());
    float *sums = &output[static_cast<size_t>(step) * outputs];
    // Every sum grows by itself, so the compiler can add several at once, and
    // four values at a time need a quarter of the loads and stores.
    int value = 0;
    for (; value + 4 <= kernel_values; value += 4) {
      const float *first = &weights[static_cast<size_t>(value) * outputs];
      const float *second = first + outputs;
      const float *third = second + outputs;
      const float *fourth = third + outputs;
      for (int i = 0; i < outputs; ++i) {
        sums[i] += first[i] * values[value] + second[i] * values[value + 1] +
                   third[i] * values[value + 2] + fourth[i] * values[value + 3];
      }
    }
    for (; value < kernel_values; ++value) {
      const float *last = &weights[static_cast<size_t>(value) * outputs];
      for (int i = 0; i < outputs; ++i) {
        sums[i] += last[i] * values[value];
      }
    }
  }
  return output;
}

SileroVAD::SileroVAD(const std::filesystem::path &model_directory) {
  const nlohmann::json config =
      omni_common::ReadJson(model_directory / "config.json");
  const nlohmann::json &branch = config.at("branch_16k");
  if (branch.at("sample_rate") != kSampleRate ||
      branch.at("chunk_size") != kChunkSamples ||
      branch.at("context_size") != kContextSamples ||
      branch.at("hop_length") != kStftHop ||
      branch.at("pad") != kReflectedSamples ||
      branch.at("cutoff") != kFrequencies) {
    throw std::runtime_error("unsupported Silero VAD branch configuration");
  } else {
  }
  defaults_ = {config.value("threshold", 0.5f),
               config.value("min_speech_duration_ms", 250),
               config.value("min_silence_duration_ms", 100),
               config.value("speech_pad_ms", 30)};

  // A safetensors file is the size of its header, the header and the tensors.
  const std::string file =
      omni_common::ReadFile(model_directory / "model.safetensors");
  uint64_t header_size = 0;
  if (file.size() < sizeof(header_size)) {
    throw std::runtime_error("model.safetensors is cut short");
  } else {
    std::memcpy(&header_size, file.data(), sizeof(header_size));
  }
  const nlohmann::json header =
      nlohmann::json::parse(file.substr(sizeof(header_size), header_size));
  const std::string data = file.substr(sizeof(header_size) + header_size);
  const auto load = [&](const std::string &name) {
    const nlohmann::json &tensor = header.at("vad_16k." + name);
    const size_t start = tensor.at("data_offsets").at(0);
    const size_t end = tensor.at("data_offsets").at(1);
    if (tensor.at("dtype") != "F32" || start > end || end > data.size()) {
      throw std::runtime_error("cannot read the Silero VAD tensor " + name);
    } else {
    }
    std::vector<float> values((end - start) / sizeof(float));
    std::memcpy(values.data(), data.data() + start, end - start);
    return values;
  };
  for (const char *name :
       {"stft_conv", "conv1", "conv2", "conv3", "conv4", "final_conv"}) {
    const std::string prefix(name);
    const std::vector<int> shape =
        header.at("vad_16k." + prefix + ".weight").at("shape");
    layers_[name] = {shape.at(0), shape.at(1), shape.at(2),
                     Transposed(load(prefix + ".weight"), shape.at(0)),
                     prefix == "stft_conv" ? std::vector<float>(shape.at(0))
                                           : load(prefix + ".bias")};
  }
  const int gates = 4 * kLstmSize;
  layers_["lstm_input"] = {gates, 1, kLstmSize,
                           Transposed(load("lstm.Wx"), gates),
                           load("lstm.bias")};
  layers_["lstm_hidden"] = {gates, 1, kLstmSize,
                            Transposed(load("lstm.Wh"), gates),
                            std::vector<float>(gates)};
}

std::vector<float> SileroVAD::Features(const float *context,
                                       const float *samples) const {
  std::vector<float> window(context, context + kContextSamples);
  window.insert(window.end(), samples, samples + kChunkSamples);
  for (int i = 0; i < kReflectedSamples; ++i) {
    window.push_back(window[kWindowSamples - 2 - i]);
  }

  const std::vector<float> spectrum =
      layers_.at("stft_conv").Convolve(window, kStftHop);
  const size_t frames = spectrum.size() / (2 * kFrequencies);
  std::vector<float> features(frames * kFrequencies);
  for (size_t frame = 0; frame < frames; ++frame) {
    const float *parts = &spectrum[frame * 2 * kFrequencies];
    for (int i = 0; i < kFrequencies; ++i) {
      features[frame * kFrequencies + i] =
          std::sqrt(parts[i] * parts[i] +
                    parts[kFrequencies + i] * parts[kFrequencies + i]);
    }
  }
  for (const auto &[name, stride] :
       {std::pair("conv1", 1), {"conv2", 2}, {"conv3", 2}, {"conv4", 1}}) {
    const Layer &layer = layers_.at(name);
    features = layer.Convolve(Padded(features, layer.inputs), stride);
    std::transform(features.begin(), features.end(), features.begin(),
                   [](float x) { return std::max(x, 0.0f); });
  }

  return features;
}

float SileroVAD::Advance(const std::vector<float> &features,
                         StreamState &state) const {
  std::vector<float> gates = layers_.at("lstm_input").Convolve(features, 1);
  const std::vector<float> hidden_gates =
      layers_.at("lstm_hidden").Convolve(state.hidden, 1);
  std::transform(gates.begin(), gates.end(), hidden_gates.begin(),
                 gates.begin(), std::plus<float>());
  std::vector<float> output(kLstmSize);
  for (int i = 0; i < kLstmSize; ++i) {
    // The input, forget, cell and output gates one after another.
    state.cell[i] = Sigmoid(gates[kLstmSize + i]) * state.cell[i] +
                    Sigmoid(gates[i]) * std::tanh(gates[2 * kLstmSize + i]);
    state.hidden[i] =
        Sigmoid(gates[3 * kLstmSize + i]) * std::tanh(state.cell[i]);
    output[i] = std::max(state.hidden[i], 0.0f);
  }
  return Sigmoid(layers_.at("final_conv").Convolve(output, 1)[0]);
}

std::vector<float> SileroVAD::Feed(const float *samples, int chunk_count,
                                   StreamState &state) const {
  // Only the LSTM needs the chunks in order.
  std::vector<std::vector<float>> features(chunk_count);
  const auto fill = [&](int begin, int end) {
    for (int chunk = begin; chunk < end; ++chunk) {
      const float *start = samples + chunk * kChunkSamples;
      features[chunk] = Features(
          chunk == 0 ? state.context.data() : start - kContextSamples, start);
    }
  };
  const int thread_count =
      std::clamp(chunk_count / kChunksPerThread, 1, kMostThreads);
  std::vector<std::future<void>> others;
  for (int i = 1; i < thread_count; ++i) {
    others.push_back(std::async(std::launch::async, fill,
                                chunk_count * i / thread_count,
                                chunk_count * (i + 1) / thread_count));
  }
  fill(0, chunk_count / thread_count);
  for (std::future<void> &other : others) {
    other.get();
  }
  std::vector<float> probabilities(chunk_count);
  for (int chunk = 0; chunk < chunk_count; ++chunk) {
    probabilities[chunk] = Advance(features[chunk], state);
  }
  if (chunk_count > 0) {
    const float *end = samples + chunk_count * kChunkSamples;
    state.context.assign(end - kContextSamples, end);
  } else {
  }
  return probabilities;
}

std::vector<float>
SileroVAD::PredictProbabilities(const std::vector<float> &samples) const {
  const size_t chunk_count =
      (samples.size() + kChunkSamples - 1) / kChunkSamples;
  std::vector<float> padded(samples);
  padded.resize(chunk_count * kChunkSamples);
  StreamState state;
  return Feed(padded.data(), static_cast<int>(chunk_count), state);
}

} // namespace silero_vad
