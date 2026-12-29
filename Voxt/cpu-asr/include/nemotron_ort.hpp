#pragma once

#include "nemotron_cache.hpp"
#include "zipformer_ort.hpp" // existing runtime loader, including Windows DLL lookup
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

namespace voxt::diar {
inline Floats readSilence(const std::filesystem::path &dir) {
  const auto path = dir / "diar_config.json";
  if (std::filesystem::file_size(path) > 65536)
    throw std::runtime_error("bad model config");
  std::ifstream f(path, std::ios::binary);
  std::string json((std::istreambuf_iterator<char>(f)), {});
  auto pos = json.find("\"silence_embed\"");
  auto open = json.find('[', pos), close = json.find(']', open);
  if (open == std::string::npos || close == std::string::npos)
    throw std::runtime_error("missing silence embedding");
  auto data = json.substr(open + 1, close - open - 1);
  std::replace(data.begin(), data.end(), ',', ' ');
  std::istringstream input(data);
  input.imbue(std::locale::classic());
  Floats silence(kDim);
  for (float &value : silence)
    if (!(input >> value) || !std::isfinite(value))
      throw std::runtime_error("invalid silence embedding");
  if (!(input >> std::ws).eof())
    throw std::runtime_error("too many silence values");
  return silence;
}

// Both graphs have dynamic time axes. Pass only valid frames, including
// zero cached frames on the first step. Never feed right context back
// into the cache until it becomes the next chunk.
class Graphs {
  const OrtApi *api_;
  OrtEnv *env_ = nullptr;
  OrtSessionOptions *opts_ = nullptr;
  OrtMemoryInfo *cpu_ = nullptr;
  OrtSession *front_ = nullptr, *step_ = nullptr;
  float empty_ = 0;

  void check(OrtStatus *status) {
    if (status) {
      auto message = std::string(api_->GetErrorMessage(status));
      api_->ReleaseStatus(status);
      throw std::runtime_error(message);
    }
  }

  void clear() {
    if (step_)
      api_->ReleaseSession(step_);
    if (front_)
      api_->ReleaseSession(front_);
    if (cpu_)
      api_->ReleaseMemoryInfo(cpu_);
    if (opts_)
      api_->ReleaseSessionOptions(opts_);
    if (env_)
      api_->ReleaseEnv(env_);
  }

  struct Tensor {
    const char *name;
    float *data;
    std::vector<int64_t> dims;
  };

  template <size_t N>
  std::array<Floats, N> run(OrtSession *model, std::initializer_list<Tensor> inputs,
                            std::array<const char *, N> names) {
    std::vector<const char *> keys;
    std::vector<const OrtValue *> values;
    std::vector<std::unique_ptr<OrtValue, decltype(api_->ReleaseValue)>> owned;
    std::array<OrtValue *, N> results{};
    std::array<Floats, N> out{};
    owned.reserve(inputs.size() + N);
    for (const auto &tensor : inputs) {
      const auto &dims = tensor.dims;
      size_t n = 1;
      for (int64_t d : dims)
        n *= size_t(d);
      OrtValue *v = nullptr;
      check(api_->CreateTensorWithDataAsOrtValue(
          cpu_, n ? tensor.data : &empty_, n * sizeof(float), dims.data(),
          dims.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v));
      owned.emplace_back(v, api_->ReleaseValue);
      keys.push_back(tensor.name);
      values.push_back(v);
    }
    auto status = api_->Run(model, nullptr, keys.data(), values.data(), keys.size(),
                            names.data(), N, results.data());
    for (auto *v : results)
      owned.emplace_back(v, api_->ReleaseValue);
    check(status);
    for (size_t i = 0; i < N; ++i) {
      OrtTensorTypeAndShapeInfo *shape = nullptr;
      check(api_->GetTensorTypeAndShape(results[i], &shape));
      std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(api_->ReleaseTensorTypeAndShapeInfo)>
          guard(shape, api_->ReleaseTensorTypeAndShapeInfo);
      ONNXTensorElementDataType type;
      size_t count = 0;
      check(api_->GetTensorElementType(shape, &type));
      check(api_->GetTensorShapeElementCount(shape, &count));
      if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || count > 1024 * 1024 || !count)
        throw std::runtime_error("unexpected graph output");
      void *ptr = nullptr;
      check(api_->GetTensorMutableData(results[i], &ptr));
      auto first = static_cast<const float *>(ptr);
      out[i].assign(first, first + count);
    }
    return out;
  }

public:
  explicit Graphs(const std::filesystem::path &dir)
      : api_(sglang_zipformer::ResolveOrtApiBase()->GetApi(17)) {
    if (!api_)
      throw std::runtime_error("ONNX Runtime API 17 required");
    try {
      check(api_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "voxt-speaker", &env_));
      check(api_->CreateSessionOptions(&opts_));
      check(api_->SetIntraOpNumThreads(opts_, 2));
      check(api_->SetInterOpNumThreads(opts_, 1));
      check(api_->SetSessionExecutionMode(opts_, ORT_SEQUENTIAL));
      check(api_->SetSessionGraphOptimizationLevel(opts_, ORT_ENABLE_ALL));
      // Avoid spinning while the meeting waits for another audio packet.
      check(api_->AddSessionConfigEntry(opts_, "session.intra_op.allow_spinning", "0"));
      check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cpu_));
      check(api_->CreateSession(env_, (dir / "diar_frontend.onnx").c_str(), opts_, &front_));
      check(api_->CreateSession(env_, (dir / "diar_step.int8.onnx").c_str(), opts_, &step_));
    } catch (...) {
      clear();
      throw;
    }
  }
  Graphs(const Graphs &) = delete;
  Graphs &operator=(const Graphs &) = delete;
  ~Graphs() { clear(); }

  Floats mel(Floats &pcm) {
    auto result = run<1>(front_, {{"audio", pcm.data(), {1, int64_t(pcm.size())}}}, {"log_mel"});
    return std::move(result[0]);
  }

  std::array<Floats, 3> step(float *features, size_t frames, Floats &cache) {
    return run<3>(step_,
                  {{"features", features, {1, int64_t(frames), kMel}},
                   {"cache_embeds", cache.data(), {1, int64_t(cache.size() / kDim), kDim}}},
                  {"chunk_embeds", "probs", "frame_probs"});
  }
};

class Stream {
  History history_;
  Graphs graphs_;
  Floats samples_;
  size_t left_ = 0;
  bool finished_ = false;

public:
  explicit Stream(const std::filesystem::path &dir)
      : history_(readSilence(dir)), graphs_(dir) {}

  Floats append(const Floats &audio, bool final) {
    if (finished_ || audio.size() > 16000)
      throw std::runtime_error("bad stream input");
    finished_ = final;
    samples_.insert(samples_.end(), audio.begin(), audio.end());
    Floats output;
    constexpr size_t window = (kChunk + kAhead) * kStack;
    // Retain the previous two hops for pre-emphasis and the centered
    // 512-point FFT. Packet boundaries must not change the frontend.
    // FluidAudio finishes at 1 + floor((N + 512 - 400) / hop).
    // Compute the padded extent once, preserving zero padding after
    // pre-emphasis, even for a final packet shorter than one hop.
    size_t available = samples_.size() - left_;
    if (final && !samples_.empty())
      available += kHop + 512 - 400;
    while (available > 0) {
      if (!final && available < (window - 1) * kHop + 256)
        break;
      const size_t frames = std::min(window, available / kHop);
      if (frames == 0)
        break;
      const size_t core = std::min(kChunk * kStack, frames);
      // The export starts at the unpadded DFT convolution. Match the
      // training frontend: pre-emphasize first, then center-pad with zeros.
      Floats pcm((frames - 1) * kHop + 512, 0.f);
      for (size_t i = 0; i < pcm.size(); ++i) {
        if (i + left_ < 256)
          continue;
        size_t n = i + left_ - 256;
        if (n < samples_.size())
          pcm[i] = samples_[n] - (n ? .97f * samples_[n - 1] : 0.f);
      }
      Floats mel = graphs_.mel(pcm);
      if (mel.size() != frames * kMel)
        throw std::runtime_error("unexpected frontend length");
      // The transformer stacks every eight 10 ms frames. Pad only the
      // final, incomplete group, never emit the artificial tail.
      const size_t padded = (frames + kStack - 1) / kStack * kStack;
      mel.resize(padded * kMel, 0.f);
      auto cache = history_.embeddings();
      auto result = graphs_.step(mel.data(), padded, cache);
      auto &scores = result[1];
      const size_t start = history_.size() * kStack * kSpeakers;
      const size_t end = start + core * kSpeakers;
      if (scores.size() < end)
        throw std::runtime_error("short step output");
      output.insert(output.end(), scores.begin() + start, scores.begin() + end);
      history_.update(result[0], result[2], (core + kStack - 1) / kStack);
      available -= core * kHop;
      const size_t consumed = left_ + core * kHop;
      left_ = std::min(2 * kHop, consumed);
      samples_.erase(samples_.begin(), samples_.begin() + (consumed - left_));
    }
    return output;
  }
};
} // namespace voxt::diar
