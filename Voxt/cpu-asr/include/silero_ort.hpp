#pragma once

#include <onnxruntime_c_api.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

#include "zipformer_ort.hpp"

namespace sglang_silero {

// Streaming Silero VAD v5 ONNX scorer compatible with Voxt's /v1/vad/stream
// WebSocket chunks (512 samples at 16 kHz, 64-sample sliding context).
class SileroStreamScorer {
public:
  static constexpr int kSampleRate = 16000;
  static constexpr int kChunkSamples = 512;
  static constexpr int kContextSamples = 64;
  static constexpr int kWindowSamples = kContextSamples + kChunkSamples;

  struct StreamState {
    std::array<float, 2 * 1 * 128> state{};
    std::array<float, kContextSamples> context{};
  };

  explicit SileroStreamScorer(const std::string &vad_onnx_path) {
    const OrtApiBase *base = sglang_zipformer::ResolveOrtApiBase();
    ort_ = base->GetApi(17);
    if (!ort_)
      throw std::runtime_error("OrtGetApiBase()->GetApi(17) returned null");
    Check(ort_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "sgl_silero", &env_));
    Check(ort_->CreateSessionOptions(&so_));
    Check(ort_->SetIntraOpNumThreads(so_, 1));
    Check(ort_->SetInterOpNumThreads(so_, 1));
    Check(ort_->SetSessionExecutionMode(so_, ORT_SEQUENTIAL));
    Check(ort_->SetSessionGraphOptimizationLevel(so_, ORT_ENABLE_ALL));
#ifdef _WIN32
    int wlen =
        MultiByteToWideChar(CP_UTF8, 0, vad_onnx_path.c_str(), -1, nullptr, 0);
    std::wstring wpath(wlen > 0 ? wlen - 1 : 0, L'\0');
    if (wlen > 1) {
      MultiByteToWideChar(CP_UTF8, 0, vad_onnx_path.c_str(), -1, &wpath[0],
                          wlen);
    }
    Check(ort_->CreateSession(env_, wpath.c_str(), so_, &sess_));
#else
    Check(ort_->CreateSession(env_, vad_onnx_path.c_str(), so_, &sess_));
#endif
    Check(
        ort_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_));
  }

  ~SileroStreamScorer() {
    if (ort_) {
      if (mem_)
        ort_->ReleaseMemoryInfo(mem_);
      if (sess_)
        ort_->ReleaseSession(sess_);
      if (so_)
        ort_->ReleaseSessionOptions(so_);
      if (env_)
        ort_->ReleaseEnv(env_);
    }
  }

  SileroStreamScorer(const SileroStreamScorer &) = delete;
  SileroStreamScorer &operator=(const SileroStreamScorer &) = delete;

  float ScoreChunk(const float *samples512, StreamState &st) const {
    std::array<float, kWindowSamples> window{};
    std::memcpy(window.data(), st.context.data(),
                kContextSamples * sizeof(float));
    std::memcpy(window.data() + kContextSamples, samples512,
                kChunkSamples * sizeof(float));

    const int64_t in_shape[2] = {1, kWindowSamples};
    const int64_t st_shape[3] = {2, 1, 128};
    int64_t sr_val = kSampleRate;

    OrtValue *in_t = nullptr;
    OrtValue *st_t = nullptr;
    OrtValue *sr_t = nullptr;
    Check(ort_->CreateTensorWithDataAsOrtValue(
        mem_, window.data(), window.size() * sizeof(float), in_shape, 2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_t));
    Check(ort_->CreateTensorWithDataAsOrtValue(
        mem_, st.state.data(), st.state.size() * sizeof(float), st_shape, 3,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &st_t));
    Check(ort_->CreateTensorWithDataAsOrtValue(
        mem_, &sr_val, sizeof(sr_val), nullptr, 0,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &sr_t));

    const char *in_names[3] = {"input", "state", "sr"};
    const char *out_names[2] = {"output", "stateN"};
    OrtValue *ins[3] = {in_t, st_t, sr_t};
    OrtValue *outs[2] = {nullptr, nullptr};
    OrtStatus *status =
        ort_->Run(sess_, nullptr, in_names, ins, 3, out_names, 2, outs);
    ort_->ReleaseValue(in_t);
    ort_->ReleaseValue(st_t);
    ort_->ReleaseValue(sr_t);
    if (status) {
      for (OrtValue *o : outs) {
        if (o)
          ort_->ReleaseValue(o);
      }
      Check(status);
    }

    float *prob_ptr = nullptr;
    float *next_state = nullptr;
    Check(ort_->GetTensorMutableData(outs[0],
                                     reinterpret_cast<void **>(&prob_ptr)));
    Check(ort_->GetTensorMutableData(outs[1],
                                     reinterpret_cast<void **>(&next_state)));
    const float prob = std::clamp(*prob_ptr, 0.0f, 1.0f);
    std::memcpy(st.state.data(), next_state, st.state.size() * sizeof(float));
    std::memcpy(st.context.data(),
                samples512 + (kChunkSamples - kContextSamples),
                kContextSamples * sizeof(float));
    ort_->ReleaseValue(outs[0]);
    ort_->ReleaseValue(outs[1]);
    return prob;
  }

private:
  void Check(OrtStatus *s) const {
    if (s) {
      std::string msg = ort_->GetErrorMessage(s);
      ort_->ReleaseStatus(s);
      throw std::runtime_error(msg);
    }
  }

  const OrtApi *ort_ = nullptr;
  OrtEnv *env_ = nullptr;
  OrtSessionOptions *so_ = nullptr;
  OrtSession *sess_ = nullptr;
  OrtMemoryInfo *mem_ = nullptr;
};

} // namespace sglang_silero
