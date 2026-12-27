// SPDX-License-Identifier: Apache-2.0
#include "runtime/programs.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/platform/platform.h>

#include "common/files.h"
#include "common/generation.h"

namespace omni_executorch {

namespace {

#ifdef _WIN32
constexpr const char *kSystem = "windows";
#else
constexpr const char *kSystem = "linux";
#endif
constexpr int kTimedRuns = 6;

using executorch::aten::Device;
using executorch::aten::DeviceType;
using executorch::aten::ScalarType;
using executorch::runtime::Error;

void Check(Error error, const std::string &action) {
  if (error != Error::Ok) {
    throw std::runtime_error("cannot " + action + ": ExecuTorch error " +
                             std::to_string(static_cast<int>(error)));
  } else {
  }
}

ScalarType ScalarTypeOf(ElementType type) {
  switch (type) {
  case ElementType::kInt64:
    return ScalarType::Long;
  case ElementType::kBfloat16:
    return ScalarType::BFloat16;
  case ElementType::kFloat32:
    return ScalarType::Float;
  }
  throw std::logic_error("unknown element type");
}

// ExecuTorch describes each method that it loads, which only leaves failures to
// report.
void LogFailure(et_timestamp_t, et_pal_log_level_t level, const char *,
                const char *, size_t, const char *message, size_t length) {
  if (level == et_pal_log_level_t::kError ||
      level == et_pal_log_level_t::kFatal) {
    std::cerr << "executorch: " << std::string_view(message, length)
              << std::endl;
  } else {
  }
}

} // namespace

void CheckCuda(cudaError_t error) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error));
  } else {
  }
}

void CopyToDevice(void *device, const void *host, size_t byte_count) {
  CheckCuda(cudaMemcpyAsync(device, host, byte_count, cudaMemcpyHostToDevice,
                            cudaStreamPerThread));
}

void CopyToHost(void *host, const void *device, size_t byte_count) {
  CheckCuda(cudaMemcpyAsync(host, device, byte_count, cudaMemcpyDeviceToHost,
                            cudaStreamPerThread));
  WaitForDevice();
}

void CopyOnDevice(void *output, const void *input, size_t byte_count) {
  CheckCuda(cudaMemcpyAsync(output, input, byte_count, cudaMemcpyDeviceToDevice,
                            cudaStreamPerThread));
}

void WaitForDevice() { CheckCuda(cudaStreamSynchronize(cudaStreamPerThread)); }

DeviceMemory AllocateOnDevice(size_t byte_count) {
  void *memory = nullptr;
  CheckCuda(cudaMalloc(&memory, byte_count));
  return DeviceMemory(memory);
}

PinnedMemory AllocatePinned(size_t byte_count) {
  void *memory = nullptr;
  CheckCuda(cudaMallocHost(&memory, byte_count));
  return PinnedMemory(memory);
}

executorch::extension::TensorPtr
DeviceTensor(const void *data, std::vector<int> sizes, ElementType type) {
  return executorch::extension::from_blob(
      const_cast<void *>(data), {sizes.begin(), sizes.end()},
      ScalarTypeOf(type), Device(DeviceType::CUDA, 0));
}

nlohmann::json ConfigurePrograms(const std::filesystem::path &directory) {
  executorch::runtime::register_pal(
      executorch::runtime::PalImpl::create(LogFailure, __FILE__));
  const nlohmann::json settings =
      omni_common::ReadJson(directory / "settings.json");
  std::vector<std::string> graph_methods = {"round", "encode_one"};
  for (const int rows : settings.value("fixed_rows", std::vector<int>())) {
    graph_methods.push_back("prefill_" + std::to_string(rows));
  }
  for (const int frames : settings.value("fixed_frames", std::vector<int>())) {
    graph_methods.push_back("encode_short_" + std::to_string(frames));
  }
  std::string names;
  for (const std::string &method : graph_methods) {
    names += (names.empty() ? "" : ",") + method;
  }
  executorch::runtime::BackendOptions<2> options;
  Check(options.set_option("weight_sharing_across_methods", true),
        "share weights");
  Check(options.set_option("enable_cuda_graph_for_method", names.c_str()),
        "choose the CUDA graphs");
  Check(executorch::runtime::set_option("CudaBackend", options.view()),
        "configure the CUDA backend");
  return settings;
}

double ShortestMilliseconds(const std::function<void()> &run) {
  double shortest = std::numeric_limits<double>::infinity();
  for (int i = 0; i < kTimedRuns; ++i) {
    WaitForDevice();
    const auto started = std::chrono::steady_clock::now();
    run();
    WaitForDevice();
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - started;
    shortest = std::min(shortest, elapsed.count());
  }
  return shortest;
}

void ThrowIfCancelled(const std::atomic<bool> &cancel) {
  if (cancel.load()) {
    throw omni_common::GenerationCancelled();
  } else {
  }
}

size_t Aligned(size_t byte_count) {
  return (byte_count + kAlignment - 1) / kAlignment * kAlignment;
}

int RoundUp(int value, int step) { return (value + step - 1) / step * step; }

Program::Program(const std::filesystem::path &directory,
                 const std::string &name)
    : module_((directory / kSystem / (name + ".pte")).string(),
              (directory / (name + ".ptd")).string(),
              executorch::extension::Module::LoadMode::Mmap) {
  Check(module_.load(), "load " + (directory / name).string());
}

void Program::LoadMethod(const std::string &method) {
  Check(module_.load_method(method), "load the method " + method);
  const auto meta = module_.method_meta(method);
  Check(meta.error(), "describe the method " + method);
  const auto output = meta->output_tensor_meta(0);
  Check(output.error(), "describe the output of " + method);
  DeviceMemory memory = AllocateOnDevice(output->nbytes());
  const auto tensor = executorch::extension::from_blob(
      memory.get(), {output->sizes().begin(), output->sizes().end()},
      output->scalar_type(), Device(DeviceType::CUDA, 0));
  Check(module_.set_output(method, tensor), "set the output of " + method);
  outputs_.push_back(std::move(memory));
}

executorch::aten::Tensor
Program::Run(const std::string &method,
             const std::vector<executorch::extension::TensorPtr> &inputs) {
  const auto outputs = module_.execute(
      method,
      std::vector<executorch::runtime::EValue>(inputs.begin(), inputs.end()));
  Check(outputs.error(), "run the method " + method);
  return outputs->at(0).toTensor();
}

} // namespace omni_executorch
