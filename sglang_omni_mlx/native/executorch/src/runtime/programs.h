// SPDX-License-Identifier: Apache-2.0
// ExecuTorch programs whose inputs and outputs stay on the GPU.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

#include "nlohmann/json.hpp"

namespace omni_executorch {

void CheckCuda(cudaError_t error);

// note (XXXXRT): the CUDA backend runs on the stream of the calling thread, so
// copies on it need no other synchronization.
void CopyToDevice(void *device, const void *host, size_t byte_count);
void CopyToHost(void *host, const void *device, size_t byte_count);
void CopyOnDevice(void *output, const void *input, size_t byte_count);
void WaitForDevice();

struct CudaDeleter {
  void operator()(void *memory) const { cudaFree(memory); }
};
struct CudaHostDeleter {
  void operator()(void *memory) const { cudaFreeHost(memory); }
};
using DeviceMemory = std::unique_ptr<void, CudaDeleter>;
using PinnedMemory = std::unique_ptr<void, CudaHostDeleter>;
DeviceMemory AllocateOnDevice(size_t byte_count);
PinnedMemory AllocatePinned(size_t byte_count);

enum class ElementType { kInt64, kBfloat16, kFloat32 };

// A tensor in GPU memory that someone else owns.
executorch::extension::TensorPtr
DeviceTensor(const void *data, std::vector<int> sizes, ElementType type);

// The settings.json that export.py wrote for the programs of a folder. Also
// has a CUDA graph start their methods of a fixed shape, for which this comes
// before loading them.
nlohmann::json ConfigurePrograms(const std::filesystem::path &directory);

// The shortest time in milliseconds of a few runs, which a CUDA graph needs
// before it is ready.
double ShortestMilliseconds(const std::function<void()> &run);

void ThrowIfCancelled(const std::atomic<bool> &cancel);

// The programs refuse inputs that are not aligned.
inline constexpr size_t kAlignment = 64;
size_t Aligned(size_t byte_count);
int RoundUp(int value, int step);

template <typename Value>
DeviceMemory OnDevice(const std::vector<Value> &values) {
  DeviceMemory memory = AllocateOnDevice(values.size() * sizeof(Value));
  CopyToDevice(memory.get(), values.data(), values.size() * sizeof(Value));
  WaitForDevice();
  return memory;
}

class Program {
public:
  // Loads name.pte from the folder of this system in directory and its weights
  // from directory/name.ptd.
  Program(const std::filesystem::path &directory, const std::string &name);

  void LoadMethod(const std::string &method);

  // Starts a method and returns its first output, which is complete after
  // WaitForDevice and which the next call of the method overwrites.
  executorch::aten::Tensor
  Run(const std::string &method,
      const std::vector<executorch::extension::TensorPtr> &inputs);

private:
  // One for each method; programs do not have memory for what they return.
  std::vector<DeviceMemory> outputs_;
  executorch::extension::Module module_;
};

} // namespace omni_executorch
