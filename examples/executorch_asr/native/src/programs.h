// SPDX-License-Identifier: Apache-2.0
// ExecuTorch programs whose inputs and outputs stay on the GPU.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

namespace executorch_asr {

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

enum class ElementType { kInt64, kBfloat16 };

// A tensor in GPU memory that someone else owns.
executorch::extension::TensorPtr
DeviceTensor(const void *data, std::vector<int> sizes, ElementType type);

// Which methods a CUDA graph starts; for all programs loaded afterwards.
void ConfigureCudaBackend(const std::vector<std::string> &graph_methods);

class Program {
public:
  // Loads folder/name.pte and its weights in folder/name.ptd.
  Program(const std::filesystem::path &folder, const std::string &name);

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

} // namespace executorch_asr
