// SPDX-License-Identifier: Apache-2.0
#include "runtime/kv_cache.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <executorch/backends/aoti/slim/c10/core/ScalarType.h>

#include "runtime/programs.h"

namespace omni_executorch {
namespace {

// The wheel's CUDA runtime resolves the driver's VMM entry points. This
// also lets a Windows server start without a driver for the packaging probe.
template <typename Function> Function DriverFunction(const char *name) {
  void *address = nullptr;
  CheckCuda(cudaGetDriverEntryPointByVersion(name, &address, CUDA_VERSION,
                                             cudaEnableDefault));
  if (!address) {
    throw std::runtime_error(std::string("CUDA driver does not provide ") +
                             name);
  }
  return reinterpret_cast<Function>(address);
}

struct VirtualMemory {
  decltype(&cuMemGetAllocationGranularity) granularity =
      DriverFunction<decltype(granularity)>("cuMemGetAllocationGranularity");
  decltype(&cuMemAddressReserve) reserve =
      DriverFunction<decltype(reserve)>("cuMemAddressReserve");
  decltype(&cuMemAddressFree) free_address =
      DriverFunction<decltype(free_address)>("cuMemAddressFree");
  decltype(&cuMemCreate) create =
      DriverFunction<decltype(create)>("cuMemCreate");
  decltype(&cuMemRelease) release =
      DriverFunction<decltype(release)>("cuMemRelease");
  decltype(&cuMemMap) map = DriverFunction<decltype(map)>("cuMemMap");
  decltype(&cuMemUnmap) unmap = DriverFunction<decltype(unmap)>("cuMemUnmap");
  decltype(&cuMemSetAccess) set_access =
      DriverFunction<decltype(set_access)>("cuMemSetAccess");
  decltype(&cuGetErrorString) error_string =
      DriverFunction<decltype(error_string)>("cuGetErrorString");
};

const VirtualMemory &Memory() {
  static const VirtualMemory functions;
  return functions;
}

void CheckDriver(CUresult error) {
  if (error != CUDA_SUCCESS) {
    const char *detail = nullptr;
    Memory().error_string(error, &detail);
    throw std::runtime_error(detail ? detail
                                    : "CUDA virtual memory operation failed");
  }
}

} // namespace

KvCache::~KvCache() {
  if (!base_) {
    return;
  }
  cudaStreamSynchronize(cudaStreamPerThread);
  for (int group = 0; group <= kGroups; ++group) {
    if (mapping_[group] >= 0) {
      Memory().unmap(base_ + group * kBlockBytes,
                     group == kGroups ? kTailBytes : kBlockBytes);
    }
  }
  for (const auto handle : handles_) {
    if (handle) {
      Memory().release(handle);
    }
  }
  Memory().free_address(base_, kTotalBytes);
}

void KvCache::Map(int group, int block) {
  if (mapping_[group] == block) {
    return;
  }
  const CUdeviceptr address = base_ + group * kBlockBytes;
  const size_t bytes = group == kGroups ? kTailBytes : kBlockBytes;
  if (mapping_[group] >= 0) {
    CheckDriver(Memory().unmap(address, bytes));
    mapping_[group] = -1;
  }
  CheckDriver(Memory().map(address, bytes, 0, handles_[block], 0));
  mapping_[group] = block;
}

// Group g starts g * 1024 rows later within each head. Groups sharing a
// block have disjoint live rows at capacities 1024, 3072 and 6144. Only the
// backing changes on growth, so captured graphs keep the same pointers.
void KvCache::Grow(int blocks) {
  WaitForDevice();
  const auto &memory = Memory();
  try {
    for (int block = blocks_; block < blocks; ++block) {
      CheckDriver(
          memory.create(&handles_[block], kBlockBytes, &properties_, 0));
    }
    for (int group = 0; group < kGroups; ++group) {
      Map(group, group % blocks);
    }
    CheckDriver(memory.set_access(base_, kTotalBytes, &access_, 1));
    for (int block = blocks_; block < blocks; ++block) {
      void *address = reinterpret_cast<void *>(base_ + block * kBlockBytes);
      if (blocks_ == 0) {
        CheckCuda(
            cudaMemsetAsync(address, 0, kBlockBytes, cudaStreamPerThread));
      } else {
        CopyOnDevice(
            address,
            reinterpret_cast<void *>(base_ + (block % blocks_) * kBlockBytes),
            kBlockBytes);
      }
    }
    WaitForDevice();
  } catch (...) {
    if (blocks_) {
      WaitForDevice();
      for (int group = 0; group < kGroups; ++group) {
        Map(group, group % blocks_);
      }
      CheckDriver(memory.set_access(base_, kTotalBytes, &access_, 1));
      for (int block = blocks_; block < blocks; ++block) {
        if (handles_[block]) {
          memory.release(handles_[block]);
          handles_[block] = 0;
        }
      }
    }
    throw;
  }
  blocks_ = blocks;
}

executorch::backends::cuda::ExternalStorages KvCache::Allocate() {
  int device;
  CheckCuda(cudaGetDevice(&device));
  properties_.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  properties_.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
  access_.location = properties_.location;
  access_.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  size_t granularity;
  const auto &memory = Memory();
  CheckDriver(memory.granularity(&granularity, &properties_,
                                 CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  if (kTailBytes % granularity != 0) {
    throw std::runtime_error("Unsupported CUDA KV allocation granularity");
  }
  mapping_.fill(-1);
  CheckDriver(memory.reserve(&base_, kTotalBytes, granularity, 0, 0));
  CheckDriver(memory.create(&handles_[kGroups], kTailBytes, &properties_, 0));
  Map(kGroups, kGroups);
  Grow(1);
  CheckCuda(
      cudaMemsetAsync(reinterpret_cast<void *>(base_ + kGroups * kBlockBytes),
                      0, kTailBytes, cudaStreamPerThread));
  WaitForDevice();

  namespace backend = executorch::backends::cuda;
  using executorch::backends::aoti::slim::c10::ScalarType;
  backend::ExternalStorages buffers;
  for (int layer = 0; layer < kDecoderLayers + kDraftLayers; ++layer) {
    const bool draft = layer >= kDecoderLayers;
    const std::string prefix =
        (draft ? "draft.layers." : "decoder.layers.") +
        std::to_string(draft ? layer - kDecoderLayers : layer) +
        ".self_attn.cache.";
    for (const char *name : {"keys", "values"}) {
      const size_t tensor = buffers.size();
      const size_t group = tensor / (kTensors / kGroups);
      const auto address =
          base_ + tensor * kTensorBytes + group * kRowsPerGroup * kRowBytes;
      buffers.emplace(
          prefix + name,
          backend::ExternalStorage{
              reinterpret_cast<void *>(address),
              device,
              static_cast<int32_t>(ScalarType::BFloat16),
              kTensorBytes,
              {1, kHeads, kRows, kHeadSize},
              {kHeads * kRows * kHeadSize, kRows * kHeadSize, kHeadSize, 1}});
    }
  }

  return buffers;
}

void KvCache::Reserve(int rows, int spare_rows) {
  const int previous = Capacity();
  if (rows > kRows) {
    throw std::runtime_error("Decoder KV capacity exceeded");
  } else if (rows > previous) {
    Grow(rows <= kRows / 2 ? kGroups / 2 : kGroups);
    ExchangeRows(spare_rows, previous);
  }
}

void KvCache::Exchange(int filled_rows) {
  // Each pair must be exchanged only once, even if one side fills the pool.
  ExchangeRows(std::min(filled_rows, Capacity() / 2), 0);
}

void KvCache::ReleaseAfterFinal() {
  if (blocks_ <= 1) {
    return;
  }
  WaitForDevice();
  for (int group = 1; group < kGroups; ++group) {
    Map(group, 0);
  }
  CheckDriver(Memory().set_access(base_, kTotalBytes, &access_, 1));
  for (int block = 1; block < blocks_; ++block) {
    CheckDriver(Memory().release(handles_[block]));
    handles_[block] = 0;
  }
  blocks_ = 1;
  CheckCuda(cudaMemsetAsync(reinterpret_cast<void *>(base_), 0, kBlockBytes,
                            cudaStreamPerThread));
  WaitForDevice();
}

} // namespace omni_executorch
