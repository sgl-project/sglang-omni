# SPDX-License-Identifier: Apache-2.0
# Only the CUDA delegate needs the external storage API. Keep the wheel's
# runtime, stream helpers and AOTI shims that the exported programs load.
find_package(Git REQUIRED)
set(OMNI_ET_HEADERS "${CMAKE_CURRENT_BINARY_DIR}/et")
set(OMNI_ET_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/executorch-patches/external-storage.patch")
FetchContent_Declare(
  omni_et
  URL https://codeload.github.com/pytorch/executorch/tar.gz/4cf3601e4004596aa520e0e4d48de8c2d84a5208
  URL_HASH SHA256=03b286826f71841321c246a5b17cc0b69118149a0f78c14c5f3509d64d22e0ed
  SOURCE_DIR "${OMNI_ET_HEADERS}/executorch"
  SOURCE_SUBDIR backends/cuda/runtime
  # A build under the source tree must not let git apply use the parent
  # repository, where it silently skips patches outside the current prefix.
  PATCH_COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${OMNI_ET_HEADERS}"
                "${GIT_EXECUTABLE}" apply "${OMNI_ET_PATCH}")
FetchContent_MakeAvailable(omni_et)

set(OMNI_CUDA_RUNTIME "${omni_et_SOURCE_DIR}/backends/cuda/runtime")
# Link the registration object directly, and never link two CUDA delegates
# into one server. The loader and the decoder share a thread-local binding.
add_library(omni_cuda_backend OBJECT
  "${OMNI_CUDA_RUNTIME}/cuda_backend.cpp"
  "${OMNI_CUDA_RUNTIME}/cuda_mutable_state.cpp"
  "${OMNI_CUDA_RUNTIME}/cuda_weight_cache.cpp"
  "${OMNI_CUDA_RUNTIME}/platform/platform.cpp"
  "${omni_et_SOURCE_DIR}/backends/aoti/temp_library.cpp"
  src/runtime/exchange.cu)
target_include_directories(omni_cuda_backend PRIVATE "${CUDART_INCLUDE_DIR}")
target_include_directories(omni_cuda_backend SYSTEM PRIVATE ${EXECUTORCH_INCLUDE_DIRS} "${OMNI_ET_HEADERS}")
target_compile_definitions(omni_cuda_backend PRIVATE CUDA_AVAILABLE=1)
target_link_libraries(omni_cuda_backend PUBLIC
  executorch::runtime executorch::extension_cuda "${CUDART_LIBRARY}" ${CMAKE_DL_LIBS})
if(WIN32)
  target_sources(omni_cuda_backend PRIVATE "${omni_et_SOURCE_DIR}/backends/aoti/slim/cuda/guard.cpp")
  target_link_libraries(omni_cuda_backend PUBLIC executorch::_aoti_cuda_shims)
else()
  target_link_libraries(omni_cuda_backend PUBLIC "${EXECUTORCH_RUNTIME_LIBRARY_DIR}/../backends/cuda/libaoti_cuda_shims.so")
endif()
