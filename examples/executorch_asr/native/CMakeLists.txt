# SPDX-License-Identifier: Apache-2.0
# Speech recognition server on the exported ExecuTorch programs, without Python.
cmake_minimum_required(VERSION 3.28)
project(executorch_asr LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(executorch 1.7 REQUIRED)
# note (XXXXRT): FindCUDAToolkit wants nvcc, which neither this server nor the CUDA packages of PyTorch have.
find_path(CUDART_INCLUDE_DIR cuda_runtime.h HINTS ENV CUDA_PATH PATH_SUFFIXES include REQUIRED)
find_library(CUDART_LIBRARY NAMES cudart libcudart.so.13 HINTS ENV CUDA_PATH PATH_SUFFIXES lib lib64 lib/x64 REQUIRED)

set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
include(FetchContent)
FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  EXCLUDE_FROM_ALL)
set(CIVETWEB_ENABLE_SSL OFF CACHE BOOL "" FORCE)
set(CIVETWEB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_SERVER_EXECUTABLE OFF CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_ASAN OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  civetweb
  GIT_REPOSITORY https://github.com/civetweb/civetweb.git
  GIT_TAG d7ba35bbb649209c66e582d5a0244ba988a15159 # v1.16
  EXCLUDE_FROM_ALL)
FetchContent_Declare(
  pocketfft
  GIT_REPOSITORY https://github.com/mreineck/pocketfft.git
  GIT_TAG 2b80f5e8f323e5c5f5aa8f4f579265d9c364728d # branch cpp
  EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(nlohmann_json civetweb pocketfft)

add_executable(executorch_asr_server
  src/log_mel.cpp src/programs.cpp src/recognizer.cpp src/server.cpp src/vocabulary.cpp)
target_include_directories(executorch_asr_server PRIVATE src "${CUDART_INCLUDE_DIR}")
target_link_libraries(executorch_asr_server PRIVATE
  executorch::runtime executorch::backend_cuda executorch::extension_cuda
  "${CUDART_LIBRARY}" nlohmann_json::nlohmann_json civetweb-c-library)

# note (XXXXRT): the programs need AVX2 anyway, and the log-mel loops are only fast if the compiler vectorizes them.
set_source_files_properties(src/log_mel.cpp PROPERTIES INCLUDE_DIRECTORIES "${pocketfft_SOURCE_DIR}")
if(MSVC)
  target_compile_options(executorch_asr_server PRIVATE /W3 /utf-8)
  target_compile_definitions(executorch_asr_server PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  set_source_files_properties(src/log_mel.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:fast")
else()
  target_compile_options(executorch_asr_server PRIVATE -Wall -Wextra)
  set_source_files_properties(src/log_mel.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-ffast-math")
endif()
