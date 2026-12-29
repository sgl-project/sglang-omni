# SPDX-License-Identifier: Apache-2.0
# Speech recognition servers for Voxt on NVIDIA GPUs, from programs exported for ExecuTorch: the servers of ../src with this folder's transcribers in place of the MLX ones.
cmake_minimum_required(VERSION 3.28)
# note (XXXXRT): before project(), which sets Debug for MSVC if there is no type.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "")
endif()
# Ship native exchange kernels so a driver need not JIT a newer toolkit's PTX.
set(CMAKE_CUDA_ARCHITECTURES all-major)
project(sglang_omni_executorch LANGUAGES C CXX CUDA)
set(CMAKE_CUDA_STANDARD 17)
# The servers explicitly link the same CUDA runtime as the wheel.
set(CMAKE_CUDA_RUNTIME_LIBRARY None)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
  set(OMNI_WARNINGS /W3)
  set(OMNI_NO_FP_CONTRACT /fp:precise)
  # note (XXXXRT): the programs need AVX2 anyway, and these loops are only fast if the compiler vectorizes them.
  set(OMNI_FAST_LOOPS "/arch:AVX2;/fp:fast")
  set(OMNI_ANY_CPU_LOOPS "/fp:fast")
  set(OMNI_PLATFORM_LIBS icu normaliz ws2_32)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8;/bigobj;/Zc:__cplusplus>")
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
else()
  set(OMNI_WARNINGS -Wall -Wextra)
  set(OMNI_NO_FP_CONTRACT -ffp-contract=off)
  set(OMNI_FAST_LOOPS "-O3;-mavx2;-mfma;-ffast-math")
  set(OMNI_ANY_CPU_LOOPS "-O3;-ffast-math")
  find_package(ICU REQUIRED COMPONENTS uc data)
  set(OMNI_PLATFORM_LIBS ICU::uc ICU::data)
  # note (XXXXRT): glibc takes a thread's thread-local storage from its stack, and the CUDA libraries' does not fit civetweb's default of 100 KB.
  set(CIVETWEB_THREAD_STACK_SIZE 1048576 CACHE STRING "" FORCE)
endif()

find_package(executorch 1.7.0 EXACT REQUIRED)
find_path(CUDART_INCLUDE_DIR cuda_runtime.h HINTS ENV CUDA_PATH PATH_SUFFIXES include REQUIRED)
if(WIN32)
  # note (XXXXRT): ExecuTorch's DLLs have it inside too. The exported programs still import cudart64_13.dll, which build_executorch_windows.ps1 puts beside the servers.
  set(CUDART_NAMES cudart_static)
else()
  set(CUDART_NAMES cudart libcudart.so.13)
endif()
find_library(CUDART_LIBRARY NAMES ${CUDART_NAMES} HINTS ENV CUDA_PATH PATH_SUFFIXES lib lib64 lib/x64 REQUIRED)

set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
include(FetchContent)
include(cuda_backend.cmake)
FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  EXCLUDE_FROM_ALL)
set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_JIT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  pcre2
  GIT_REPOSITORY https://github.com/PCRE2Project/pcre2.git
  GIT_TAG 6ae58beca071f13ccfed31d03b3f479ab520639b # pcre2-10.44
  EXCLUDE_FROM_ALL)
set(CIVETWEB_ENABLE_WEBSOCKETS ON CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_SSL OFF CACHE BOOL "" FORCE)
set(CIVETWEB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_SERVER_EXECUTABLE OFF CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_CXX OFF CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_ASAN OFF CACHE BOOL "" FORCE)
set(CIVETWEB_INSTALL_EXECUTABLE OFF CACHE BOOL "" FORCE)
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
set(BUILD_SHARED_LIBS OFF)
FetchContent_MakeAvailable(nlohmann_json pcre2 civetweb pocketfft)

add_library(omni_executorch STATIC
  ../src/common/asr_service.cpp
  ../src/common/audio_chunks.cpp
  ../src/common/cohere_language.cpp
  ../src/common/draft_options.cpp
  ../src/common/files.cpp
  ../src/common/form.cpp
  ../src/common/gpu_clock.cpp
  ../src/common/http.cpp
  ../src/common/previewed_realtime.cpp
  ../src/common/realtime_connection.cpp
  ../src/common/service.cpp
  ../src/common/swift_port.cpp
  ../src/common/text.cpp
  ../src/common/tokenizer.cpp
  ../src/common/transcription.cpp
  ../src/common/wav.cpp
  ../src/common/worker.cpp
  ../src/silero_vad/speech_segments.cpp
  ../src/silero_vad/timestamps.cpp
  src/engine.cpp
  src/runtime/decoder.cpp
  src/runtime/guesses.cpp
  src/runtime/kv_cache.cpp
  src/runtime/log_mel.cpp
  src/runtime/programs.cpp
  src/runtime/speech_program.cpp
  src/runtime/window_encoder.cpp
  src/runtime/window_store.cpp
  src/silero_vad/silero_vad.cpp)
# note (XXXXRT): this folder's headers come first, so that the servers get its transcribers.
target_include_directories(omni_executorch PUBLIC src ../src "${CUDART_INCLUDE_DIR}")
target_include_directories(omni_executorch SYSTEM PUBLIC ${EXECUTORCH_INCLUDE_DIRS} "${OMNI_ET_HEADERS}")
target_link_libraries(omni_executorch PUBLIC
  executorch::runtime executorch::extension_cuda
  "${CUDART_LIBRARY}" nlohmann_json::nlohmann_json pcre2-8-static civetweb-c-library
  ${OMNI_PLATFORM_LIBS})
target_compile_options(omni_executorch PRIVATE ${OMNI_WARNINGS})
set_source_files_properties(src/runtime/log_mel.cpp PROPERTIES
  INCLUDE_DIRECTORIES "${pocketfft_SOURCE_DIR}"
  COMPILE_OPTIONS "${OMNI_FAST_LOOPS}")

# note (XXXXRT): Voxt also runs Silero here for the models that need no AVX2.
set_source_files_properties(src/silero_vad/silero_vad.cpp PROPERTIES
  COMPILE_OPTIONS "${OMNI_ANY_CPU_LOOPS}")
# note (XXXXRT): as in ../CMakeLists.txt, so that both engines cut recordings at the same places.
set_source_files_properties(
  ../src/cohere/cohere_transcriber.cpp
  ../src/common/swift_port.cpp
  ../src/moss/moss_text.cpp
  ../src/nemotron/nemotron_transcriber.cpp
  ../src/parakeet/parakeet_transcriber.cpp
  ../src/sensevoice/sensevoice_transcriber.cpp
  ../src/silero_vad/speech_segments.cpp
  ../src/whisper/whisper_transcriber.cpp
  PROPERTIES COMPILE_OPTIONS "${OMNI_NO_FP_CONTRACT}")

add_executable(cohere_transcribe_server
  ../src/cohere/cohere_transcribe_server.cpp
  ../src/cohere/cohere_transcriber.cpp
  src/cohere/cohere_model.cpp)
add_executable(moss_transcribe_diarize_server
  ../src/moss/moss_realtime.cpp
  ../src/moss/moss_text.cpp
  ../src/moss/moss_transcribe_diarize_server.cpp
  src/moss/moss_audio_encoder.cpp
  src/moss/moss_transcriber.cpp)
add_executable(nemotron_asr_server
  ../src/nemotron/nemotron_asr_server.cpp
  ../src/nemotron/nemotron_realtime.cpp
  ../src/nemotron/nemotron_transcriber.cpp
  src/nemotron/nemotron_decoder.cpp
  src/nemotron/nemotron_model.cpp)
add_executable(parakeet_server
  ../src/parakeet/parakeet_server.cpp
  ../src/parakeet/parakeet_transcriber.cpp
  src/parakeet/parakeet_model.cpp)
add_executable(qwen3_asr_server
  ../src/qwen3_asr/qwen3_asr_service.cpp
  ../src/qwen3_asr/qwen3_asr_text.cpp
  ../src/qwen3_asr/qwen3_audio.cpp
  ../src/qwen3_asr/realtime.cpp
  ../src/silero_vad/vad_service.cpp
  src/qwen3_asr/qwen3_asr_transcriber.cpp
  src/qwen3_asr_server.cpp)
add_executable(sensevoice_server
  ../src/sensevoice/sensevoice_server.cpp
  ../src/sensevoice/sensevoice_transcriber.cpp
  src/sensevoice/sensevoice_model.cpp)
add_executable(whisper_server
  ../src/whisper/whisper_server.cpp
  ../src/whisper/whisper_transcriber.cpp
  src/whisper/whisper_decoder.cpp)

set(OMNI_SERVERS cohere_transcribe_server moss_transcribe_diarize_server
  nemotron_asr_server parakeet_server qwen3_asr_server sensevoice_server
  whisper_server)
foreach(server ${OMNI_SERVERS})
  target_link_libraries(${server} PRIVATE omni_executorch)
  if(server STREQUAL "qwen3_asr_server" OR server STREQUAL "moss_transcribe_diarize_server")
    target_link_libraries(${server} PRIVATE omni_cuda_backend)
  else()
    target_link_libraries(${server} PRIVATE executorch::backend_cuda)
  endif()
  target_compile_options(${server} PRIVATE ${OMNI_WARNINGS})
  if(WIN32)
    target_sources(${server} PRIVATE windows/utf8.manifest)
  endif()
endforeach()

add_executable(kv_cache_test EXCLUDE_FROM_ALL tests/kv_cache_test.cpp)
target_link_libraries(kv_cache_test PRIVATE omni_executorch omni_cuda_backend)

# note (XXXXRT): Voxt is only released for Windows among the systems with these servers, so on Linux they run from the build folder.
if(WIN32)
  install(TARGETS ${OMNI_SERVERS} RUNTIME DESTINATION .)
  install(FILES $<TARGET_RUNTIME_DLLS:whisper_server> ${EXECUTORCH_RUNTIME_DLLS_EXTRA} DESTINATION .)
endif()
