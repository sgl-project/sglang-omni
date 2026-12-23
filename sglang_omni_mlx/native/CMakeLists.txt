# SPDX-License-Identifier: Apache-2.0
# Native MLX runtime for Voxt (Qwen3-ASR, Silero VAD): one binary, no Python.
cmake_minimum_required(VERSION 3.24)
project(sglang_omni_mlx_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
  # Note (Jiaxin Deng): MSVC does not contract a*b+c under /fp:precise, and
  # its normalization and mark tables come from the ICU Windows ships.
  set(OMNI_WARNINGS /W3)
  set(OMNI_NO_FP_CONTRACT /fp:precise)
  set(OMNI_PLATFORM_LIBS icu normaliz ws2_32)
  add_compile_options(/utf-8 /bigobj /Zc:__cplusplus)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
else()
  set(OMNI_WARNINGS -Wall -Wextra)
  set(OMNI_NO_FP_CONTRACT -ffp-contract=off)
  if(APPLE)
    set(OMNI_PLATFORM_LIBS "-framework CoreFoundation")
  else()
    find_package(ICU REQUIRED COMPONENTS uc)
    set(OMNI_PLATFORM_LIBS ICU::uc)
    # Note (XXXXRT666): MLX needs the GPU driver's libcuda.so.1, which a build
    # machine without an NVIDIA driver does not have.
    add_link_options(-Wl,--allow-shlib-undefined)
  endif()
endif()
if(APPLE)
  set(OMNI_LOADER_PATH "@loader_path")
else()
  set(OMNI_LOADER_PATH "$ORIGIN")
endif()

# Note (XXXXRT666): the version of the MLX commit scripts/build_runtime.sh pins;
# MLX's version does not tell commits of its main branch apart.
set(SGLANG_OMNI_MLX_VERSION 0.32.5)
option(SGLANG_OMNI_MLX_ALLOW_NEWER "Allow MLX versions newer than pinned 0.32.5" OFF)
if(NOT MLX_DIR OR NOT EXISTS "${MLX_DIR}/MLXConfig.cmake")
  message(FATAL_ERROR "Set MLX_DIR to <MLX ${SGLANG_OMNI_MLX_VERSION} install>/share/cmake/MLX: scripts/build_runtime.sh builds it")
endif()
if(SGLANG_OMNI_MLX_ALLOW_NEWER)
  find_package(MLX ${SGLANG_OMNI_MLX_VERSION} CONFIG REQUIRED PATHS "${MLX_DIR}" NO_DEFAULT_PATH)
else()
  find_package(MLX ${SGLANG_OMNI_MLX_VERSION} EXACT CONFIG REQUIRED PATHS "${MLX_DIR}" NO_DEFAULT_PATH)
endif()

# Note (Jiaxin Deng): civetweb and PCRE2 still declare pre-3.5 minimums.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
include(FetchContent)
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
if(NOT WIN32 AND NOT APPLE)
  # Note (XXXXRT666): glibc takes a thread's thread-local storage from its
  # stack, and the CUDA libraries' does not fit civetweb's default of 100 KB:
  # its threads fail to start and the server reports that it cannot listen.
  set(CIVETWEB_THREAD_STACK_SIZE 1048576 CACHE STRING "" FORCE)
endif()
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
# The released AuK checkpoints describe themselves in config.yaml.
set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_FORMAT_SOURCE OFF CACHE BOOL "" FORCE)
set(YAML_CPP_INSTALL OFF CACHE BOOL "" FORCE)
set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  yaml_cpp
  GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
  GIT_TAG f7320141120f720aecc4c32be25586e7da9eb978 # 0.8.0
  EXCLUDE_FROM_ALL)
set(BUILD_SHARED_LIBS OFF)
FetchContent_MakeAvailable(nlohmann_json pcre2 civetweb yaml_cpp)

add_library(common STATIC
  src/common/audio.cpp
  src/common/audio_chunks.cpp
  src/common/campplus.cpp
  src/common/campplus_weights.cpp
  src/common/chunk_decoder.cpp
  src/common/cohere_language.cpp
  src/common/dflash_draft.cpp
  src/common/fastconformer.cpp
  src/common/form.cpp
  src/common/gpu_clock.cpp
  src/common/kaldi_fbank.cpp
  src/common/kv_cache.cpp
  src/common/layers.cpp
  src/common/nemo_features.cpp
  src/common/npz.cpp
  src/common/previewed_realtime.cpp
  src/common/qwen3_decoder.cpp
  src/common/realtime_connection.cpp
  src/common/reference_audio.cpp
  src/common/repetition_penalty.cpp
  src/common/sampling.cpp
  src/common/sanm_encoder.cpp
  src/common/text.cpp
  src/common/tokenizer.cpp
  src/common/transcription.cpp
  src/common/whisper_encoder.cpp
  src/common/worker.cpp)
if(NOT APPLE)
  # Note (Jiaxin Deng): only the TTS and AuK runtimes read this macOS-only file.
  get_target_property(common_sources common SOURCES)
  list(REMOVE_ITEM common_sources src/common/reference_audio.cpp)
  set_target_properties(common PROPERTIES SOURCES "${common_sources}")
endif()
target_include_directories(common PUBLIC src)
target_link_libraries(common PUBLIC mlx nlohmann_json::nlohmann_json pcre2-8-static
  ${OMNI_PLATFORM_LIBS} PRIVATE yaml-cpp::yaml-cpp)
target_compile_options(common PUBLIC ${MLX_CXX_FLAGS} PRIVATE ${OMNI_WARNINGS})
# Note (Jiaxin Deng): npz keeps the no-fused-multiply-add rounding it was built
# with as part of whisper_asr, and reference_audio as part of cosyvoice3.
set_source_files_properties(src/common/npz.cpp src/common/reference_audio.cpp
  PROPERTIES COMPILE_OPTIONS ${OMNI_NO_FP_CONTRACT})
# Note (XXXXRT666): campplus keeps the rounding it was built with as part of
# cosyvoice3.
set_source_files_properties(src/common/campplus.cpp
  PROPERTIES COMPILE_OPTIONS ${OMNI_NO_FP_CONTRACT})
# Note (wilsonzheng0327): the Kaldi mel filters and the Hamming window keep the
# rounding they had in campplus and sensevoice_asr.
set_source_files_properties(src/common/kaldi_fbank.cpp
  PROPERTIES COMPILE_OPTIONS ${OMNI_NO_FP_CONTRACT})
# Note (XXXXRT666): the relative position table keeps the rounding it had in
# parakeet_asr and nemotron_asr.
set_source_files_properties(src/common/fastconformer.cpp
  PROPERTIES COMPILE_OPTIONS ${OMNI_NO_FP_CONTRACT})

add_library(qwen3_asr STATIC
  src/qwen3_asr/qwen3_audio.cpp
  src/qwen3_asr/qwen3_asr_model.cpp
  src/qwen3_asr/qwen3_asr_transcriber.cpp
  src/qwen3_asr/realtime.cpp)
target_link_libraries(qwen3_asr PUBLIC common)
target_compile_options(qwen3_asr PRIVATE ${OMNI_WARNINGS})

add_library(silero_vad STATIC src/silero_vad/silero_vad.cpp src/silero_vad/speech_segments.cpp)
# Note (Jiaxin Deng): speech_segments keeps the no-fused-multiply-add rounding
# it was built with as part of cohere_asr.
set_source_files_properties(src/silero_vad/speech_segments.cpp PROPERTIES COMPILE_OPTIONS ${OMNI_NO_FP_CONTRACT})
target_include_directories(silero_vad PUBLIC src)
target_link_libraries(silero_vad PUBLIC common)
target_compile_options(silero_vad PUBLIC ${MLX_CXX_FLAGS} PRIVATE ${OMNI_WARNINGS})

add_library(sortformer STATIC
  src/sortformer/sortformer.cpp
  src/sortformer/sortformer_checkpoint.cpp
  src/sortformer/sortformer_state.cpp)
target_include_directories(sortformer PUBLIC src)
target_link_libraries(sortformer PUBLIC common)
target_compile_options(sortformer PUBLIC ${MLX_CXX_FLAGS} PRIVATE ${OMNI_WARNINGS})

add_library(omni_service STATIC src/common/service.cpp src/common/http.cpp)
target_link_libraries(omni_service PUBLIC common civetweb-c-library)
target_compile_options(omni_service PRIVATE ${OMNI_WARNINGS})

add_library(asr_service STATIC src/common/asr_service.cpp)
target_link_libraries(asr_service PUBLIC omni_service)
target_compile_options(asr_service PRIVATE ${OMNI_WARNINGS})

# The /v1/audio/speech API the TTS servers share.
add_library(speech_service STATIC src/common/speech_service.cpp)
target_link_libraries(speech_service PUBLIC asr_service)
target_compile_options(speech_service PRIVATE ${OMNI_WARNINGS})

add_executable(qwen3_asr_server src/qwen3_asr/qwen3_asr_server.cpp src/silero_vad/vad_service.cpp
  src/sortformer/sortformer_service.cpp)
target_link_libraries(qwen3_asr_server PRIVATE qwen3_asr asr_service silero_vad sortformer)

add_executable(qwen3_asr_auto_language_test EXCLUDE_FROM_ALL
  ci/qwen3_asr_auto_language_test.cpp)
target_link_libraries(qwen3_asr_auto_language_test PRIVATE qwen3_asr omni_service)
target_compile_options(qwen3_asr_auto_language_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(qwen3_asr_auto_language_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

add_executable(silero_vad_probe tools/silero_vad_probe.cpp)
target_link_libraries(silero_vad_probe PRIVATE silero_vad)

add_executable(sortformer_probe tools/sortformer_probe.cpp)
target_link_libraries(sortformer_probe PRIVATE sortformer)

add_executable(qwen3_asr_transcribe tools/qwen3_asr_transcribe.cpp)
target_link_libraries(qwen3_asr_transcribe PRIVATE qwen3_asr)

set_target_properties(qwen3_asr_server qwen3_asr_transcribe silero_vad_probe
  sortformer_probe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")

# Note (Jiaxin Deng): binaries sit next to libmlx.dylib and mlx.metallib,
# which MLX loads from beside its library.
install(TARGETS qwen3_asr_server qwen3_asr_transcribe silero_vad_probe
  sortformer_probe RUNTIME DESTINATION bin)
# Note (Jiaxin Deng): libmlx.dylib loads sibling dylibs (libjaccl) via @rpath.
file(GLOB MLX_RUNTIME_FILES "${MLX_LIBRARY_DIRS}/*.dylib" "${MLX_LIBRARY_DIRS}/*.so" "${MLX_LIBRARY_DIRS}/mlx.metallib"
  "${MLX_LIBRARY_DIRS}/../*.dll" "${MLX_LIBRARY_DIRS}/../bin/*.dll")
foreach(runtime_file ${MLX_RUNTIME_FILES})
  file(REAL_PATH "${runtime_file}" resolved_file)
  install(FILES "${resolved_file}" DESTINATION bin)
endforeach()

# Note (Jiaxin Deng): MLX's CUDA JIT reads its kernel headers from include/ beside
# mlx.dll and, elsewhere, from include/ beside the library's directory.
if(NOT WIN32 AND NOT APPLE)
  install(DIRECTORY "${MLX_LIBRARY_DIRS}/../include/" DESTINATION include)
elseif(WIN32)
  install(DIRECTORY "${MLX_LIBRARY_DIRS}/../include/" DESTINATION bin/include)
endif()

if(APPLE)
# Haru: full-duplex spoken dialogue on /v1/realtime (a Qwen3.5 backbone, the
# VibeVoice codec and a MeanFlow head), and the tool its golden runs.
add_library(haru STATIC
  src/haru/haru_config.cpp
  src/haru/haru_model.cpp
  src/haru/haru_codec.cpp
  src/haru/haru_head.cpp
  src/haru/haru_session.cpp
  src/haru/haru_audio.cpp
  src/haru/haru_realtime.cpp)
target_link_libraries(haru PUBLIC omni_service)
target_compile_options(haru PRIVATE ${OMNI_WARNINGS})
add_executable(haru_server src/haru/haru_server.cpp)
target_link_libraries(haru_server PRIVATE haru asr_service)
add_executable(haru_session_probe tools/haru_session_probe.cpp)
target_link_libraries(haru_session_probe PRIVATE haru)
set_target_properties(haru_server haru_session_probe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS haru_server haru_session_probe RUNTIME DESTINATION bin)
endif()

# Note (khazic): Whisper: whisper_server, with qwen3_asr_server's API without realtime, and
# its parity tool. Both reuse the WAV decoder, form parser and byte-level
# tokenizer above.
add_library(swift_port STATIC src/common/swift_port.cpp)
target_include_directories(swift_port PUBLIC src)
target_link_libraries(swift_port PUBLIC mlx)
add_library(whisper_asr STATIC src/whisper/whisper_model.cpp src/whisper/whisper_transcriber.cpp)
target_link_libraries(whisper_asr PUBLIC common swift_port)
# Note (khazic): CPU float math rounds each operation, as Swift does: no fused multiply-add.
target_compile_options(swift_port PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
target_compile_options(whisper_asr PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(whisper_server src/whisper/whisper_server.cpp)
target_link_libraries(whisper_server PRIVATE whisper_asr asr_service)
add_executable(whisper_transcribe tools/whisper_transcribe.cpp)
target_link_libraries(whisper_transcribe PRIVATE whisper_asr)
set_target_properties(whisper_server whisper_transcribe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS whisper_server whisper_transcribe RUNTIME DESTINATION bin)

# Note (khazic): Cohere Transcribe: cohere_transcribe_server, with qwen3_asr_server's API
# without realtime, and its parity tool; Silero VAD cuts long audio at speech.
add_library(cohere_asr STATIC src/cohere/cohere_model.cpp src/cohere/cohere_transcriber.cpp)
target_link_libraries(cohere_asr PUBLIC common swift_port silero_vad)
# Note (khazic): CPU float math rounds each operation, as Swift does: no fused multiply-add.
target_compile_options(cohere_asr PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(cohere_transcribe_server src/cohere/cohere_transcribe_server.cpp)
target_link_libraries(cohere_transcribe_server PRIVATE cohere_asr asr_service)
add_executable(cohere_transcribe tools/cohere_transcribe.cpp)
target_link_libraries(cohere_transcribe PRIVATE cohere_asr)
set_target_properties(cohere_transcribe_server cohere_transcribe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS cohere_transcribe_server cohere_transcribe RUNTIME DESTINATION bin)
# Cohere Transcribe 2: cohere2_transcribe_server, with the transcription API and
# a realtime API of refreshed segments, and its parity tool.
add_library(cohere2_asr STATIC src/cohere2/cohere2_model.cpp src/cohere2/cohere2_transcriber.cpp
  src/cohere2/cohere2_realtime.cpp)
target_link_libraries(cohere2_asr PUBLIC common)
target_compile_options(cohere2_asr PRIVATE ${OMNI_WARNINGS})
add_executable(cohere2_transcribe_server src/cohere2/cohere2_transcribe_server.cpp)
target_link_libraries(cohere2_transcribe_server PRIVATE cohere2_asr asr_service)
add_executable(cohere2_transcribe tools/cohere2_transcribe.cpp)
target_link_libraries(cohere2_transcribe PRIVATE cohere2_asr)
set_target_properties(cohere2_transcribe_server cohere2_transcribe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS cohere2_transcribe_server cohere2_transcribe RUNTIME DESTINATION bin)
# Note (Dayuxiaoshui): MOSS-Transcribe-Diarize on Qwen3-ASR's decoder, WAV and
# form handling, with its own server and parity tool.
add_library(moss_asr STATIC src/moss/moss_model.cpp src/moss/moss_transcriber.cpp src/moss/moss_realtime.cpp)
target_link_libraries(moss_asr PUBLIC common)
target_compile_options(moss_asr PRIVATE ${OMNI_WARNINGS})
# Note (Dayuxiaoshui): a long recording's cut is the minimum of energy sums,
# which fused multiply-adds would round differently from Voxt's Swift.
set_source_files_properties(src/moss/moss_transcriber.cpp PROPERTIES COMPILE_OPTIONS ${OMNI_NO_FP_CONTRACT})
add_executable(moss_transcribe_diarize_server src/moss/moss_transcribe_diarize_server.cpp)
target_link_libraries(moss_transcribe_diarize_server PRIVATE moss_asr asr_service)
add_executable(moss_transcribe tools/moss_transcribe.cpp)
target_link_libraries(moss_transcribe PRIVATE moss_asr)
add_executable(moss_model_test EXCLUDE_FROM_ALL tests/moss_model_test.cpp)
target_link_libraries(moss_model_test PRIVATE moss_asr)
target_compile_options(moss_model_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(moss_transcribe_diarize_server moss_transcribe moss_model_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS moss_transcribe_diarize_server moss_transcribe RUNTIME DESTINATION bin)
# Note (Jiaxin Deng): the voiceprint encoder checks its pipes with POSIX isatty.
if(NOT WIN32)
  add_executable(meeting_voice_encoder tools/meeting_voice_encoder.cpp)
  target_link_libraries(meeting_voice_encoder PRIVATE common)
  set_target_properties(meeting_voice_encoder PROPERTIES
    BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
    INSTALL_RPATH "${OMNI_LOADER_PATH}")
  install(TARGETS meeting_voice_encoder RUNTIME DESTINATION bin)
endif()
# Note (Dayuxiaoshui): Nemotron 3.5 ASR streaming on Sortformer's NeMo front end
# and Qwen3-ASR's checkpoint loading, with its own server and parity tool.
add_library(nemotron_asr STATIC src/nemotron/nemotron_model.cpp src/nemotron/nemotron_transcriber.cpp
  src/nemotron/nemotron_realtime.cpp)
target_link_libraries(nemotron_asr PUBLIC common swift_port)
# Note (Dayuxiaoshui): the positional table is float math that must round as
# Swift's does, so no fused multiply-add.
target_compile_options(nemotron_asr PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(nemotron_asr_server src/nemotron/nemotron_asr_server.cpp)
target_link_libraries(nemotron_asr_server PRIVATE nemotron_asr asr_service)
add_executable(nemotron_transcribe tools/nemotron_transcribe.cpp)
target_link_libraries(nemotron_transcribe PRIVATE nemotron_asr)
set_target_properties(nemotron_asr_server nemotron_transcribe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS nemotron_asr_server nemotron_transcribe RUNTIME DESTINATION bin)

# Note (Dayuxiaoshui): Parakeet TDT: parakeet_server, with qwen3_asr_server's API without
# realtime, and its parity tool; the front end is Sortformer's NeMo log-mel.
add_library(parakeet_asr STATIC src/parakeet/parakeet_model.cpp src/parakeet/parakeet_transcriber.cpp)
target_link_libraries(parakeet_asr PUBLIC common swift_port)
target_compile_options(parakeet_asr PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(parakeet_server src/parakeet/parakeet_server.cpp)
target_link_libraries(parakeet_server PRIVATE parakeet_asr asr_service)
add_executable(parakeet_transcribe tools/parakeet_transcribe.cpp)
target_link_libraries(parakeet_transcribe PRIVATE parakeet_asr)
set_target_properties(parakeet_server parakeet_transcribe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS parakeet_server parakeet_transcribe RUNTIME DESTINATION bin)

# Note (Dayuxiaoshui): SenseVoice Small: sensevoice_server, with qwen3_asr_server's API
# without realtime, and its parity tool; Silero VAD cuts long audio at speech.
add_library(sensevoice_asr STATIC src/sensevoice/sensevoice_model.cpp src/sensevoice/sensevoice_transcriber.cpp)
target_link_libraries(sensevoice_asr PUBLIC common swift_port silero_vad)
target_compile_options(sensevoice_asr PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(sensevoice_server src/sensevoice/sensevoice_server.cpp)
target_link_libraries(sensevoice_server PRIVATE sensevoice_asr asr_service)
add_executable(sensevoice_transcribe tools/sensevoice_transcribe.cpp)
target_link_libraries(sensevoice_transcribe PRIVATE sensevoice_asr)
set_target_properties(sensevoice_server sensevoice_transcribe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS sensevoice_server sensevoice_transcribe RUNTIME DESTINATION bin)

# Tests without a checkpoint of the speech recognition runtimes.
add_executable(audio_chunk_test EXCLUDE_FROM_ALL tests/audio_chunk_test.cpp)
target_link_libraries(audio_chunk_test PRIVATE common)
target_compile_options(audio_chunk_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(audio_chunk_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

add_executable(dflash_draft_test EXCLUDE_FROM_ALL tests/dflash_draft_test.cpp)
target_link_libraries(dflash_draft_test PRIVATE common)
target_compile_options(dflash_draft_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(dflash_draft_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

add_executable(qwen3_decoder_test EXCLUDE_FROM_ALL tests/qwen3_decoder_test.cpp)
target_link_libraries(qwen3_decoder_test PRIVATE common)
target_compile_options(qwen3_decoder_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(qwen3_decoder_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

add_executable(tokenizer_preference_test EXCLUDE_FROM_ALL tests/tokenizer_preference_test.cpp)
target_link_libraries(tokenizer_preference_test PRIVATE common)
target_compile_options(tokenizer_preference_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(tokenizer_preference_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

# MOSS realtime scheduling (first-preview gate, preview preemption) and its
# timing lines; no checkpoint, run by mac-ci's native job.
add_executable(moss_realtime_test EXCLUDE_FROM_ALL tests/moss_realtime_test.cpp)
target_link_libraries(moss_realtime_test PRIVATE moss_asr)
target_compile_options(moss_realtime_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(moss_realtime_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

# Note (Jiaxin Deng): Windows and Linux (MLX CUDA backend) build the speech
# recognition runtimes only.
if(NOT APPLE)
  return()
endif()

# Note (AzizbekMuminoff): ARK-ASR: arkasr_server, with qwen3_asr_server's API
# without realtime, and its parity tool; the decoder is the shared Qwen3
# decoder run as Qwen2, and the front end is the shared Whisper log-mel.
add_library(arkasr STATIC src/arkasr/arkasr_model.cpp src/arkasr/arkasr_transcriber.cpp)
target_link_libraries(arkasr PUBLIC common)
target_compile_options(arkasr PRIVATE ${OMNI_WARNINGS})
add_executable(arkasr_server src/arkasr/arkasr_server.cpp)
target_link_libraries(arkasr_server PRIVATE arkasr asr_service)
add_executable(arkasr_transcribe tools/arkasr_transcribe.cpp)
target_link_libraries(arkasr_transcribe PRIVATE arkasr)
set_target_properties(arkasr_server arkasr_transcribe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS arkasr_server arkasr_transcribe RUNTIME DESTINATION bin)

# Note (wilsonzheng0327): Fun-ASR-Nano: funasr_server, with qwen3_asr_server's
# API without realtime, and its parity tool; the encoder is SenseVoice's
# shared SAN-M encoder and the decoder the shared Qwen3 decoder.
add_library(funasr_asr STATIC src/funasr/funasr_model.cpp src/funasr/funasr_transcriber.cpp)
target_link_libraries(funasr_asr PUBLIC common)
target_compile_options(funasr_asr PRIVATE ${OMNI_WARNINGS})
add_executable(funasr_server src/funasr/funasr_server.cpp)
target_link_libraries(funasr_server PRIVATE funasr_asr asr_service)
add_executable(funasr_transcribe tools/funasr_transcribe.cpp)
target_link_libraries(funasr_transcribe PRIVATE funasr_asr)
set_target_properties(funasr_server funasr_transcribe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS funasr_server funasr_transcribe RUNTIME DESTINATION bin)

# AuK's reference front end uses the same SoX resampler revision as python-soxr.
FetchContent_Declare(
  soxr
  URL https://codeload.github.com/chirlu/soxr/tar.gz/a66f3eeeeb62a32403ff143b756eed92b1ec6b62
  URL_HASH SHA256=d72cf79f82b4bc56d853c8e166bef994f0bbf9a1ca90ae6f81a3847081f48b96
  SOURCE_SUBDIR no_automatic_build)
FetchContent_MakeAvailable(soxr)
list(APPEND CMAKE_MODULE_PATH "${soxr_SOURCE_DIR}/cmake/Modules")
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WITH_OPENMP OFF CACHE BOOL "" FORCE)
set(WITH_LSR_BINDINGS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS ON)
add_subdirectory("${soxr_SOURCE_DIR}" "${soxr_BINARY_DIR}" EXCLUDE_FROM_ALL)
set(BUILD_SHARED_LIBS OFF)
set_target_properties(soxr PROPERTIES INSTALL_NAME_DIR "@rpath")

add_library(audio_resample STATIC src/common/audio_resample.cpp)
target_include_directories(audio_resample PUBLIC src PRIVATE "${soxr_SOURCE_DIR}/src")
target_link_libraries(audio_resample PUBLIC soxr)
target_compile_options(audio_resample PRIVATE ${OMNI_WARNINGS})

add_library(auk_model STATIC src/auk/auk_conditioner.cpp src/auk/auk_conditioner_audio.cpp
  src/auk/auk_dit.cpp src/auk/auk_dit_checkpoint.cpp src/auk/auk_vae.cpp src/auk/auk_model.cpp)
target_link_libraries(auk_model PUBLIC common audio_resample)
target_compile_options(auk_model PRIVATE ${OMNI_WARNINGS})
add_executable(auk_server src/auk/auk_server.cpp src/auk/auk_request.cpp)
target_link_libraries(auk_server PRIVATE auk_model speech_service)
add_executable(auk_synthesize tools/auk_synthesize.cpp)
target_link_libraries(auk_synthesize PRIVATE auk_model)
set_target_properties(auk_server auk_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS auk_server auk_synthesize RUNTIME DESTINATION bin)
install(TARGETS soxr LIBRARY DESTINATION bin)
install(FILES "${soxr_SOURCE_DIR}/LICENCE" DESTINATION share/licenses/soxr)
install(FILES licenses/qwen-research.txt licenses/NOTICE DESTINATION share/licenses/auk)
install(FILES ../../sglang_omni/models/auk/LICENSE DESTINATION share/licenses/auk
  RENAME auk.txt)
install(FILES ../../LICENSE DESTINATION share/licenses/auk RENAME Apache-2.0.txt)

# Ming-Omni-TTS 16.8B-A3B: ming_tts_server, with the CUDA server's
# /v1/audio/speech API.
add_library(ming_tts STATIC src/ming_tts/ming_tts_model.cpp src/ming_tts/ming_tts_acoustic.cpp
  src/ming_tts/ming_tts_audio.cpp src/ming_tts/ming_tts_generator.cpp
  src/ming_tts/ming_tts_reference.cpp)
target_link_libraries(ming_tts PUBLIC common)
target_compile_options(ming_tts PRIVATE ${OMNI_WARNINGS})
# Its request parsing, which stub_server shares.
add_library(ming_tts_request STATIC src/ming_tts/ming_tts_request.cpp)
target_link_libraries(ming_tts_request PUBLIC speech_service)
target_compile_options(ming_tts_request PRIVATE ${OMNI_WARNINGS})
add_executable(ming_tts_server src/ming_tts/ming_tts_server.cpp)
target_link_libraries(ming_tts_server PRIVATE ming_tts ming_tts_request)
target_compile_options(ming_tts_server PRIVATE ${OMNI_WARNINGS})
set_target_properties(ming_tts_server PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS ming_tts_server RUNTIME DESTINATION bin)

# Note (Minyi Tang): Voxtral 4B TTS: voxtral_tts_server, with the CUDA server's
# /v1/audio/speech API, and its parity tool; the text decoder reuses Qwen3's.
add_library(voxtral_tts STATIC src/voxtral_tts/voxtral_tts_tokenizer.cpp
  src/voxtral_tts/voxtral_tts_codec.cpp src/voxtral_tts/voxtral_tts_model.cpp)
target_link_libraries(voxtral_tts PUBLIC common)
target_compile_options(voxtral_tts PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(voxtral_tts_server src/voxtral_tts/voxtral_tts_server.cpp)
target_link_libraries(voxtral_tts_server PRIVATE voxtral_tts speech_service)
target_compile_options(voxtral_tts_server PRIVATE ${OMNI_WARNINGS})
add_executable(voxtral_tts_synthesize tools/voxtral_tts_synthesize.cpp)
target_link_libraries(voxtral_tts_synthesize PRIVATE voxtral_tts)
set_target_properties(voxtral_tts_server voxtral_tts_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS voxtral_tts_server voxtral_tts_synthesize RUNTIME DESTINATION bin)

add_library(music3 STATIC src/music3/music3_model.cpp src/music3/music3_ar.cpp
  src/music3/music3_acoustic.cpp src/music3/music3_audio.cpp src/music3/music3_request.cpp)
target_link_libraries(music3 PUBLIC common)
target_compile_options(music3 PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(music3_server src/music3/music3_server.cpp src/music3/music3_service.cpp)
target_link_libraries(music3_server PRIVATE music3 omni_service)
add_executable(music3_synthesize tools/music3_synthesize.cpp)
target_link_libraries(music3_synthesize PRIVATE music3)
set_target_properties(music3_server music3_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS music3_server music3_synthesize RUNTIME DESTINATION bin)

# Note (Jiaxin Deng): Qwen3-TTS CustomVoice: qwen3_tts_server, with the CUDA
# server's /v1/audio/speech API, and its parity tool; the talker and code
# predictor reuse Qwen3's decoder.
add_library(qwen3_tts STATIC src/qwen3_tts/qwen3_tts_codec.cpp src/qwen3_tts/qwen3_tts_model.cpp)
target_link_libraries(qwen3_tts PUBLIC common)
target_compile_options(qwen3_tts PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(qwen3_tts_server src/qwen3_tts/qwen3_tts_server.cpp)
target_link_libraries(qwen3_tts_server PRIVATE qwen3_tts speech_service)
target_compile_options(qwen3_tts_server PRIVATE ${OMNI_WARNINGS})
add_executable(qwen3_tts_synthesize tools/qwen3_tts_synthesize.cpp)
target_link_libraries(qwen3_tts_synthesize PRIVATE qwen3_tts)
set_target_properties(qwen3_tts_server qwen3_tts_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS qwen3_tts_server qwen3_tts_synthesize RUNTIME DESTINATION bin)

# Note (Jiaxin Deng): Fun-CosyVoice3 0.5B: cosyvoice3_server, with the CUDA
# server's /v1/audio/speech API, and its parity tool; the Qwen2 decoder reuses
# Qwen3's, and the WAV and PCM writers are shared in common/audio.
add_library(cosyvoice3 STATIC src/cosyvoice3/cosyvoice3_vocoder.cpp
  src/cosyvoice3/cosyvoice3_audio.cpp
  src/cosyvoice3/cosyvoice3_speech_tokenizer.cpp
  src/cosyvoice3/cosyvoice3_dspark.cpp
  src/cosyvoice3/cosyvoice3_model.cpp)
target_link_libraries(cosyvoice3 PUBLIC common)
target_compile_options(cosyvoice3 PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(cosyvoice3_server src/cosyvoice3/cosyvoice3_server.cpp)
target_link_libraries(cosyvoice3_server PRIVATE cosyvoice3 speech_service)
target_compile_options(cosyvoice3_server PRIVATE ${OMNI_WARNINGS})
add_executable(cosyvoice3_synthesize tools/cosyvoice3_synthesize.cpp)
target_link_libraries(cosyvoice3_synthesize PRIVATE cosyvoice3)
set_target_properties(cosyvoice3_server cosyvoice3_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS cosyvoice3_server cosyvoice3_synthesize RUNTIME DESTINATION bin)

# Fish Audio's DAC codec, which Drama 3 and S2-Pro share.
add_library(fish_dac STATIC src/fish_dac/fish_dac.cpp src/fish_dac/fish_dac_stream.cpp)
target_link_libraries(fish_dac PUBLIC common)
target_compile_options(fish_dac PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})

# Note (Yitong Li): Fish Audio Drama 3: fishaudio_drama3_server, with the CUDA
# server's /v1/audio/speech API, and its parity tool; attention layers keep
# Qwen3's KV cache.
add_library(fishaudio_drama3 STATIC
  src/fishaudio_drama3/fishaudio_drama3_text.cpp
  src/fishaudio_drama3/fishaudio_drama3_prompt.cpp
  src/fishaudio_drama3/fishaudio_drama3_experts.cpp
  src/fishaudio_drama3/fishaudio_drama3_model.cpp
  src/fishaudio_drama3/fishaudio_drama3_backbone.cpp
  src/fishaudio_drama3/fishaudio_drama3_tower.cpp
  src/fishaudio_drama3/fishaudio_drama3_generation.cpp)
target_link_libraries(fishaudio_drama3 PUBLIC common fish_dac)
target_compile_options(fishaudio_drama3 PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(fishaudio_drama3_experts_test EXCLUDE_FROM_ALL
  ci/fishaudio_drama3_experts_test.cpp)
target_link_libraries(fishaudio_drama3_experts_test PRIVATE fishaudio_drama3)

add_executable(fishaudio_drama3_server src/fishaudio_drama3/fishaudio_drama3_server.cpp)
target_link_libraries(fishaudio_drama3_server PRIVATE fishaudio_drama3 speech_service)
target_compile_options(fishaudio_drama3_server PRIVATE ${OMNI_WARNINGS})
add_executable(fishaudio_drama3_synthesize tools/fishaudio_drama3_synthesize.cpp)
target_link_libraries(fishaudio_drama3_synthesize PRIVATE fishaudio_drama3)
set_target_properties(fishaudio_drama3_server fishaudio_drama3_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS fishaudio_drama3_server fishaudio_drama3_synthesize RUNTIME DESTINATION bin)

add_library(ming3_audio STATIC src/ming3_audio/ming3_audio_model.cpp
  src/ming3_audio/ming3_audio_attention.cpp
  src/ming3_audio/ming3_audio_mtp.cpp)
target_link_libraries(ming3_audio PUBLIC common)
target_compile_options(ming3_audio PRIVATE ${OMNI_WARNINGS})
add_library(ming3_audio_service STATIC src/ming3_audio/ming3_audio_service.cpp)
target_link_libraries(ming3_audio_service PUBLIC omni_service)
target_compile_options(ming3_audio_service PRIVATE ${OMNI_WARNINGS})
add_executable(ming3_audio_chat tools/ming3_audio_chat.cpp)
target_link_libraries(ming3_audio_chat PRIVATE ming3_audio)
add_executable(ming3_audio_server src/ming3_audio/ming3_audio_server.cpp)
target_link_libraries(ming3_audio_server PRIVATE ming3_audio ming3_audio_service)
set_target_properties(ming3_audio_chat ming3_audio_server PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS ming3_audio_chat ming3_audio_server RUNTIME DESTINATION bin)

install(FILES licenses/music3-MIT.txt licenses/fishaudio_drama3-MIT.txt
  DESTINATION licenses)

# Optional local codec fixture; requires a checkpoint and saved codes.
add_executable(fishaudio_drama3_codec_test EXCLUDE_FROM_ALL
  ci/fishaudio_drama3_codec_test.cpp)
target_link_libraries(fishaudio_drama3_codec_test PRIVATE fish_dac)

# Note (Jiaxin Deng): Fish S2-Pro: fish_s2_pro_server, with the CUDA server's
# /v1/audio/speech API and reference-audio voice cloning, and its parity tool.
add_library(fish_s2_pro STATIC src/fish_s2_pro/fish_s2_pro_stream.cpp
  src/fish_s2_pro/fish_s2_pro_model.cpp)
target_link_libraries(fish_s2_pro PUBLIC common fish_dac)
target_compile_options(fish_s2_pro PRIVATE ${OMNI_WARNINGS} ${OMNI_NO_FP_CONTRACT})
add_executable(fish_s2_pro_server src/fish_s2_pro/fish_s2_pro_server.cpp)
target_link_libraries(fish_s2_pro_server PRIVATE fish_s2_pro speech_service)
target_compile_options(fish_s2_pro_server PRIVATE ${OMNI_WARNINGS})
add_executable(fish_s2_pro_synthesize tools/fish_s2_pro_synthesize.cpp)
target_link_libraries(fish_s2_pro_synthesize PRIVATE fish_s2_pro)
set_target_properties(fish_s2_pro_server fish_s2_pro_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS fish_s2_pro_server fish_s2_pro_synthesize RUNTIME DESTINATION bin)

# GPT-SoVITS v2Pro, v2ProPlus, v5dev and v5turbo: gpt_sovits_server, with the
# CUDA server's /v1/audio/speech API, and its parity tool. The text frontend
# (Chinese and English grapheme to phoneme, G2PW, BERT) is its own library.
add_library(gpt_sovits_text STATIC
  src/gpt_sovits/gpt_sovits_symbols.cpp
  src/gpt_sovits/gpt_sovits_segmenter.cpp
  src/gpt_sovits/gpt_sovits_pinyin.cpp
  src/gpt_sovits/gpt_sovits_bert.cpp
  src/gpt_sovits/gpt_sovits_g2pw.cpp
  src/gpt_sovits/gpt_sovits_chinese_normalization.cpp
  src/gpt_sovits/gpt_sovits_tone_sandhi.cpp
  src/gpt_sovits/gpt_sovits_chinese.cpp
  src/gpt_sovits/gpt_sovits_english_normalization.cpp
  src/gpt_sovits/gpt_sovits_english.cpp
  src/gpt_sovits/gpt_sovits_text.cpp)
target_link_libraries(gpt_sovits_text PUBLIC common PRIVATE OpenCC::OpenCC)
target_compile_options(gpt_sovits_text PRIVATE ${OMNI_WARNINGS})
add_library(gpt_sovits STATIC
  src/gpt_sovits/gpt_sovits_checkpoint.cpp
  src/gpt_sovits/gpt_sovits_reference.cpp
  src/gpt_sovits/gpt_sovits_speaker.cpp
  src/gpt_sovits/gpt_sovits_semantic.cpp
  src/gpt_sovits/gpt_sovits_spectral_convolution.cpp
  src/gpt_sovits/gpt_sovits_modules.cpp
  src/gpt_sovits/gpt_sovits_vits.cpp
  src/gpt_sovits/gpt_sovits_dit.cpp
  src/gpt_sovits/gpt_sovits_v5.cpp
  src/gpt_sovits/gpt_sovits_model.cpp)
target_link_libraries(gpt_sovits PUBLIC gpt_sovits_text)
target_compile_options(gpt_sovits PRIVATE ${OMNI_WARNINGS})
# Its request parsing, which stub_server shares.
add_library(gpt_sovits_request STATIC src/gpt_sovits/gpt_sovits_request.cpp)
target_link_libraries(gpt_sovits_request PUBLIC gpt_sovits speech_service)
target_compile_options(gpt_sovits_request PRIVATE ${OMNI_WARNINGS})
add_executable(gpt_sovits_server src/gpt_sovits/gpt_sovits_server.cpp)
target_link_libraries(gpt_sovits_server PRIVATE gpt_sovits_request)
target_compile_options(gpt_sovits_server PRIVATE ${OMNI_WARNINGS})
add_executable(gpt_sovits_synthesize tools/gpt_sovits_synthesize.cpp)
target_link_libraries(gpt_sovits_synthesize PRIVATE gpt_sovits)
target_compile_options(gpt_sovits_synthesize PRIVATE ${OMNI_WARNINGS})
set_target_properties(gpt_sovits_server gpt_sovits_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS gpt_sovits_server gpt_sovits_synthesize RUNTIME DESTINATION bin)
# The dictionaries the Chinese frontend reads: those of jieba_fast and pypinyin
# as text, and the files OpenCC's converters load.
FetchContent_Declare(
  jieba_fast
  URL https://files.pythonhosted.org/packages/87/6f/9c22f7b0ecc043f8e7d324e30767fdc9ce8d3cf5fd66e60823dd2b84432e/jieba_fast-0.53.tar.gz
  URL_HASH SHA256=e92089d52faa91d51b6a7c1e6e4c4c85064a0e36f6a29257af2254b9e558ddd0)
FetchContent_Declare(
  pypinyin
  URL https://files.pythonhosted.org/packages/b9/7b/4cabc76fcc21c3c7d5c671d8783984d30ac9d3bb387c4ba784fca3cdfa3a/pypinyin-0.55.0-py2.py3-none-any.whl
  URL_HASH SHA256=d53b1e8ad2cdb815fb2cb604ed3123372f5a28c6f447571244aca36fc62a286f)
FetchContent_Declare(
  opencc
  URL https://github.com/BYVoid/OpenCC/releases/download/ver.1.4.2/opencc-1.4.2-opencc-src.tar.xz
  URL_HASH SHA256=a1862de88b38bb825ce73b4852be4159668b83a1a0821249c749769df79b5018
  EXCLUDE_FROM_ALL)
# Note (XXXXRT666): the first Python on PATH, where build_runtime.sh puts its own,
# not a macOS framework's or an active Conda environment's. OpenCC's build runs
# it too.
set(Python3_FIND_FRAMEWORK LAST)
set(Python3_FIND_VIRTUALENV STANDARD)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
FetchContent_MakeAvailable(jieba_fast pypinyin opencc)
set(GPT_SOVITS_TEXT_DATA_DIR "${CMAKE_CURRENT_BINARY_DIR}/gpt_sovits_text_data")
set(OPENCC_CONVERTER_FILES
  "${opencc_SOURCE_DIR}/data/config/t2s.json"
  "${opencc_SOURCE_DIR}/data/config/s2tw.json")
foreach(dictionary CJK_Compatibility_Ideographs TSPhrases TSCharactersExt TSCharacters
    STPhrases STPhrases_GeneratedFromRegionalPhrases STCharacters TWVariantsPhrases TWVariants)
  list(APPEND OPENCC_CONVERTER_FILES "${opencc_BINARY_DIR}/data/${dictionary}.ocd2")
endforeach()
# Note (XXXXRT666): another version of a package is extracted under the same
# path, so a file of each is what tells the dictionaries are out of date.
add_custom_command(
  OUTPUT "${GPT_SOVITS_TEXT_DATA_DIR}.stamp"
  COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gpt_sovits_text_data.py"
    --jieba "${jieba_fast_SOURCE_DIR}/jieba_fast" --pypinyin "${pypinyin_SOURCE_DIR}/pypinyin"
    --output "${GPT_SOVITS_TEXT_DATA_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${GPT_SOVITS_TEXT_DATA_DIR}/opencc"
  COMMAND "${CMAKE_COMMAND}" -E copy ${OPENCC_CONVERTER_FILES} "${GPT_SOVITS_TEXT_DATA_DIR}/opencc"
  COMMAND "${CMAKE_COMMAND}" -E touch "${GPT_SOVITS_TEXT_DATA_DIR}.stamp"
  DEPENDS scripts/gpt_sovits_text_data.py
    "${jieba_fast_SOURCE_DIR}/jieba_fast/dict.txt"
    "${pypinyin_SOURCE_DIR}/pypinyin/pinyin_dict.json"
    "${pypinyin_SOURCE_DIR}/pypinyin/phrases_dict.json"
    Dictionaries ${OPENCC_CONVERTER_FILES}
  VERBATIM)
add_custom_target(gpt_sovits_text_data ALL DEPENDS "${GPT_SOVITS_TEXT_DATA_DIR}.stamp")
install(DIRECTORY "${GPT_SOVITS_TEXT_DATA_DIR}" DESTINATION bin)
install(FILES licenses/NOTICE DESTINATION share/licenses/gpt_sovits)
install(FILES "${pypinyin_SOURCE_DIR}/pypinyin-0.55.0.dist-info/licenses/LICENSE.txt"
  DESTINATION share/licenses/gpt_sovits RENAME pypinyin-MIT.txt)
install(FILES "${opencc_SOURCE_DIR}/deps/marisa-0.3.1/COPYING.md"
  DESTINATION share/licenses/gpt_sovits RENAME marisa-trie-BSD.md)
install(FILES "${opencc_SOURCE_DIR}/deps/darts-clone-0.32h/COPYING.md"
  DESTINATION share/licenses/gpt_sovits RENAME darts-clone-BSD.md)
install(FILES ../../LICENSE DESTINATION share/licenses/gpt_sovits RENAME Apache-2.0.txt)

# AmphionLive-1.0: native 80 ms full-duplex spoken dialogue on /v1/realtime
# (Nemotron-3.5-ASR-0.6B perception, Qwen3.5 9B hybrid / Qwen3 1.7B-4B Thinker,
# pluggable Qwen3-TTS 0.6B / HTTP / none Talker).
find_package(CURL REQUIRED)
add_library(amphionlive STATIC
  src/amphionlive/amphionlive_config.cpp
  src/amphionlive/amphionlive_perception.cpp
  src/amphionlive/amphionlive_heads.cpp
  src/amphionlive/amphionlive_kernels.cpp
  src/amphionlive/amphionlive_thinker.cpp
  src/amphionlive/amphionlive_session.cpp
  src/amphionlive/amphionlive_talker.cpp
  src/amphionlive/amphionlive_realtime.cpp)
target_link_libraries(amphionlive PUBLIC omni_service silero_vad qwen3_tts CURL::libcurl)
target_compile_options(amphionlive PRIVATE -Wall -Wextra)
add_executable(amphionlive_server src/amphionlive/amphionlive_server.cpp)
target_link_libraries(amphionlive_server PRIVATE amphionlive asr_service)
target_compile_options(amphionlive_server PRIVATE -Wall -Wextra)
add_executable(amphionlive_probe tools/amphionlive_probe.cpp)
target_link_libraries(amphionlive_probe PRIVATE amphionlive)
target_compile_options(amphionlive_probe PRIVATE -Wall -Wextra)
set_target_properties(amphionlive_server amphionlive_probe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};@loader_path"
  INSTALL_RPATH "@loader_path")
install(TARGETS amphionlive_server amphionlive_probe RUNTIME DESTINATION bin)

# The protocol tests' stand-in server (tests/stub_server.cpp); built only on
# request and never installed.
add_executable(stub_server EXCLUDE_FROM_ALL tests/stub_server.cpp)
target_link_libraries(stub_server PRIVATE speech_service ming3_audio_service
  ming_tts_request gpt_sovits_request)
target_compile_options(stub_server PRIVATE ${OMNI_WARNINGS})
set_target_properties(stub_server PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

# The GPT-SoVITS text frontend up to its models; no checkpoint, its argument is
# gpt_sovits_text_data, run by mac-ci's native job.
add_executable(gpt_sovits_text_test EXCLUDE_FROM_ALL tests/gpt_sovits_text_test.cpp)
target_link_libraries(gpt_sovits_text_test PRIVATE gpt_sovits_text)
target_compile_options(gpt_sovits_text_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(gpt_sovits_text_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")
add_dependencies(gpt_sovits_text_test gpt_sovits_text_data)

add_executable(gpt_sovits_generator_test EXCLUDE_FROM_ALL tests/gpt_sovits_generator_test.cpp)
target_link_libraries(gpt_sovits_generator_test PRIVATE gpt_sovits)
target_compile_options(gpt_sovits_generator_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(gpt_sovits_generator_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

add_executable(cohere2_realtime_test EXCLUDE_FROM_ALL tests/cohere2_realtime_test.cpp)
target_link_libraries(cohere2_realtime_test PRIVATE cohere2_asr)
target_compile_options(cohere2_realtime_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(cohere2_realtime_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

# The reference cache the voice-cloning models share; no checkpoint, run by
# mac-ci's native job.
add_executable(reference_cache_test EXCLUDE_FROM_ALL tests/reference_cache_test.cpp)
target_link_libraries(reference_cache_test PRIVATE common)
target_compile_options(reference_cache_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(reference_cache_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

add_executable(cosyvoice3_dspark_test EXCLUDE_FROM_ALL tests/cosyvoice3_dspark_test.cpp)
target_link_libraries(cosyvoice3_dspark_test PRIVATE cosyvoice3)
target_compile_options(cosyvoice3_dspark_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(cosyvoice3_dspark_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

# Compares NEXTN with plain decoding on a small checkpoint
# (tests/test_ming3_mtp.py); built only on request and never installed.
add_executable(ming3_mtp_probe EXCLUDE_FROM_ALL tests/ming3_mtp_probe.cpp)
target_link_libraries(ming3_mtp_probe PRIVATE ming3_audio)
target_compile_options(ming3_mtp_probe PRIVATE ${OMNI_WARNINGS})
set_target_properties(ming3_mtp_probe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

# Checks ARK-ASR's request budget, windowing and DFlash draft on small
# checkpoints (tests/test_arkasr_probe.py); built only on request and never installed.
add_executable(arkasr_probe EXCLUDE_FROM_ALL tests/arkasr_probe.cpp)
target_link_libraries(arkasr_probe PRIVATE arkasr)
target_compile_options(arkasr_probe PRIVATE ${OMNI_WARNINGS})
set_target_properties(arkasr_probe PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

# FireRedTTS3 acoustic components, model, CLI, and /v1/audio/speech server on
# shared Qwen3 sliding-window attention.
add_library(firered_tts3 STATIC
  src/firered_tts3/firered_tts3_redae.cpp
  src/firered_tts3/firered_tts3_dit.cpp
  src/firered_tts3/firered_tts3_model.cpp)
target_link_libraries(firered_tts3 PUBLIC common)
target_compile_options(firered_tts3 PRIVATE ${OMNI_WARNINGS})

add_executable(firered_tts3_server src/firered_tts3/firered_tts3_server.cpp)
target_link_libraries(firered_tts3_server PRIVATE firered_tts3 speech_service)
target_compile_options(firered_tts3_server PRIVATE ${OMNI_WARNINGS})

add_executable(firered_tts3_synthesize tools/firered_tts3_synthesize.cpp)
target_link_libraries(firered_tts3_synthesize PRIVATE firered_tts3)
target_compile_options(firered_tts3_synthesize PRIVATE ${OMNI_WARNINGS})

set_target_properties(firered_tts3_server firered_tts3_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}"
  INSTALL_RPATH "${OMNI_LOADER_PATH}")
install(TARGETS firered_tts3_server firered_tts3_synthesize
  RUNTIME DESTINATION bin)

add_executable(firered_tts3_redae_test EXCLUDE_FROM_ALL
  tests/firered_tts3_redae_test.cpp)
target_link_libraries(firered_tts3_redae_test PRIVATE firered_tts3)
target_compile_options(firered_tts3_redae_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(firered_tts3_redae_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

add_executable(firered_tts3_dit_test EXCLUDE_FROM_ALL
  tests/firered_tts3_dit_test.cpp)
target_link_libraries(firered_tts3_dit_test PRIVATE firered_tts3)
target_compile_options(firered_tts3_dit_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(firered_tts3_dit_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

add_executable(firered_tts3_model_test EXCLUDE_FROM_ALL
  tests/firered_tts3_model_test.cpp)
target_link_libraries(firered_tts3_model_test PRIVATE firered_tts3)
target_compile_options(firered_tts3_model_test PRIVATE ${OMNI_WARNINGS})
set_target_properties(firered_tts3_model_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")

# AmphionLive XML tool-call parser and custom Metal kernel parity tests;
# checkpoint-free, built only on request and run by mac-ci's native job.
add_executable(amphionlive_test EXCLUDE_FROM_ALL tests/amphionlive_test.cpp)
target_link_libraries(amphionlive_test PRIVATE amphionlive)
target_compile_options(amphionlive_test PRIVATE -Wall -Wextra)
set_target_properties(amphionlive_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};${OMNI_LOADER_PATH}")
