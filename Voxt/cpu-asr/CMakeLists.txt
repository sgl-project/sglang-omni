cmake_minimum_required(VERSION 3.16)
project(voxt_cpu_asr LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(VOXT_CPU_ASR_BUILD_SERVER "Build cpu_asr_server (requires SHERPA_ONNX_ROOT)" ON)
set(ONNXRUNTIME_INCLUDE_DIR "" CACHE PATH "Optional directory containing onnxruntime_c_api.h")

set(_ort_commit "8c0cf34e2054e4163d2058c3cdeffe7a5c353da3")
set(_ort_raw_base "https://raw.githubusercontent.com/microsoft/onnxruntime/${_ort_commit}/include/onnxruntime/core/session")

function(_resolve_ort_headers out_var)
  set(_candidates)
  if(ONNXRUNTIME_INCLUDE_DIR)
    list(APPEND _candidates "${ONNXRUNTIME_INCLUDE_DIR}")
  endif()
  if(DEFINED SHERPA_ONNX_ROOT AND SHERPA_ONNX_ROOT)
    list(APPEND _candidates
      "${SHERPA_ONNX_ROOT}/include"
      "${SHERPA_ONNX_ROOT}/include/onnxruntime")
  endif()
  foreach(_dir IN LISTS _candidates)
    if(EXISTS "${_dir}/onnxruntime_c_api.h" AND EXISTS "${_dir}/onnxruntime_error_code.h")
      set(${out_var} "${_dir}" PARENT_SCOPE)
      return()
    endif()
  endforeach()

  set(_cache "${CMAKE_CURRENT_BINARY_DIR}/ort-include")
  file(MAKE_DIRECTORY "${_cache}")
  set(_headers
    "onnxruntime_c_api.h|b9c1c2cd55a83aabc66f0f1558c06659ae21b4062a791c74915056daa9280989"
    "onnxruntime_ep_c_api.h|7ca769301114baeb8cb7e0aed901b44a0b3726079fd908daada68fb47bd33bb2"
    "onnxruntime_error_code.h|5ce3b054e798eced8d14f5b86e98692fd33470463f96194ce0700a2d53dd8721")
  foreach(_spec IN LISTS _headers)
    string(REPLACE "|" ";" _parts "${_spec}")
    list(GET _parts 0 _name)
    list(GET _parts 1 _sha)
    set(_dst "${_cache}/${_name}")
    if(NOT EXISTS "${_dst}")
      message(STATUS "Downloading ONNX Runtime header ${_name}...")
      file(DOWNLOAD
        "${_ort_raw_base}/${_name}"
        "${_dst}"
        EXPECTED_HASH "SHA256=${_sha}"
        TLS_VERIFY ON
        STATUS _dl_status)
      list(GET _dl_status 0 _dl_code)
      if(NOT _dl_code EQUAL 0)
        file(REMOVE "${_dst}")
        message(FATAL_ERROR "Failed to fetch ${_name}: ${_dl_status}. Pass -DONNXRUNTIME_INCLUDE_DIR=... for offline builds.")
      endif()
    endif()
  endforeach()
  set(${out_var} "${_cache}" PARENT_SCOPE)
endfunction()

_resolve_ort_headers(VOXT_ORT_INCLUDE_DIR)

if(VOXT_CPU_ASR_BUILD_SERVER)
  if(NOT DEFINED SHERPA_ONNX_ROOT OR NOT SHERPA_ONNX_ROOT)
    message(FATAL_ERROR "Pass -DSHERPA_ONNX_ROOT=/path/to/sherpa-onnx-shared (or -DVOXT_CPU_ASR_BUILD_SERVER=OFF for tests only)")
  endif()

  find_library(SHERPA_C_API_LIB
    NAMES sherpa-onnx-c-api
    PATHS "${SHERPA_ONNX_ROOT}"
    PATH_SUFFIXES lib bin
    NO_DEFAULT_PATH
    REQUIRED)

  find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    PATHS "${SHERPA_ONNX_ROOT}"
    PATH_SUFFIXES lib bin
    NO_DEFAULT_PATH)

  add_executable(cpu_asr_server src/cpu_asr_server.cpp)
  target_include_directories(cpu_asr_server PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${VOXT_ORT_INCLUDE_DIR}"
    "${SHERPA_ONNX_ROOT}/include")
  target_link_libraries(cpu_asr_server PRIVATE "${SHERPA_C_API_LIB}")
  if(ONNXRUNTIME_LIB)
    target_link_libraries(cpu_asr_server PRIVATE "${ONNXRUNTIME_LIB}")
  elseif(NOT WIN32)
    message(FATAL_ERROR "libonnxruntime not found under ${SHERPA_ONNX_ROOT}")
  endif()

  add_executable(voiceprint_encoder src/voiceprint_encoder.cpp)
  target_include_directories(voiceprint_encoder PRIVATE
    "${SHERPA_ONNX_ROOT}/include")
  target_link_libraries(voiceprint_encoder PRIVATE "${SHERPA_C_API_LIB}")
  if(ONNXRUNTIME_LIB)
    target_link_libraries(voiceprint_encoder PRIVATE "${ONNXRUNTIME_LIB}")
  endif()

  if(WIN32)
    target_link_libraries(cpu_asr_server PRIVATE ws2_32 shell32)
    target_compile_options(cpu_asr_server PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/utf-8;/W3;/O2;/arch:AVX2>
      $<$<CXX_COMPILER_ID:GNU,Clang>:-O3;-mavx2;-mfma;-Wall>)
    target_compile_options(voiceprint_encoder PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/utf-8;/W3;/O2>
      $<$<CXX_COMPILER_ID:GNU,Clang>:-O3;-Wall>)
    if(MINGW)
      target_link_options(cpu_asr_server PRIVATE -static-libgcc -static-libstdc++)
      target_link_options(voiceprint_encoder PRIVATE -static-libgcc -static-libstdc++)
    endif()
  elseif(APPLE)
    target_link_libraries(cpu_asr_server PRIVATE pthread "-framework Accelerate")
    target_compile_definitions(cpu_asr_server PRIVATE SGL_USE_ACCELERATE)
    target_compile_options(cpu_asr_server PRIVATE -Wall -Wextra -O3)
    target_link_libraries(voiceprint_encoder PRIVATE pthread)
    target_compile_options(voiceprint_encoder PRIVATE -Wall -Wextra -O3)
    set_target_properties(cpu_asr_server voiceprint_encoder PROPERTIES
      BUILD_RPATH "${SHERPA_ONNX_ROOT}/lib"
      INSTALL_RPATH "@loader_path")
  else()
    target_link_libraries(cpu_asr_server PRIVATE pthread)
    target_compile_options(cpu_asr_server PRIVATE -Wall -Wextra -O3)
    target_link_libraries(voiceprint_encoder PRIVATE pthread)
    target_compile_options(voiceprint_encoder PRIVATE -Wall -Wextra -O3)
    set_target_properties(cpu_asr_server voiceprint_encoder PROPERTIES
      BUILD_RPATH "${SHERPA_ONNX_ROOT}/lib"
      INSTALL_RPATH "$ORIGIN")
  endif()
endif()

enable_testing()

add_executable(test_postprocess tests/test_postprocess.cpp)
target_include_directories(test_postprocess PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME postprocess COMMAND test_postprocess)

add_executable(test_cpu_asr_core tests/test_cpu_asr_core.cpp)
target_include_directories(test_cpu_asr_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${VOXT_ORT_INCLUDE_DIR}")
add_test(NAME cpu_asr_core COMMAND test_cpu_asr_core)

foreach(_test_target test_postprocess test_cpu_asr_core)
  if(WIN32)
    target_compile_options(${_test_target} PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/utf-8;/W3;/O2>
      $<$<CXX_COMPILER_ID:GNU,Clang>:-O2;-Wall;-Wextra>)
    if(MINGW)
      target_link_options(${_test_target} PRIVATE -static-libgcc -static-libstdc++)
    endif()
  elseif(APPLE)
    target_link_libraries(${_test_target} PRIVATE "-framework Accelerate")
    target_compile_definitions(${_test_target} PRIVATE SGL_USE_ACCELERATE)
    target_compile_options(${_test_target} PRIVATE -Wall -Wextra -O2)
  else()
    target_compile_options(${_test_target} PRIVATE -Wall -Wextra -O2)
  endif()
endforeach()
