# Voxt Pure-CPU Speech Runtime (`cpu_asr_server`)

Low-footprint, zero-Python HTTP/SSE runtime for pure-CPU speech recognition and Silero VAD (`x86_64` AVX2 on Windows/Linux and `arm64` NEON + Apple Accelerate on macOS).

## What is inside

- `src/cpu_asr_server.cpp`: supervised loopback HTTP/SSE server implementing Voxt's Omni runtime protocol (`--supervised`, `/health`, `/v1/models`, `/v1/vad/speech_timestamps`, `/v1/audio/transcriptions`).
- `include/zipformer_ort.hpp`: direct ONNX Runtime C API runner (`DirectZipformerEngine`) for Zipformer RNN-T (`X-ASR`) with native C++ Kaldi Fbank, BPE detokenization, bigram-cached decoder, and SIMD-quantized joiner.
- `include/xasr_ops.hpp`: `com.sglang` ONNX Runtime CustomOps (`Swoosh`, `SwooshFast`, `ZipformerConvCore`, `RelPosAttnSoftmax`, `ConvNeXt2dOut`) with AVX2 and NEON/Accelerate kernels.
- `include/kaldi_fbank.hpp`: 80-bin Povey Kaldi Fbank (`vDSP_fft_zrip` on macOS, portable DFT fallback elsewhere).
- `include/http_utils.hpp`: cross-platform loopback socket server, multipart reader, and WAV PCM/float32 decoder with anti-aliased resampling to 16 kHz.
- `include/postprocess.hpp`: chunk overlap merge, stutter-loop guard, and opt-in ITN (`--itn`; disabled by default so upstream LLM cleanup handles raw dictation cleanly).
- `tools/fuse_xasr_encoder.py`: offline ONNX graph rewriter fusing Zipformer encoder subgraphs into `com.sglang` ops (`encoder_v2_fast.int8.onnx`).

## Build and test

From `Voxt/`:

```sh
scripts/build-cpu-asr.sh                # macOS arm64 or Linux x86_64
```

Or on Windows PowerShell (Visual Studio / MSVC `/O2 /arch:AVX2`):

```pwsh
./scripts/build-cpu-asr.ps1
```

Both scripts build into `build/cpu-asr/`, run `ctest --output-on-failure`, and stage `bin/cpu_asr_server` plus shared libraries (`sherpa-onnx`, `onnxruntime`) into `resources/<os>-<arch>/omni/` (or `--out DIR`).
