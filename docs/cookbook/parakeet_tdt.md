# Parakeet TDT

Serve Transformers-format Parakeet TDT checkpoints, including `nvidia/parakeet-tdt-0.6b-v3`, on a CUDA GPU through `/v1/audio/transcriptions`.

## Start the server

Follow [Installation](../get_started/installation.md), then run:

```bash
sgl-omni serve --model-path nvidia/parakeet-tdt-0.6b-v3 --port 8000
```

The single ASR stage uses the public Transformers implementation in float32, with up to eight requests per batch and a two-millisecond batching window. Configure these with `--asr.factory.dtype`, `--asr.factory.max_batch_size`, and `--asr.factory.max_batch_wait_ms`. Feature extraction runs on the model device using Transformers' existing feature math; a padding override keeps both waveforms and audio lengths on that device. The scheduler serializes model calls because Transformers stores generation state on the model instance.

### Experimental encoder quantization

Install a compatible TorchAO build (tested with TorchAO 0.18.0 and PyTorch 2.14.1), then opt in with BF16 as the surrounding compute dtype:

```bash
sgl-omni serve --model-path nvidia/parakeet-tdt-0.6b-v3 --port 8000 \
  --asr.factory.dtype bfloat16 --asr.factory.quantization fp8
```

Use `nvfp4` instead of `fp8` for Blackwell. FP8 requires SM 8.9 or newer; NVFP4 requires SM 10.0 or newer and a compatible CUDA backend. NVFP4 additionally requires MSLK for fused activation quantization (tested with 1.4.0+cu130):

```bash
pip install mslk==1.4.0 --index-url https://download.pytorch.org/whl/cu130
```

Unsupported hardware or missing dependencies fail explicitly. Only encoder feed-forward linear layers use dynamically quantized activations and weights; attention, convolutions, normalization, and the decoder remain BF16. This is mixed-precision inference, not whole-model FP8/FP4. Quantized modes compile the feed-forward blocks with dynamic shapes to fuse quantization operations and remove Python tensor-subclass dispatch. FP8 explicitly uses the native Torch GEMM backend rather than changing backend when optional packages are installed. Compilation/autotuning adds first-request latency, so warm up representative batch sizes and audio lengths before measuring steady-state throughput. CUDA graphs are not enabled by this optimization.

For an equally optimized unquantized control, use `--asr.factory.dtype bfloat16 --asr.factory.compile_feed_forward true`. Measure accuracy and end-to-end throughput on your workload before enabling quantization: smaller GEMMs or CPU-bound workloads may not benefit. Quantization and unquantized feed-forward compilation are disabled by default.

## Transcribe a file

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F model=nvidia/parakeet-tdt-0.6b-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=json
```

Audio is decoded and resampled to mono 16 kHz. The HTTP layer chunks recordings longer than 30 seconds to bound encoder attention memory. Direct stage requests must fit within that limit. JSON, text, and verbose JSON responses use the shared transcription API; verbose JSON's whole-clip segment is not a model-derived timestamp.

### Bark checkpoints and shared registration

The same package and architecture registration serves standard Transformers-format TDT fine-tunes, including Bark 3.0 Pro. To match Bark's reference preprocessing, explicitly set `--asr.factory.leading_silence_seconds 0.25`. It defaults to zero for standard Parakeet; do not silently change preprocessing for every checkpoint. Compact Bark-only checkpoint formats are not supported.

The stage's `max_audio_seconds` setting can impose a smaller per-stage limit. Increasing it does not increase the shared HTTP chunk limit; keep the HTTP chunk size within the stage limit. Encoder memory grows quadratically with clip duration. This package is the unified implementation for the overlapping TDT support proposals rather than an additional architecture registration.

## Supported controls

Decoding is greedy. Leave `language` unset or use `auto`. A two-letter language code is accepted for API compatibility but does not steer decoding; this integration does not run a separate language-identification model or report a detected language. Nonzero temperature, nonempty prompts, translation, beam search, language identification, and model-derived segment timestamps are rejected rather than silently ignored.

An optional positive `max_new_tokens` limits each request's generation. Requests with different token limits are decoded in separate batches, preserving their individual limits. A limit that is too small can truncate the transcript.

This CUDA integration is independent of the Apple Silicon MLX implementation. It does not provide native realtime audio streaming or word confidence scores.
