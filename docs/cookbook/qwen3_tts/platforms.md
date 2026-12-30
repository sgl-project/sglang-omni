---
orphan: true
---

# Qwen3-TTS Platform Deployment

[Back to the Qwen3-TTS quick start](../qwen3_tts.md).

For NVIDIA GPUs, use the [quick start](../qwen3_tts.md#prerequisites). For Ascend, first follow [NPU installation](../../other_platforms/installation_npu.md). For Intel GPUs, see the [XPU recipe](../../other_platforms/installation_xpu.md#qwen3-tts-text-to-speech-single-xpu).

## Ascend NPU baseline

All four NPU examples enable Talker graphs, asynchronous vocoder decoding, and incremental codec graphs. Custom NPU configurations use synchronous decoding by default.

Graph capture and replay have been validated on Ascend 910 with SGLang 0.5.21, PyTorch 2.10.0, and torch_npu 2.10.0. The 0.6B Base configuration has been validated with 16 concurrent requests; the other examples keep `max_running_requests: 1`.

```bash
# 0.6B Base
sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --config examples/configs/qwen3_tts_0_6b_npu.yaml \
  --port 8000
```

Use `qwen3_tts_1_7b_npu.yaml`, `qwen3_tts_0_6b_customvoice_npu.yaml`, or `qwen3_tts_1_7b_voicedesign_npu.yaml` for the other supported checkpoints.

To disable graph capture, pass `--tts_engine.engine.disable_cuda_graph true` for the Talker and `--vocoder.factory.incremental_codec_cuda_graph false` for the vocoder. Use `--vocoder.factory.async_decode false` for synchronous decoding.

The 0.6B and 1.7B files intentionally have separate `mem_fraction_static` starting values. Calibrate configurations that retain the single-request baseline on the target NPU before increasing `max_running_requests` or any vocoder batch limit.

## Apple Silicon (Native MLX)

`qwen3_tts_server` serves `/v1/audio/speech` on Apple Silicon from the [0.6B](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16) and [1.7B](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16) CustomVoice BF16 checkpoints. The native MLX server runs as one C++ process without CUDA, PyTorch or Python.

Build the runtime and start the 0.6B server.

```bash
sglang_omni_mlx/native/scripts/build_runtime.sh ~/omni-runtime

hf download mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16 \
  --revision 6415d95f88be018ff9e46813119dc3bc12261328 --local-dir qwen3-tts-0.6b-customvoice

~/omni-runtime/bin/qwen3_tts_server --model-path qwen3-tts-0.6b-customvoice \
  --model-name Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --port 8000
```

For 1.7B, use the same runtime with the following checkpoint and model name. Reliable [style control](../qwen3_tts.md#customvoice) through `instructions` requires this checkpoint.

```bash
hf download mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16 \
  --revision 52f4770fd9726457eae3d3b6aa92047a25a10776 --local-dir qwen3-tts-1.7b-customvoice

~/omni-runtime/bin/qwen3_tts_server --model-path qwen3-tts-1.7b-customvoice \
  --model-name Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --port 8000
```

The [CustomVoice request](../../basic_usage/tts.md#curl) works with the native model ID substituted, with the same speakers, `language` values, sampling defaults (`max_new_tokens` 2048), `stage_params.tts_engine` overrides and prompt: the whole text is in the prompt, as the CUDA server's CustomVoice requests are. The native server differs from the CUDA server in that:

- `response_format` is `wav` or `pcm`; `stream_format` must be `audio`.
- The prompt and `max_new_tokens` must fit the talker's 8192 positions, as on CUDA: a larger `max_new_tokens` returns 400, and the default 2048 shrinks to fit. `instructions` are at most 4096 characters, and `repetition_penalty` must be above 0.
- `seed` repeats a request's audio on the same chip and MLX version; it does not reproduce CUDA's audio.
- A streamed request decodes a first chunk of `initial_codec_chunk_frames` frames (default 5, at most 25; `0` starts at 25, as on CUDA), then 25-frame chunks, each with 25 frames of left context; a whole request decodes in the CUDA vocoder's 300-frame chunks. Streamed and whole audio can differ slightly near chunk edges. `stream_codec_output` and `suppress_bootstrap_silence` are checked and then ignored.
- Started with `--model-name`, it returns 404 for any other `model`; without that flag, `model` is ignored, as on CUDA.
- Errors are `{"detail": "..."}`.
- Requests run one at a time and `--max-queued-requests` (default 2) more wait; the rest get 503, and `/health` shows the queue.
- A request not finished `--request-timeout-s` (default 600) seconds after it arrives, time in the queue included, is cancelled: it returns 504, or its stream ends early. A client that disconnects cancels its request.
- A request body over 1 MiB returns 413.

### Performance on Apple Silicon

The server quantizes the talker's layers to 8 bits and the code predictor's to 4 when it loads the checkpoint; `--full-precision` keeps the BF16 weights. Measured warm on an Apple M4 (32 GB), one request at a time, with short English sentences. The peak memory footprint is that of `qwen3_tts_synthesize`, from a 4 to 6 s utterance to a 28 to 59 s one.

| Checkpoint | Weights | First streamed audio (p50) | Real-time factor (p50) | Peak memory footprint |
| --- | --- | --- | --- | --- |
| 0.6B | Quantized at load (default) | 0.16 s | 0.32 | 2.6 to 2.8 GB |
| 0.6B | `--full-precision` | 0.32 s | 0.67 | 2.9 to 3.2 GB |
| 1.7B | Quantized at load (default) | 0.24 s | 0.47 | 4.2 to 4.3 GB |
| 1.7B | `--full-precision` | 0.47 s | 0.97 | 4.9 to 5.4 GB |

`check_model_golden.py` checks six seeded requests' codes per checkpoint (English, Chinese, Japanese, Korean, the Beijing dialect speaker, and a `max_new_tokens` cap) against `sglang_omni_mlx/native/ci/model_golden/qwen3-tts-12hz-{0.6b,1.7b}-customvoice.json`. It needs the checkpoints, so Mac CI does not run it.
