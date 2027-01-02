# Ming-Omni-TTS

[Ming-Omni-TTS-16.8B-A3B](https://huggingface.co/inclusionAI/Ming-omni-tts-16.8B-A3B)
is a mixture-of-experts audio generation model from inclusionAI. The current SGLang-Omni
serving path supports **text-to-speech** and **zero-shot voice cloning** through the
OpenAI-compatible `/v1/audio/speech` endpoint and produces **44.1 kHz** audio.

![Ming-Omni-TTS model architecture](https://github.com/inclusionAI/Ming-omni-tts/raw/main/figures/ming_omni_tts.png)

The serving pipeline keeps the SGLang autoregressive backbone and the Ming acoustic feedback
loop in one generation stage:

```text
preprocessing -> reference_encode -> tts_engine -> audio_decode
                                      |       ^
                                      +-------+
                                       latent feedback
```

`reference_encode` is a no-op for text-only requests. For voice cloning it extracts the speaker
embedding and prompt latents before the autoregressive loop starts. `tts_engine` runs the
SGLang backbone, FlowLoss/CFM acoustic tail, stop head, and feedback projection. `audio_decode`
converts the generated latent sequence into the final waveform with the Ming AudioVAE.

## Prerequisites

For Intel Xeon CPUs, follow [Intel CPU](#intel-cpu) instead of this section and the next.

Install `sglang-omni` by following [Installation](../get_started/installation.md), then download
the checkpoint:

```bash
hf download inclusionAI/Ming-omni-tts-16.8B-A3B
```

The provided configuration uses TP1 on GPU 0.

## Server Configuration

```bash
sgl-omni serve \
  --model-path inclusionAI/Ming-omni-tts-16.8B-A3B \
  --config examples/configs/ming_omni_tts.yaml \
  --port 8000
```

The provided configuration enables the AR, acoustic-tail, and prefill CUDA graphs and a
fixed-width CUDA graph for streaming AudioVAE transitions. Prefill uses the breakable backend
(`cuda_graph_backend_prefill`) with token buckets up to 512; longer prefills run eager.
Non-streaming full-sequence AudioVAE decode remains compact eager, and requests are non-streaming
unless `stream` is set.

For non-streaming requests, `audio_decode` sends the complete generated latent sequence through
one full-sequence AudioVAE decode. Streaming requests use the separate incremental AudioVAE path
with request-local cache and overlap state. Older configs need three changes, all enforced
during config loading: remove `decode_mode` from the audio_decode stage's
`factory` group, because non-streaming chunked decode is no longer supported;
set `tts_engine.stream_to` to `[audio_decode]` to declare the latent stream edge; and set
`audio_decode.can_accept_stream_before_payload` to `true` so the consumer accepts latents that
arrive while generation is still running. The provided YAML already carries all three.

Cross-request non-streaming AudioVAE batching is not implemented yet. The only supported non-streaming batch configuration is `max_batch_size: 1` with `max_batch_wait_ms: 0`, as shown in the provided YAML; other values are rejected before the server starts.

`stream_slots` is the maximum number of streaming requests that the AudioVAE decoder can keep active at the same time. Each active stream uses one slot to preserve its decoding progress between audio chunks. If all slots are occupied, additional streams wait until a slot is released. The provided configuration uses `stream_slots: 8` to match its concurrency-8 workload. Increasing it supports more simultaneous streams but uses more GPU memory and fixed-graph work; reducing it lowers those costs but also lowers streaming concurrency. It does not change non-streaming batching.

## Intel CPU

Install the CPU environment from [Installation — Intel CPU](../other_platforms/installation_cpu.md), including the [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload) for a manual install, then serve with the CPU engine:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path inclusionAI/Ming-omni-tts-16.8B-A3B \
  --port 8000
```

Do not pass `examples/configs/ming_omni_tts.yaml` on CPU: it asks for the BF16 AudioVAE and CUDA graphs, and startup refuses it.

For voice cloning, start the server with access to the directory that holds the reference clips, then send the [voice cloning](#voice-cloning) request:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path inclusionAI/Ming-omni-tts-16.8B-A3B \
  --allowed-local-media-path /path/to/references \
  --port 8000
```

The text-only, [voice cloning](#voice-cloning) and [streaming](#streaming) requests below work unchanged. The backbone and the acoustic tail run eagerly in BF16 on SGLang's AMX kernels, and the AudioVAE runs in FP32. `--tts_engine.factory.dtype float32` is refused at startup, because SGLang's CPU RMSNorm kernel has no FP32 path.

The server process uses up to 32 OpenMP threads; export `OMP_NUM_THREADS` to change it. More threads were slower here: 64 threads took about a third longer than 32. The process is bound to [one NUMA node](../other_platforms/installation_cpu.md#numa). Keep other busy jobs off that node: with most of its CPUs in use by other processes, the 31-character request below took 11 to 13 s instead of about 2 s.

The KV pool holds `max_running_requests` × 32,768 tokens, which is 262,144 tokens or 14 GiB by default. Lower `--tts_engine.engine.max_running_requests`, or set `--tts_engine.engine.max_total_tokens` or `--tts_engine.engine.kv_cache_bytes`, to use less. With the default pool, the server process peaked at 54 GiB.

Measured on one socket of a two-socket Intel Xeon 6980P (AMX BF16) with PyTorch 2.14.0+cpu, SGLang 1.0.0 and checkpoint revision `2efcd28d04f83b1bd471af639b4210c9ecf2cd33`, one request at a time on a host shared with other jobs. Values are medians of three runs, with the range in parentheses:

| Request | Audio | Latency | Real-time factor |
|---|---:|---:|---:|
| 31 characters | 3.2 s | 1.96 s (1.86–2.45) | 0.59 (0.58–0.61) |
| 131 characters | 9.3 s | 5.24 s (4.83–5.48) | 0.55 (0.54–0.56) |
| 131 characters, streaming | 9.6 s | 5.71 s (5.48–5.80), first audio after 1.43 s | 0.59 (0.57–0.60) |

One or two requests at a time each finish faster than real time. At four they take about as long as the audio, and at eight each takes longer than its audio, though total throughput keeps rising. See the [CPU benchmark](#intel-xeon-cpu) for throughput and WER.

## Synthesizing Speech

### Text Only

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ming-omni-tts",
    "input": "SGLang-Omni is a great project!",
    "response_format": "wav"
  }' \
  --output output.wav
```

### Voice Cloning

Ming-Omni-TTS currently accepts one local reference clip and requires its transcript. Start the
server with access to the directory containing the clip:

```bash
sgl-omni serve \
  --model-path inclusionAI/Ming-omni-tts-16.8B-A3B \
  --config examples/configs/ming_omni_tts.yaml \
  --allowed-local-media-path /path/to/references \
  --port 8000
```

Then submit the reference as a `file://` URL:

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ming-omni-tts",
    "input": "Get the trust fund to the bank early.",
    "references": [{
      "audio_path": "file:///path/to/references/prompt.wav",
      "text": "We asked over twenty different people, and they all said it was his."
    }],
    "response_format": "wav"
  }' \
  --output cloned.wav
```

`ref_audio` and `ref_text` are accepted as shorthand for the single `references` item.

### Streaming

Streaming returns headerless mono signed 16-bit little-endian PCM (`s16le`) at 44.1 kHz with
`Content-Type: audio/pcm`. The `X-Sample-Rate`, `X-Channels`, and `X-Bit-Depth` headers report the
sample rate, channel count, and bit depth; HTTP EOF ends the stream.

Ming AudioVAE uses separate initial and steady cadence settings. Its first non-terminal call
buffers `stages.audio_decode.factory.initial_chunk_patches` latent patches and emits no PCM; a
later call supplies the right-hand context needed to emit that initial group. Subsequent calls
consume `steady_chunk_patches` at a time. The provided configuration uses two initial patches and
four steady patches, and the terminal step flushes any remainder. Pipe the response to `ffplay`
to play it during generation:

```bash
curl -sS --fail --no-buffer -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ming-omni-tts",
    "input": "SGLang-Omni supports streaming speech generation.",
    "stream": true,
    "response_format": "pcm"
  }' \
  | ffplay -nodisp -autoexit -f s16le -ar 44100 -ac 1 -
```

To save the raw stream instead, use `--output output.pcm`. The file has no WAV header; convert it
with `ffmpeg -f s16le -ar 44100 -ac 1 -i output.pcm output.wav`.

## Generation Parameters

| Parameter | Default | Notes |
|---|---|---|
| `input` | (required) | Non-empty text to synthesize |
| `references` | `null` | At most one local reference clip with non-empty `text` |
| `ref_audio` / `ref_text` | `null` | Shorthand for the reference clip and transcript |
| `max_new_tokens` | `200` when omitted | Per-request upper bound on acoustic generation steps. The provided configuration accepts values from `1` to `256`; generation may stop earlier |
| `temperature` | `0.0` when omitted | Non-negative SDE temperature used by the FlowLoss sampler |
| `response_format` | `wav` | Use `pcm` when `stream` is enabled; `wav` is used by the reference benchmark |
| `stream` | `false` | Streams raw PCM audio when enabled |
| `voice` | `default` | Only the default voice selector is accepted |
| `speed` | `1.0` | Other speed values are not supported |

Advanced FlowLoss controls can be passed through `stage_params.tts_engine`:

```json
{
  "stage_params": {
    "tts_engine": {
      "cfg": 2.0,
      "sigma": 0.25,
      "temperature": 0.0
    }
  }
}
```

`cfg` must be at least `1e-5` and cannot equal `1.0`; `sigma` and `temperature` must be
non-negative.

## Benchmarking

The benchmark uses Seed-TTS-Eval with concurrency 8. Run each row below for
both `en` and `zh`, replacing `{lang}` in the output directory:

| Response mode | Input mode | Scenario flags | Output directory |
|---|---|---|---|
| Non-streaming | Reference | _(none)_ | `results/ming_tts/nonstream/reference/{lang}` |
| Non-streaming | Text-only | `--no-ref-audio` | `results/ming_tts/nonstream/text_only/{lang}` |
| Streaming | Reference | `--stream` | `results/ming_tts/stream/reference/{lang}` |
| Streaming | Text-only | `--stream --no-ref-audio` | `results/ming_tts/stream/text_only/{lang}` |

With the Ming-TTS server running on port 8000, generate each scenario by
substituting its language, flags, and output directory in this command:

```bash
python -m benchmarks run tts/seedtts-<lang> \
  --model ming-omni-tts \
  --output-dir <output-directory> \
  --ref-format references \
  --max-tokens 256 --concurrency 8 --warmup 8 \
  <scenario-flags>
```

After generation finishes, stop the TTS server and start the ASR server in
another terminal:

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-ASR-1.7B \
  --port 8100
```

Then transcribe each output directory; `score` reads the language and
scenario from the run's results:

```bash
python -m benchmarks score <output-directory> --metrics wer \
  --asr-base-url http://127.0.0.1:8100 \
  --asr-concurrency 1
```

## Benchmark Results

### Recommended Single-H200 TP1

The recommended TP1 configuration was evaluated on **1× H200 141 GB** with concurrency 8, eight warmup requests, and the full Seed-TTS-Eval EN and ZH splits. Streaming used two initial patches followed by four-patch steady groups, with the AR, breakable prefill, acoustic-tail, and streaming AudioVAE CUDA graphs enabled. Non-streaming requests continued to use compact full-sequence AudioVAE eager decode.

`Corpus WER/CER` is the micro-averaged corpus rate over every sample, including outliers. The scorer splits Chinese into characters, so its ZH rate is a CER even though the log labels it WER.

Streaming:

| Slice | Lang | Samples | Failed | Corpus WER/CER | RTF Mean | Latency Mean (s) | First Audio Mean (s) | Throughput (qps) | Audio s/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| text-only | EN | 1088 | 0 | 0.96% | 0.0950 | 0.450 | 0.1992 | 17.743 | 84.201 |
| text-only | ZH | 2020 | 0 | 0.70% | 0.0937 | 0.470 | 0.1999 | 17.010 | 85.302 |
| reference | EN | 1088 | 0 | 1.03% | 0.1222 | 0.541 | 0.3091 | 14.759 | 66.595 |
| reference | ZH | 2020 | 0 | 0.62% | 0.1026 | 0.587 | 0.2780 | 13.621 | 78.198 |

Non-streaming:

| Slice | Lang | Samples | Failed | Corpus WER/CER | RTF Mean | Latency Mean (s) | Throughput (qps) | Audio s/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| text-only | EN | 1088 | 0 | 0.92% | 0.0924 | 0.433 | 18.432 | 86.966 |
| text-only | ZH | 2020 | 0 | 0.64% | 0.0895 | 0.446 | 17.920 | 89.597 |
| reference | EN | 1088 | 0 | 1.05% | 0.1162 | 0.510 | 15.668 | 70.747 |
| reference | ZH | 2020 | 0 | 0.78% | 0.0923 | 0.528 | 15.131 | 87.042 |

All 12,432 requests completed successfully. Streaming returned its first audio payload in 0.20-0.31 seconds, while non-streaming retained higher complete-response throughput. The worst corpus WER was 1.05%, and the worst corpus CER was 0.78%.

Streaming playback continuity:

| Slice | Lang | Scored | N/A | Underrun P95 (s) | Underrun P99 (s) | C50 | C100 | C200 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| text-only | EN | 1088 | 0 | 0.0000 | 0.0000 | 100.00% | 100.00% | 100.00% |
| text-only | ZH | 2020 | 0 | 0.0000 | 0.0000 | 100.00% | 100.00% | 100.00% |
| reference | EN | 1076 | 12 | 0.0000 | 0.0000 | 100.00% | 100.00% | 100.00% |
| reference | ZH | 2020 | 0 | 0.0000 | 0.0000 | 100.00% | 100.00% | 100.00% |

`N/A` means that a request returned one PCM payload, so it had no inter-payload seam to score. Every scored slice has zero P95 and P99 measured playback underrun.

### Intel Xeon CPU

Measured with voice cloning on one socket of a two-socket Xeon 6980P, with the software and checkpoint revision listed under [Intel CPU](#intel-cpu), on a host shared with other jobs. The [benchmark command](#benchmarking) works unchanged against the CPU server; the subsets were chosen with `--max-samples` and `--sample-offset`.

| Mode | Lang | Concurrency | Samples | Failed | Corpus WER/CER | RTF Mean | Latency Mean (s) | First Audio Mean (s) | Audio s/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Non-streaming | EN | 1 | 24 | 0 | - | 0.77 | 3.86 | - | 1.30 |
| Non-streaming | EN | 2 | 24 | 0 | - | 0.79 | 3.92 | - | 2.46 |
| Non-streaming | EN | 4 | 24 | 0 | - | 1.07 | 5.21 | - | 3.44 |
| Non-streaming | EN | 8 | 200 | 0 | 0.81% | 1.70 | 7.19 | - | 4.69 |
| Non-streaming | ZH | 8 | 200 | 0 | 0.63% | 1.60 | 9.19 | - | 4.94 |
| Streaming | EN | 1 | 16 | 0 | - | 0.72 | 3.31 | 1.56 | 1.41 |
| Streaming | EN | 8 | 100 | 0 | 1.69% | 1.71 | 8.08 | 6.96 | 4.51 |

- One of the 200 Chinese clips came back almost silent and accounts for most of that CER. The same request produced normal speech in three later attempts.
- A single stream fell up to 0.22 s behind playback, so buffer about a quarter of a second before playing. At concurrency 8 the first audio took about 7 s, and more than half of the streams arrived as one chunk.
- Scoring ran on a CPU Qwen3-ASR server, started with `SGLANG_USE_CPU_ENGINE=1`. Chinese scoring also needs `uv pip install zhon`, which the CPU install does not include.
- No listening test was run on CPU.

## Apple Silicon: native MLX

The standalone `ming_tts_server` serves `/v1/audio/speech` on an Apple Silicon Mac. Inference runs in C++ with the native runtime's pinned MLX toolchain, without Python, PyTorch or CUDA. It reads the official BF16 checkpoint and the pinned 4-bit conversion `mlx-community/Ming-omni-tts-16.8B-A3B-4bit`, which also quantizes the acoustic and AudioVAE linear layers; quantization is read from the checkpoint.

```bash
python sglang_omni_mlx/native/ci/provision_models.py "$MING_TTS_DATA" \
  --model mlx-community/Ming-omni-tts-16.8B-A3B-4bit
sglang_omni_mlx/native/scripts/build_runtime.sh "$MING_TTS_RUNTIME" "$MING_TTS_BUILD"
"$MING_TTS_RUNTIME/bin/ming_tts_server" \
  --model-path "$MING_TTS_DATA/models/mlx-community_Ming-omni-tts-16.8B-A3B-4bit" \
  --model-name ming-omni-tts --port 8000
```

Set `MING_TTS_DATA`, `MING_TTS_RUNTIME` and `MING_TTS_BUILD` to separate local directories. Model provisioning uses the existing CI Python requirements and verifies the revision and hashes in `ci/model_pins.json`. For BF16, pass the directory that `hf download inclusionAI/Ming-omni-tts-16.8B-A3B` fills as `--model-path`. For Voxt's supervisor protocol, launch with `--supervised --model-kind ming_tts --model-directory DIR`: the server picks a free port and a model name unless `--port` and `--model-name` set them, reports both in a JSON `ready` event on stdout, and stops on `{"command":"shutdown"}` or when stdin closes.

The requests under [Synthesizing Speech](#synthesizing-speech) work unchanged except voice cloning. The server cannot read a client's files, so the reference clip goes inline as a base64 WAV data URL in `ref_audio`, with its transcript in `ref_text`:

```bash
export MING_REFERENCE_WAV=/path/to/reference-mono.wav
export MING_REFERENCE_TEXT='The exact words spoken in the reference clip.'
python - <<'PY' | curl --fail-with-body http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' --data-binary @- --output cloned.wav
import base64
import json
import os
from pathlib import Path

print(json.dumps({
    "model": "ming-omni-tts",
    "input": "Hello, this is a test of reference-conditioned speech.",
    "ref_text": os.environ["MING_REFERENCE_TEXT"],
    "ref_audio": "data:audio/wav;base64," + base64.b64encode(
        Path(os.environ["MING_REFERENCE_WAV"]).read_bytes()
    ).decode(),
    "response_format": "wav",
}))
PY
```

Otherwise the server reads requests by the CUDA rules under [Known Limitations](#known-limitations). Where the two differ:

| | CUDA server | Native MLX server |
|---|---|---|
| Reference audio | One local file in `references`, or `ref_audio` with `ref_text` | `ref_audio` with `ref_text` only, as a base64 data URL with an audio media type, such as `data:audio/wav;base64,...`, read by the CUDA server's data URL rules; `references` is refused. The WAV is mono 8/16/24/32-bit PCM or 32/64-bit float at any common rate, 0.1 to 30 seconds long, resampled from its own rate to 44.1 kHz for AudioVAE and 16 kHz for CampPlus as on CUDA |
| CampPlus | `campplus.onnx` through ONNX Runtime | The same `campplus.onnx` weights, or the `campplus.safetensors` copy that the 4-bit checkpoint carries, run in C++ MLX. They load at startup; without either file, reference requests get 400 |
| Requests | Batched | One at a time; `--max-queued-requests` more may wait (2 by default), the rest get 503. A request not done `--request-timeout-s` seconds after it arrives (600 by default) gets 504 or an early end to its stream, and a disconnected client's request is cancelled. Bodies over 32 MiB get 413 |
| Streaming | Two initial patches, then four-patch groups; each group's audio waits for the next group | The same groups, but each holds back only its last latent frame, so audio starts after the first two patches |

## Known limitations

### All platforms

- **Serving optimizations.** Prefix/radix cache and `torch.compile` are not supported and remain
  disabled in the provided configuration.
- **Reference inputs.** The current request adapter accepts one local reference audio file with a
  non-empty transcript; remote URLs, data URLs, precomputed prompt latents, and speaker embeddings
  are not supported.
- **Generation controls.** Request-local `seed`, logits sampling fields (`top_p`, `top_k`,
  `repetition_penalty`), named voices, explicit language selection, instructions, and duration
  control are not supported. `initial_codec_chunk_frames` is rejected because AudioVAE cadence
  is a pipeline-level setting.
- **Checkpoint coverage.** The current serving implementation supports only the 16.8B-A3B MoE
  checkpoint; the dense 0.5B checkpoint is not supported.

### CUDA

- The provided configuration enables the AR and acoustic-tail CUDA graphs and a fixed-width CUDA graph for streaming AudioVAE transitions. Non-streaming full-sequence AudioVAE decode remains compact eager.
- Streaming AudioVAE automatically uses Triton BTH upsampling when Triton is available and the input is a non-empty CUDA BF16 BTH tensor with non-negative strides; other streaming inputs use the existing PyTorch upsampler, and non-streaming AudioVAE decode is unchanged.

### Ascend NPU

Start the server with the NPU pipeline configuration:

```bash
sgl-omni serve \
  --model-path inclusionAI/Ming-omni-tts-16.8B-A3B \
  --config examples/configs/ming_omni_tts_npu.yaml \
  --port 8000
```

- On Ascend NPU, `preprocessing` stays on CPU, and `reference_encode`, `tts_engine` and `audio_decode` co-locate on one NPU device with declared memory fractions (0.08 / 0.72 / 0.12). `tts_engine` uses SGLang's `ascend` attention backend and keeps AR decode graphs enabled.
- On Ascend NPU, the acoustic tail rotates Q/K with the Ascend fused rotary op, wrapped to the joint in-place ABI in [npu.py](../../sglang_omni/platforms/npu.py).
- On Ascend NPU, the ISTFT overlap-add runs on the device: `torch.nn.functional.fold` faults the Ascend vector core once its kernel reaches 3071 samples, and Ming's `n_fft=3528` exceeds that, so the NPU platform supplies a slice-summed equivalent.
- On Ascend NPU, streaming `audio_decode` captures and replays its AudioVAE graph; the transition state holds no CUDA-specific calls.
- On Ascend NPU, reference audio is decoded through the soundfile fallback when TorchCodec is unavailable.
- Validated on Ascend 910.
