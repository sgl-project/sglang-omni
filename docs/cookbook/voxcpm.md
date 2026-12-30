# VoxCPM speech synthesis

VoxCPM 1.0, 1.5 and 2 support text-to-speech and voice continuation on a single GPU or across multiple GPUs using process replicas. VoxCPM2 also supports voice cloning without a transcript.

| Version | Config path | Output sample rate | Cloning mode |
| --- | --- | --- | --- |
| VoxCPM 1.0 | `examples/configs/voxcpm1.yaml` | 16,000 Hz | Continuation |
| VoxCPM 1.5 | `examples/configs/voxcpm.yaml` | 44,100 Hz | Continuation |
| VoxCPM 2.0 | `examples/configs/voxcpm2.yaml` | 48,000 Hz | Reference only, continuation, or both |

Reference input is decoded and resampled according to the checkpoint generation's official preprocessing; it need not already match the output rate.

## Single-GPU launch

Choose one command below for VoxCPM-0.5B (1.0), VoxCPM1.5 or VoxCPM2, respectively. Use `CUDA_VISIBLE_DEVICES` to select a single GPU.

```bash
sgl-omni serve --config examples/configs/voxcpm1.yaml --host 127.0.0.1 --port 8000
sgl-omni serve --config examples/configs/voxcpm.yaml --host 127.0.0.1 --port 8000
sgl-omni serve --config examples/configs/voxcpm2.yaml --host 127.0.0.1 --port 8000
```

Run one server at a time. To pin a checkpoint, set model_path in a copy of the configuration to the local snapshot directory. On CUDA, VoxCPM 1.5 and 2 compile the local encoder and diffusion decoder at startup. VoxCPM 1.0 uses the original unfused path to avoid repeated speech. Full prefill CUDA Graph and engine-wide torch.compile are not supported. Custom CFM step counts use eager execution when they differ from the captured default.

## Multi-GPU deployment

One server can route concurrent requests to independent copies of the pipeline. Each replica runs CPU preprocessing and a complete TTS engine in one process. A request stays on that replica through its last audio chunk. Each GPU must fit a full model, its KV cache and the audio decoder. VoxCPM requires `tp_size=1` and does not support CUDA IPC weight sharing.

### Launch two replicas

Unset `MASTER_PORT` so each worker can claim its own distributed initialization port. Choose one of these commands. Clients use the same speech endpoint as for a single GPU.

```bash
unset MASTER_PORT
export CUDA_VISIBLE_DEVICES=0,1

# VoxCPM 1.0
sgl-omni serve --config examples/configs/voxcpm1_replica2.yaml --port 8000

# VoxCPM 1.5
sgl-omni serve --config examples/configs/voxcpm_replica2.yaml --port 8000

# VoxCPM 2
sgl-omni serve --config examples/configs/voxcpm2_replica2.yaml --port 8000
```

The entries in `replica_devices: [0, 1]` index the visible devices in order. With `CUDA_VISIBLE_DEVICES=2,5`, replica 0 uses physical GPU 2 and replica 1 uses physical GPU 5. Keep the YAML unchanged.

### Choose the replica count and routing policy

Start from a single-GPU config and supply one visible device index per replica. This example serves VoxCPM2 on four GPUs.

```bash
unset MASTER_PORT
CUDA_VISIBLE_DEVICES=0,1,2,3 sgl-omni serve --config examples/configs/voxcpm2.yaml \
  --processes.pipeline.num_replicas 4 \
  --processes.pipeline.replica_devices 0,1,2,3
```

Use the default round-robin routing to maximize throughput at higher concurrency (`c >= 4`). For one request at a time (`c = 1`), add `--processes.pipeline.fill_requests 4` to keep requests on a warm replica and reuse its process-local speaker reference cache.

With this fill-first setting, the coordinator sends one initial request to each replica, then picks the first replica with fewer than four unfinished requests. If all replicas have reached the threshold, it chooses the least loaded.

### Share one GPU

To colocate two replicas, repeat the device index and set `gpu_memory_fraction` (`mem_fraction_static`) per replica. This budgets model weights and the KV cache. Allow about 1.4 GiB more per VoxCPM2 replica for runtime workspaces, AudioVAE buffers and CUDA graphs allocated after the KV cache.

The [CUDA MPS](../basic_usage/mps_dp.md) example uses `0.45` per replica for GPUs with 32–48 GB or more. On a 24 GB GPU such as the RTX 4090, start with `0.35` to `0.36` per replica.

```bash
unset MASTER_PORT
CUDA_VISIBLE_DEVICES=0 sgl-omni serve --config examples/configs/voxcpm2.yaml \
  --processes.pipeline.num_replicas 2 \
  --processes.pipeline.replica_devices 0,0 \
  --tts_engine.gpu_memory_fraction 0.45 --mps auto
```

## Speech requests

All modes use /v1/audio/speech. A non-streaming WAV request is:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","response_format":"wav","seed":7,"inference_timesteps":10,"cfg_value":2.0}' \
  --output speech.wav
```

For reference-conditioned synthesis, supply ref_audio as a supported audio data URI or an authorized audio URL, and include `ref_text` for continuation. VoxCPM 1.x always uses continuation, treating a missing transcript as empty. For VoxCPM2 reference-only mode, omit `ref_text` or set it to `null`. An explicit string, including `""` or whitespace, selects continuation and is prepended verbatim to the target text. A local file path requires the server's explicit --allowed-local-media-path configuration; do not expose arbitrary filesystem access.

```json
{
  "input": "The newly generated sentence.",
  "ref_audio": "data:audio/wav;base64,<encoded-reference-audio>",
  "ref_text": "The exact transcript of the reference recording.",
  "response_format": "wav",
  "seed": 7
}
```

For VoxCPM2 dual conditioning, add `"reference_mode": "ref_continuation"` to the JSON above. This uses the same recording twice: as an isolated voice reference and as a continuation with its transcript. Omitting the field preserves the default continuation mode.

`streaming_prefix_len` controls decoder history, not playback buffering. A value of 1 disables reference history in the decoder. VoxCPM2 always starts streaming without decoder history. The reference still conditions generation.

On CUDA, VoxCPM2 decodes incrementally for both streaming and non-streaming requests. VoxCPM 1.x decodes non-streaming requests at completion by default. For long requests on memory-constrained servers, set `SGLANG_VOXCPM_WHOLE_UTTERANCE=0` before startup to decode incrementally. This can change the waveform. For short references, the 1.x offline decoder may trim more than the actual reference length, removing the start of generated speech.

For streaming, request raw PCM and consume chunks in arrival order. The concatenated body is signed 16-bit little-endian mono audio at the model's output sample rate, not a WAV file with a container header.

```bash
curl --no-buffer http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","stream":true,"response_format":"pcm","seed":7}' \
  --output speech.pcm
```

## Generation and reproducibility

| Parameter | Meaning | Constraints |
| --- | --- | --- |
| `inference_timesteps` | Number of CFM solver steps | Counts other than the captured default run eagerly. |
| `cfg_value` | Classifier-free guidance strength | Zero is valid. |
| `max_new_tokens` | Maximum acoustic patches, not text tokens or milliseconds | Defaults to 4,096. Generation is also capped at `6 * target_token_count + 10`. |
| `min_len` | Stopping requires a zero-based patch index greater than this value | Must be below `max_new_tokens`. Omit it for one- or two-patch previews. |

The batch speech endpoint accepts `cfg_value`, `inference_timesteps`, `min_len` and `streaming_prefix_len` as shared defaults or per-item overrides. The speech WebSocket accepts the same controls in `session.config` and applies them to each sentence. Send numeric values, not booleans. Use integers for seeds, step counts and patch counts.

Pass `seed` to repeat the noise sequence for a request. If omitted, the engine chooses a random seed. The same seed does not guarantee identical audio across attention backends, batches or hardware.

## Intel XPU

First follow the [Intel XPU installation instructions](../other_platforms/installation_xpu.md). VoxCPM2 then serves on one Intel GPU with the configuration above and no other change. As on CUDA, it compiles the local encoder and diffusion decoder at startup and decodes audio incrementally, through a captured AudioVAE graph on a second stream, for both streaming and non-streaming requests.

```bash
hf download openbmb/VoxCPM2 --local-dir /models/VoxCPM2
ZE_AFFINITY_MASK=0 sgl-omni serve --config examples/configs/voxcpm2.yaml --model-path /models/VoxCPM2 --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","response_format":"wav","seed":7}' --output speech.wav
curl --no-buffer http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is a speech test.","stream":true,"response_format":"pcm","seed":7}' --output speech.pcm
```

Measured on one Intel Arc Pro B60 (23.91 GiB) with seed 7 for single requests and seeds 100 to 107 for concurrent streams, after one warm-up request at each concurrency:

| Measurement | Result |
| --- | --- |
| Startup to ready | 74 s on the first start, 38 s once the compile cache is warm |
| Peak device memory | 12.10 GiB |
| Streaming PCM, 11.04 s of speech | first audio after 0.068 s, a 160 ms chunk every 33 ms, real-time factor 0.21 |
| WAV, 4.32 s and 11.04 s of speech | 0.90 s and 2.25 s |
| Four concurrent streams | 13.5 to 14.1 s of audio per second, first audio within 0.21 s |
| Eight concurrent streams | 20.0 to 20.3 s of audio per second, first audio within 0.21 s |

Whisper large-v3 transcribes every measured output without a word error, including the reference-only, continuation and `ref_continuation` modes. A seeded request served alone returns the same samples across requests and server restarts, and its WAV equals the concatenated streaming PCM. The first request at a new concurrency waits about 1 s longer for its first audio. For VoxCPM2, the batch speech endpoint and the speech WebSocket are untested on Intel GPUs, and eight concurrent SeedTTS EN cloning requests crash its engine stage in XPU graph replay ([#5884](https://github.com/sgl-project/sglang-omni/issues/5884)).

VoxCPM 1.5 and 1.0 serve the same way with `examples/configs/voxcpm.yaml` or `examples/configs/voxcpm1.yaml` and a local snapshot of `openbmb/VoxCPM1.5` or `openbmb/VoxCPM-0.5B` as `--model-path`. VoxCPM 1.5 compiles and fuses as on CUDA, and VoxCPM 1.0 keeps its unfused language model. On Intel GPUs both send themselves one short streaming request before they report ready, so the first streaming request waits at most 0.13 s for its first audio, even on a first start. Measured as above:

| Measurement | VoxCPM 1.0 | VoxCPM 1.5 |
| --- | --- | --- |
| Startup to ready | 45 s on the first start, 25 s once the compile cache is warm | 67 s and 28 s |
| Peak device memory | 7.97 GiB | 9.44 GiB |
| Streaming PCM | 12.24 s of speech, first audio after 0.076 s, an 80 ms chunk every 24 ms, real-time factor 0.30 | 9.44 s of speech, first audio after 0.054 s, a 160 ms chunk every 24 ms, real-time factor 0.16 |
| WAV, 4.32 s and the long text | 1.08 s and 2.95 s | 0.51 s and 1.05 s |
| Four concurrent streams | 8.1 to 8.2 s of audio per second, first audio within 0.25 s | 11.9 to 12.3 s of audio per second, first audio within 0.17 s |
| Eight concurrent streams | 9.8 to 10.0 s of audio per second, first audio within 0.25 s | 14.1 to 14.2 s of audio per second, first audio within 0.20 s |
| SeedTTS EN cloning, 50 requests, eight at a time | 8.0 s of audio per second, WER 1.6%, speaker similarity 0.78 | 10.7 s of audio per second, WER 1.1%, speaker similarity 0.76 |

Speaker similarity is the CAM++ cosine between cloned speech and its reference recording, where two halves of one recording score 0.74 on average and two different speakers 0.28, and WER is from Whisper large-v3 with the benchmark English normalizer. A non-streaming request whose length, rounded up to 2.56 s of audio, the server has not decoded before waits up to 0.8 s longer on VoxCPM 1.0 and up to 1.2 s longer on VoxCPM 1.5. On a first start, the first time several requests prefill together they wait 7.5 to 8 s once while an attention kernel compiles. Served on the same B60, the batch speech endpoint returns every item in order with per-item errors, and the speech WebSocket streams each sentence in order, recovers from a client disconnect and serves four sessions at once.
