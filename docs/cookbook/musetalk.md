# MuseTalk

[MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk) animates a prepared portrait's mouth from speech audio. In SGLang-Omni it runs in process as the `speech_video` stage of a streaming cascade: the stage reads the agent's reply audio and publishes one JPEG per frame at 25 fps on the `jpeg_frame` port.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> speech_video (MuseTalk 1.5) -> jpeg_frame
```

MuseTalk is released under the MIT license. The BiSeNet face-parsing weights used to prepare an avatar were trained on CelebAMask-HQ and are for non-commercial research only.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md).

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu` runs the cascade and every model on one H100 80 GB. GPU memory, sampled once a second, peaks while the `speech_video` stage starts:

| Process | Port | Memory at the peak |
|---|---|---|
| Forced-alignment worker | 8010 | 2.5 GiB |
| Qwen3-ASR-1.7B (`asr`) | 8002 | 8.3 GiB |
| Qwen3-TTS-12Hz-1.7B-Base (`tts`) | 8005 | 13.8 GiB |
| Inkling-2-Mini (`chat`) | 8003 | 39.0 GiB |
| The cascade, with the `speech_video` stage | 8765 | 7.1 GiB |
| Total on GPU 0 | | 70.8 GiB of 79.6 GiB, leaving 8.9 GiB free |

While the cascade served turns, GPU 0 peaked at 68.2 GiB, leaving 11.5 GiB free. The speech models get the same memory as on GPU 1 of the two-GPU profile below. Inkling-2-Mini gets less, so its KV cache holds 291,706 tokens against 780,367 on a GPU of its own.

The profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk` runs the same cascade on 2× H100 and gives Inkling-2-Mini a GPU of its own:

| GPU | Runs | Memory at the peak |
|---|---|---|
| GPU 0 | Inkling-2-Mini (`chat`, port 8003) | 65.1 GiB |
| GPU 1 | The forced-alignment worker (port 8010), Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005), the `speech_video` stage | 31.6 GiB, of which 6.9 GiB is the stage |

Build the Inkling-2-Mini venv once and download the cascade checkpoints, as in the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#streaming-cascade):

```bash
examples/streaming_cascade/inkling_chat_service.sh install
hf download thinkingmachines/Inkling-2-Mini --revision b85c3cfa615fc413cc9af3379f491b963f3b586a
hf download Qwen/Qwen3-ASR-1.7B
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
hf download Qwen/Qwen3-ForcedAligner-0.6B
```

The profile's `aligner` node uses a forced-alignment worker on port 8010, which runs from a venv of its own:

```bash
uv venv aligner-venv -p 3.12
uv pip install --python aligner-venv/bin/python qwen-asr fastapi uvicorn regex httpx msgpack msgspec numpy pydantic websockets
```

## Prepare an avatar

Prepare the portrait once on a GPU. The source is a video, an image, or a directory of PNG frames; the output directory must not exist or must be empty:

```bash
python -m sglang_omni.models.musetalk.prepare /path/to/portrait.mp4 /path/to/prepared/avatar
```

The MuseTalk, VAE, Whisper-tiny, face detector, landmark and face-parsing weights download from Hugging Face on first use. One portrait image took about 24 s on one H100. The directory holds `full_imgs/`, `mask/`, `coords.pkl`, `mask_coords.pkl` and `latents.pt`. Add `--device` to choose the torch device; it defaults to the accelerator the host provides, CUDA or Intel XPU among them, and to CPU on a host without one.

## Launch

Start the forced-alignment worker on GPU 0 and wait until `curl http://127.0.0.1:8010/health` answers `{"status":"ready"}`:

```bash
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:0 --language English --port 8010
```

Then start the cascade from the repository root with the prepared avatar:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu/launch.yaml \
  --speech_video.factory.avatar_dir /path/to/prepared/avatar --enable-realtime --port 8765
```

The one-GPU profile keeps the default sequential policy and starts `asr` → `tts` → `chat`, reusing a service already answering on its port, then the cascade. The two-GPU profile opts into `gpu_aware`, with `chat` on GPU 0 and `asr`/`tts` on GPU 1. Chat and ASR may start concurrently; TTS waits for ASR's HTTP 200 response from `/v1/models`. The native MuseTalk `speech_video` stage initializes after every external service reaches that readiness boundary. Each `--mem-fraction-static` is a share of the GPU memory still free when its service starts, so the memory above holds only for this order, after the alignment worker. If you start the services yourself, start `asr` before `tts` when they share GPU 1.

On a shared machine, start both commands with `CUDA_VISIBLE_DEVICES` set to your GPU. The worker's `cuda:0`, the stage's `gpu: 0` and each service's `CUDA_VISIBLE_DEVICES: "0"` count into that list, so the worker, the stage and the services the server starts all run on that GPU. A service already answering on its port is reused on the GPU it was started with.

During initialization the `speech_video` stage compiles the MuseTalk UNet and VAE decoder with `torch.compile` and renders four warm-up chunks. A compile cache filled on GPU 1 does not serve GPU 0. To run without the alignment worker, append `--session_nodes.aligner.method asr --session_nodes.aligner.alignment_url ""`.

On 2× H100, start the alignment worker with `--device cuda:1`, then serve `examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk/launch.yaml` with the same arguments. That GPU-aware profile starts `chat` and `asr` concurrently; `tts` waits for ASR's `/v1/models` readiness while `chat` may still be starting.

Check readiness in another terminal:

```bash
curl -fS http://127.0.0.1:8765/v1/realtime/capabilities
```

The server is ready when the response contains `"interaction":"turn_based"` and lists the `jpeg_frame` port under `plugin_output_ports`.

## Talk to the avatar

Start the cascade playground against the server:

```bash
python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090
```

Once the terminal prints `Running on`, open <http://localhost:8090> and click **Start talking**. If the server is remote, first run `ssh -N -L 8090:127.0.0.1:8090 USER@SERVER` on your own machine; open the page through `localhost`, or the browser will not grant microphone access.

The playground displays the `jpeg_frame` stream in place of the orb. It briefly buffers each reply's audio to keep it in sync with the avatar's lips. If you interrupt, the playground stops the audio and discards the remaining frames of the reply. The avatar's mouth closes.

### Animate the avatar while listening

By default, the avatar stays still between replies (`idle_mode: hold`). To show natural movements such as blinks and head turns, prepare the avatar from a short video of someone listening with their mouth closed. Add `--speech_video.factory.idle_mode loop` to the `sgl-omni serve` command. If you prepare the avatar from a single image, it stays still between replies in either mode.

In loop mode, the video plays forward and backward at 25 fps as the server receives microphone audio. Each session has its own playback position. When the agent replies, MuseTalk continues from the current pose and fades in the lip movements over the first three frames.

The stage encodes the video frames as JPEGs once at startup and shares them across sessions. Loop mode uses additional host memory and network bandwidth, but idle playback requires no model inference.

## Stage options

Set these under `stages.speech_video` in `launch.yaml`, or on the command line as `--speech_video.factory.<option>` and `--speech_video.gpu`:

| Option | Default | Bundled profiles | Effect |
|---|---|---|---|
| `avatar_dir` | required | none | The prepared avatar directory. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `idle_mode` | `hold` | `hold` | `hold` keeps the last frame on screen. `loop` plays the prepared video between replies. |
| `chunk_ms` | `200` | `200` | Audio per render call; a whole number of 40 ms frames. |
| `render_lead_ms` | `chunk_ms` | `80` | How far past the current frame a reply starts, which gives its first chunk time to render. |
| `tail_ms` | `0` | `200` | How long to keep rendering after a reply so the mouth closes before idle playback resumes. |
| `width`, `height` | `512`, `512` | `512`, `512` | Output frame size; the avatar scaled to `width` must be `height` high. |
| `max_open_sessions` | `1` | `1` | Sessions the stage holds; its one renderer draws one chunk at a time. |
| `gpu` | `0` | `0`, or `1` in the two-GPU profile | GPU of the stage process. |

The `jpeg_frame` port advertises `reply_media_wait_ms = chunk_ms + 80 + render_lead_ms` (360 ms in both bundled profiles), how long after a reply's first audio its first frame is due when that audio arrives in real time; the playground holds a reply's audio at most that long.

## Performance

### Historical H100 startup

These are pre-GPU-aware H100 measurements, not current startup expectations. In two one-GPU starts, the three services started sequentially before the server reused them; they were ready 441 s and 446 s after service launch, against 431 s and 441 s for the two-GPU profile. With a warm compile cache, in either profile, the native stage was ready 19 to 22 s after it took its GPU and the cascade 67 to 71 s after the services. Because a cache filled on GPU 1 does not serve GPU 0, the first one-GPU start after the two-GPU profile took 81 s for the stage and 130 s for the cascade.

### Serving performance on H100

Measured on 2× H100, before the profiles set `pause_duration_ms` to 300, in one job that started each profile twice on fresh services, in the order two-GPU, one-GPU, one-GPU, two-GPU, with one Session of eight turns at a time. The one-GPU profile left GPU 1 idle. Reply times count from the end of the user's speech, over 32 turns per profile, and include the 800 ms of silence the benchmark client set for the server's voice activity detection. Frame times leave out the replies that the stage queued behind the previous reply's frames. The benchmark client causes that queueing, because it sends no audio while it waits for a reply. Render times cover every chunk the stage rendered:

| Metric | One-GPU profile | Two-GPU profile |
|---|---|---|
| First reply audio | p50 1090 ms, p90 1157 ms | p50 1082 ms, p90 1150 ms |
| First frame after the reply's first audio | p50 99 ms, p90 104 ms, 25 turns | p50 76.5 ms, p90 102 ms, 26 turns |
| Render time of a reply's first 200 ms chunk (5 frames) | p50 57.6 ms, p95 73.8 ms, max 78.6 ms, 84 chunks | p50 56.4 ms, p95 65.8 ms, max 69.4 ms, 82 chunks |
| Render time of a later 200 ms chunk | p50 45.1 ms, p95 60.5 ms, max 87.4 ms, 1384 chunks | p50 43.0 ms, p95 58.4 ms, max 67.3 ms, 1429 chunks |

In a later run that alternated the two settings, the pause brought the two-GPU profile's first audio from p50 1065 to 924 ms ({ref}`Full-Duplex Guide <inkling-2-mini-the-default-chat-model>`). At p50, the profiles differed by 8 ms in first audio and by 22.5 ms in the first frame's lag, less than the 37 ms and 27 ms between the two starts of the one-GPU profile. On the shared GPU the slowest renders were slower. Six of the 84 first chunks took more than 70 ms, against none of the 82 on the two-GPU profile, and the slowest, at 78.6 ms, stayed under the 80 ms `render_lead_ms`.

## Troubleshooting

- **Startup fails without an avatar.** `avatar_dir` has no default; without `--speech_video.factory.avatar_dir`, the server stops before it starts a service and the error names `factory.avatar_dir`.
- **Startup fails on the avatar's size.** The stage scales the avatar to `width` and keeps the portrait's aspect ratio, so the portrait's height at that width must round to `height`. Both are 512 by default. The server stops before it starts a service, and the error gives the avatar's size at that width. Prepare the avatar from a square portrait.
- **A Session ends with an error.** An error while rendering or publishing a chunk fails that chunk's Session; the stage keeps serving its other Sessions. Check the server log for the exception.
- **A second conversation is refused.** Each bundled profile serves one Session at a time (`max_open_sessions: 1`), so a second Session is rejected with `admission_rejected` while the first is open. Close the first conversation before starting another.
