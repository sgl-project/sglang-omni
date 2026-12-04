# MuseTalk

[MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk) animates a prepared portrait's mouth from speech audio. In SGLang-Omni it runs in process as the `speech_video` stage of a streaming cascade: the stage reads the agent's reply audio and publishes one JPEG per frame at 25 fps on the `jpeg_frame` port.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> speech_video (MuseTalk 1.5) -> jpeg_frame
```

MuseTalk is released under the MIT license. The BiSeNet face-parsing weights used to prepare an avatar were trained on CelebAMask-HQ and are for non-commercial research only.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md).

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu` runs the cascade and every model on one H100 80 GB. GPU memory peaks while the `speech_video` stage starts:

| Process | Port | Memory at the peak |
|---|---|---|
| Forced-alignment worker | 8010 | 2.5 GiB |
| Qwen3-ASR-1.7B (`asr`) | 8002 | 8.3 GiB |
| Qwen3-TTS-12Hz-1.7B-Base (`tts`) | 8005 | 13.8 GiB |
| Inkling-2-Mini (`chat`) | 8003 | 39.0 GiB |
| The cascade, with the `speech_video` stage | 8765 | 7.1 GiB |
| Total on GPU 0 | | 70.8 GiB of 79.6 GiB, leaving 8.9 GiB free |

The speech models get the same memory as on GPU 1 of the two-GPU profile below. Inkling-2-Mini gets less, so its KV cache holds 291,706 tokens against 780,367 on a GPU of its own. Both profiles serve one Session at a time.

The profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk` runs the same cascade on 2× H100 and gives Inkling-2-Mini a GPU of its own:

| GPU | Runs | Memory at the peak |
|---|---|---|
| GPU 0 | Inkling-2-Mini (`chat`, port 8003) | 65.1 GiB |
| GPU 1 | The forced-alignment worker (port 8010), Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005), the `speech_video` stage | 31.4 GiB, of which 6.8 GiB is the stage |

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

The MuseTalk, VAE, Whisper-tiny, face detector, landmark and face-parsing weights download from Hugging Face on first use. One portrait image took about 24 s on one H100. The directory holds `full_imgs/`, `mask/`, `coords.pkl`, `mask_coords.pkl` and `latents.pt`. Add `--device` to choose the torch device; it defaults to CUDA when available.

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

The server starts the `asr`, `tts` and `chat` services in that order, reusing a service already answering on its port, then the cascade. Each `--mem-fraction-static` is a share of the GPU memory still free when its service starts, so the memory above holds only for this order, after the alignment worker. If you start the services yourself, start them in the same order.

The three services were ready 441 s after the server started, against 431 s for the two-GPU profile on 2× H100. The `speech_video` stage compiles the MuseTalk UNet and VAE decoder with `torch.compile` and renders four warm-up chunks; it was ready in about 11 s with a warm compile cache and about 47 s cold. To run without the alignment worker, append `--session_nodes.aligner.method asr --session_nodes.aligner.alignment_url ""`.

On 2× H100, start the alignment worker with `--device cuda:1`, then serve `examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk/launch.yaml` with the same arguments. That profile starts `chat` before `asr` and `tts`.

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

The playground draws the `jpeg_frame` stream in place of the orb. While the agent is silent the portrait holds its idle picture; when a reply starts, the page holds the reply's audio until its first frame is due, so voice and mouth start together. Speak over a reply to interrupt it: the audio stops, the reply's frames the page has not shown are dropped, and the frames rendered past the cut close the mouth.

## Stage options

Set these under `stages.speech_video` in `launch.yaml`, or on the command line as `--speech_video.factory.<option>` and `--speech_video.gpu`:

| Option | Default | Bundled profiles | Effect |
|---|---|---|---|
| `avatar_dir` | required | none | The prepared avatar directory. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `chunk_ms` | `200` | `200` | Audio per render call; a whole number of 40 ms frames. |
| `render_lead_ms` | `chunk_ms` | `80` | How far past the current frame a reply starts, which gives its first chunk time to render. |
| `tail_ms` | `0` | `200` | Rendering continues this long after a reply so the mouth closes before the picture holds. |
| `width`, `height` | `512`, `512` | `512`, `512` | Output frame size; the avatar scaled to `width` must be `height` high. |
| `max_open_sessions` | `1` | `1` | Sessions the stage holds; its one renderer draws one chunk at a time. |
| `gpu` | `0` | `0`, or `1` in the two-GPU profile | GPU of the stage process. |

The `jpeg_frame` port advertises `reply_media_wait_ms = chunk_ms + 80 + render_lead_ms` (360 ms in both bundled profiles), the latest time a reply's first frame is due; the playground holds a reply's audio at most that long.

## Performance

Measured on 2× H100 with the two-GPU profile, the `speech_video` stage sharing GPU 1 with ASR and TTS:

| Metric | Value |
|---|---|
| Render time per 200 ms chunk (5 frames) | p50 31 ms, p95 48 ms, max 50 ms |
| First frame after the reply's first audio | 50–86 ms |

## Troubleshooting

- **Startup fails without an avatar.** `avatar_dir` has no default; without `--speech_video.factory.avatar_dir`, the `speech_video` stage fails to start and the error names the missing argument.
- **A Session ends with an error.** An error while rendering or publishing a chunk fails that chunk's Session; the stage keeps serving its other Sessions. Check the server log for the exception.
- **A second conversation is refused.** Each bundled profile serves one Session at a time (`max_open_sessions: 1`), so a second Session is rejected with `admission_rejected` while the first is open. Close the first conversation before starting another.
