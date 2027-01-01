# FlashHead

[SoulX-FlashHead](https://github.com/Soul-AILab/SoulX-FlashHead) Lite animates a talking head from one portrait image and speech audio. In SGLang-Omni it runs in process as the `flashhead` stage of a streaming cascade: the stage reads the agent's reply audio and publishes one JPEG per frame at 25 fps on the `jpeg_frame` port.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> speech_video (FlashHead Lite) -> jpeg_frame
```

The SoulX-FlashHead code and transformer weights are released under the Apache 2.0 license. The Lite model decodes with the LTX-Video 0.9 VAE, which is under OpenRAIL-M, so its use restrictions apply to the Lite model; wav2vec2-base-960h is under Apache 2.0.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md).

For Intel GPUs, follow the [FlashHead XPU recipe](../other_platforms/installation_xpu.md#flashhead-avatar-rendering-stage-single-xpu).

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-flashhead` runs on 2× H100:

| GPU | Runs | Measured memory |
|---|---|---|
| GPU 0 | Inkling-2-Mini (`chat`, port 8003) | 64.4 GB |
| GPU 1 | Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005), the `flashhead` stage | 31.1 GB, of which 8.0 GB is the stage, and 2.6 GB for the alignment worker |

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

## Choose a portrait

FlashHead needs no preparation step: the stage takes one portrait image, scales it to cover 512×512 and crops the center. Use a front-facing head-and-shoulders picture whose face fills most of the frame. A picture with a transparent background shows the color stored under it, usually black, so flatten it first. The FlashHead Lite transformer, the LTX-Video VAE and the wav2vec2 weights download from Hugging Face on first start.

## Launch

Start the forced-alignment worker on GPU 1 and wait until `curl http://127.0.0.1:8010/health` answers `{"status":"ready"}`:

```bash
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:1 --language English --port 8010
```

Then start the cascade from the repository root with the portrait:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-flashhead/launch.yaml \
  --flashhead.factory.portrait /path/to/portrait.png --enable-realtime --port 8765
```

The server starts the `chat`, `asr` and `tts` services in order, reusing a service already answering on its port, then the cascade. The `flashhead` stage compiles the transformer and the VAE with `torch.compile`, replayed as CUDA graphs, and renders two warm-up chunks; the warm-up took about 10 s with a warm compile cache and about 80 s cold. To run without the alignment worker, append `--session_nodes.aligner.method asr --session_nodes.aligner.alignment_url ""`.

Check readiness in another terminal:

```bash
curl -fS http://127.0.0.1:8765/v1/realtime/capabilities
```

The server is ready when the response contains `"interaction":"turn_based"` and lists the `jpeg_frame` port under `plugin_output_ports`.

### Choose a portrait for one Session

Keep the launch portrait as the default. To animate a different person on the same server, include this fragment in the first `session.update` on `/v1/realtime`:

```json
{
  "session": {
    "sglang": {
      "avatar": {
        "image": {"media_type": "image/png", "data": "<base64>"},
        "seed": 0
      }
    }
  }
}
```

On `/v1/session`, put the same `avatar` in the open frame's `params`. The image can be a PNG or JPEG up to 8 MiB and 50 megapixels, with an aspect ratio between 1:4 and 4:1. The Session shows the center crop before the first reply. Encoding a custom portrait can delay the first chunk.

Both fields are optional and fixed for the Session. Setting only `seed` changes the diffusion noise and reuses the launch portrait's encoding. The default seed is 42. FlashHead accepts no `prompt`.

## Talk to the avatar

Start the cascade playground against the server:

```bash
python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090
```

Once the terminal prints `Running on`, open <http://localhost:8090> and click **Start talking**. If the server is remote, first run `ssh -N -L 8090:127.0.0.1:8090 USER@SERVER` on your own machine; open the page through `localhost`, or the browser will not grant microphone access.

The playground draws the `jpeg_frame` stream in place of the orb. Before the first reply the page shows the portrait, and after each reply it holds the last frame rendered; when a reply starts, the page holds the reply's audio until its first frame is due, so voice and mouth start together. Speak over a reply to interrupt it: the audio stops, the reply's frames the page has not shown are dropped, and the stage renders the chunk under the cut again with the reply ended there, so the mouth closes within 0.2 s.

## Stage options

Set these under `stages.flashhead` in `launch.yaml`, or on the command line as `--flashhead.factory.<option>` and `--flashhead.gpu`:

| Option | Default | Bundled profile | Effect |
|---|---|---|---|
| `portrait` | required | none | The portrait image. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `render_lead_ms` | `960` | `350` | How far past the current frame a reply starts, which gives its first chunk time to render. |
| `tail_ms` | `0` | `200` | Rendering continues at least this long after a reply, to the end of the chunk that time falls in, so the mouth closes before the picture holds. |
| `max_open_sessions` | `1` | `2` | Sessions the stage holds; its one renderer draws one chunk at a time. |
| `gpu` | `0` | `1` | GPU of the stage process. |

The output is 512×512, rendered 960 ms at a time: FlashHead Lite generates 33 frames per call, the first 9 of them the previous chunk's last frames. The `jpeg_frame` port advertises `reply_media_wait_ms = 960 + render_lead_ms` (1310 ms in the bundled profile), how long after a reply's first audio its first frame is due when that audio arrives in real time; the playground holds a reply's audio at most that long.

## Performance

Measured on 2× H200 with the bundled profile, the `flashhead` stage sharing GPU 1 with ASR and TTS:

| Metric | Value |
|---|---|
| Render time per 960 ms chunk (24 frames) after a reply's first | p50 77 ms, p95 82 ms; 3 of 74 chunks took 187 to 310 ms beside TTS |
| Render time of a reply's first chunk, beside TTS | p50 109 ms, max 359 ms |
| First frame after the reply's first audio | 0.13 to 0.25 s for a one-sentence reply, 0.34 to 0.43 s for a 20 s reply |
| Picture held after an interruption | 0.08 to 0.19 s |
| One Session, frames late against the reply's voice | none |
| Two Sessions whose 20 s replies start together | 0 to 6 of a reply's frames up to 0.20 s late |
| Three and four Sessions whose 20 s replies start together | frames up to 0.53 s and 0.86 s late through the reply |

## Intel CPU

The stage holds no accelerator code of its own and takes its device from the platform layer, so the [CPU installation](../other_platforms/installation_cpu.md) runs the FlashHead Lite transformer, the LTX-Video VAE and wav2vec2 on CPU with no stage option to change. The Docker image already carries `diffusers`, which the VAE is loaded through, from its SGLang CPU base; the manual install builds SGLang without the `diffusion` extra that pins it, so add it there. It declares no torch dependency, so it cannot replace the CPU build:

```bash
pip install diffusers==0.37.0
```

There is no CPU launch path yet: the bundled profile's chat, ASR and TTS services need an accelerator, and the cascade refuses a profile whose only node is `speech_video`, so `sgl-omni serve` cannot start the stage on its own. The numbers below come from driving the stage in process through its own factory and session hooks, with a portrait and one recorded reply.

A chunk takes far longer on CPU than the 960 ms of speech it covers, so a reply's frames arrive long after its voice, and the realtime cascade and the playground need an accelerator. Measured on one 2-socket Intel Xeon 6980P (256 cores, AMX bf16) with torch 2.14.0+cpu, the host shared with other jobs:

| Metric | Value |
|---|---|
| Weights read from the Hugging Face cache | 8.2 GB |
| Model load | 2.7 s |
| Warm-up, the stage's two chunks, warm `torch.compile` cache | 84 s |
| Warm-up, cold `torch.compile` cache | 168 s |
| Render time per 960 ms chunk (24 frames), after a run's first | 24.2 to 38.8 s observed, median 27 to 35 s |
| Peak resident memory of the stage | 10.8 GB |

`torch.compile` earns its warm-up on CPU as well, where only the graph replay `reduce-overhead` asks for goes unused: interleaved runs of four chunks each measured a median 27 to 35 s per chunk compiled against 43 to 49 s eager.

## Troubleshooting

- **Startup fails without a portrait.** `portrait` has no default; without `--flashhead.factory.portrait`, the `flashhead` stage fails to start and the error names the missing argument.
- **A Session ends with an error.** An error while rendering or publishing a chunk fails that chunk's Session and the stage logs its traceback; the stage keeps serving its other Sessions. After a CUDA error every Session fails, and the server needs a restart.
- **A third conversation is refused.** The bundled profile serves two Sessions at a time (`max_open_sessions: 2`), so a third Session is rejected with `admission_rejected` while two are open. More Sessions fit with a larger `max_open_sessions`, but their replies' frames arrive late when replies overlap, as the performance table shows.
