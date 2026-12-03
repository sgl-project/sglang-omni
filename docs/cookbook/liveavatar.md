# Live Avatar

[Live Avatar](https://github.com/Alibaba-Quark/LiveAvatar) turns speech into a talking-head video of one reference picture, block by block and without an end. It is Wan2.2-S2V-14B with the Live Avatar LoRA, distilled to four denoising steps and run causally, each 480 ms block attending to the blocks before it. In SGLang-Omni it runs in process as the `liveavatar` stage of a streaming cascade: the stage reads the agent's reply audio and publishes one JPEG per frame at 25 fps on the `jpeg_frame` port.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> liveavatar (Live Avatar) -> jpeg_frame
```

The Live Avatar code and LoRA (`Quark-Vision/Live-Avatar`) and the Wan2.2-S2V-14B weights are released under the Apache 2.0 license, as are the wav2vec2 and UMT5 encoders the stage loads; the authors describe the project as a research preview.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md).

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-liveavatar` runs on 7× H100:

| GPU | Runs | Measured memory |
|---|---|---|
| GPUs 0–3 | The `liveavatar` stage's DiT, its 40 attention heads split over the four GPUs | 39.1 GB each, 40.6 GB on GPU 0 with wav2vec2 |
| GPU 4 | The `liveavatar` stage's VAE decoder and JPEG encoder | 8.9 GB |
| GPU 5 | Inkling-2-Mini (`chat`, port 8003) | 66.3 GB |
| GPU 6 | Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005), the alignment worker | 25.3 GB |

Build the Inkling-2-Mini venv once and download the cascade checkpoints, as in the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#streaming-cascade):

```bash
examples/streaming_cascade/inkling_chat_service.sh install
hf download thinkingmachines/Inkling-2-Mini --revision b85c3cfa615fc413cc9af3379f491b963f3b586a
hf download Qwen/Qwen3-ASR-1.7B
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
hf download Qwen/Qwen3-ForcedAligner-0.6B
```

Download the Live Avatar weights, about 46 GB, before the first start, so the stage does not fetch them while it starts:

```bash
hf download Wan-AI/Wan2.2-S2V-14B --revision dab4e9c55bbe4c8c4d03db1c2c98c7f0ac9c454b --include "diffusion_pytorch_model*" "models_t5_umt5-xxl-enc-bf16.pth" "google/umt5-xxl/*" "wav2vec2-large-xlsr-53-english/config.json" "wav2vec2-large-xlsr-53-english/preprocessor_config.json" "wav2vec2-large-xlsr-53-english/model.safetensors"
hf download Quark-Vision/Live-Avatar --revision 92cdccd12a91e8a63767a7c821b7c75e51d5a172 liveavatar.safetensors
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --revision 0fad780a534b6463e45facd96134c9f345acfa5b --include "vae/*"
```

The profile's `aligner` node uses a forced-alignment worker on port 8010, which runs from a venv of its own:

```bash
uv venv aligner-venv -p 3.12
uv pip install --python aligner-venv/bin/python qwen-asr fastapi uvicorn regex httpx msgpack msgspec numpy pydantic websockets
```

## Launch

Start the forced-alignment worker on GPU 6 and wait until `curl http://127.0.0.1:8010/health` answers `{"status":"ready"}`:

```bash
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:6 --language English --port 8010
```

Then start the cascade from the repository root with a reference picture and a prompt that describes it. The picture is scaled by its short side and cropped at its center to `width` × `height`, 384 × 704 in the profile, the authors' real-time size for a portrait:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-liveavatar/launch.yaml \
  --liveavatar.factory.image /path/to/portrait.jpg \
  --liveavatar.factory.prompt "A woman with silver hair in a white dress speaks warmly to the camera in a bright living room." \
  --enable-realtime --port 8765
```

The server starts the `chat`, `asr` and `tts` services in order, reusing a service already answering on its port, then the cascade. The `liveavatar` stage starts one process per GPU, loads the weights, encodes the prompt and the picture, fills the attention sink, compiles the DiT and the decoder with `torch.compile` and renders two warm-up Sessions; on five H100s it loaded in about 80 s and warmed up in about 130 s with a warm compile cache.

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

The playground draws the `jpeg_frame` stream in place of the orb. While the agent is silent the picture holds; when a reply starts, the page holds the reply's audio until its first frame is due, so voice and mouth start together. Speak over a reply to interrupt it: the audio stops, the reply's frames the page has not shown are dropped, and the stage renders on from the next block past the cut, whose frames carry no reply.

## Stage options

Set these under `stages.liveavatar` in `launch.yaml`, or on the command line as `--liveavatar.factory.<option>`:

| Option | Default | Bundled profile | Effect |
|---|---|---|---|
| `image` | required | none | The reference picture. |
| `prompt` | required | none | What the video shows, as the authors' examples word it. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `width`, `height` | `384`, `704` | `384`, `704` | Frame size, multiples of 64. |
| `render_lead_ms` | `1600` | `1600` | How far past the current frame a reply starts, which covers a block's time through the GPUs. |
| `tail_ms` | `0` | `480` | Rendering continues this long after a reply so the mouth closes before the picture holds. |
| `prime_chunks` | `5` | `5` | Silent blocks a Session renders before its first reply, through the slow fifth block that refills the attention sink. |

`runtime_gpu_ids` lists the stage's GPUs: the last decodes and the others split the DiT's 40 attention heads, so their number divides 40. The pipeline's `max_output_lead_ms`, 1600 in the profile, must cover a block's 480 ms and its time through the GPUs, since a block is sent to the GPUs no earlier than that lead ahead of the user's audio. The `jpeg_frame` port advertises `reply_media_wait_ms = 480 + 240 + render_lead_ms` (2320 ms in the bundled profile), the latest time a reply's first frame is due; the playground holds a reply's audio at most that long.

## Performance

Measured on five H100s with the stage's layout, 70 s of speech fed one 480 ms block at a time:

| Metric | Value |
|---|---|
| Latency per block, from its audio to its 12 JPEGs | p50 469 ms, p95 471 ms |
| First block of a Session | 0.88 s |
| Throughput at full speed | 42.5 fps |
| Through the profile: a reply's first frame after its first audio | 1.53–1.70 s |
| Through the profile: a reply's audio held for its first frame | 1.65–1.82 s; none waited out `reply_media_wait_ms` |
| Through the profile: an interrupted reply's last frame | 0.07 s before the interrupt reached the client |
| The profile's start, all services and the stage with a cold compile cache | 970 s |

## Troubleshooting

- **Startup fails without a picture or a prompt.** `image` and `prompt` have no default; the `liveavatar` stage fails to start and the error names the missing argument.
- **The stage takes long to start.** Loading 14B parameters on every GPU and compiling take minutes on a first start; the weights should already be in the Hugging Face cache, and `SGLANG_OMNI_STARTUP_TIMEOUT` raises the launcher's 600 s limit between startup steps.
- **The picture stops when the client stops sending audio.** The stage's clock is the user's audio, so a client that stops streaming its microphone stops the frames, and a reply that arrives afterwards is not drawn; keep sending audio, silence included, for as long as the conversation is open.
- **A second conversation is refused.** The stage serves one Session at a time, so a second Session is rejected with `admission_rejected` while the first is open.
