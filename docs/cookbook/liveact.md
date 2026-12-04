# SoulX-LiveAct

[SoulX-LiveAct](https://github.com/Soul-AILab/SoulX-LiveAct) animates one portrait from speech with an autoregressive video diffusion model, an audio-driven Wan2.1 I2V 14B that keeps a KV cache and a compressed memory of the frames before. In SGLang-Omni it runs in process as the `liveact` stage of a streaming cascade: the stage reads the agent's reply audio and publishes one JPEG per frame at 20 fps on the `jpeg_frame` port, in chunks of 1.6 s.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> speech_video (SoulX-LiveAct) -> jpeg_frame
```

The [LiveAct weights](https://huggingface.co/Soul-AILab/LiveAct) are released under the Apache-2.0 license, as are the Wan2.1 weights they build on; the [chinese-wav2vec2-base](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base) audio encoder is MIT. The authors' code repository has no license file; SGLang-Omni implements the model itself and runs none of that code. Cite the authors' report ([arXiv:2603.11746](https://arxiv.org/abs/2603.11746)) when you use the model.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md). LiveAct needs no other package.

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-liveact` runs on 4× H100:

| GPU | Runs | Measured memory |
|---|---|---|
| GPU 0 | Inkling-2-Mini (`chat`, port 8003) | 67.2 GB |
| GPU 1 | Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005) | 23.5 GB |
| GPUs 2 and 3 | the `liveact` stage at 416x720, its attention heads split over the two GPUs | 61.0 GB on GPU 2 |

Build the Inkling-2-Mini venv once and download the cascade checkpoints, as in the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#streaming-cascade), and the LiveAct weights:

```bash
examples/streaming_cascade/inkling_chat_service.sh install
hf download thinkingmachines/Inkling-2-Mini --revision b85c3cfa615fc413cc9af3379f491b963f3b586a
hf download Qwen/Qwen3-ASR-1.7B
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
hf download Qwen/Qwen3-ForcedAligner-0.6B
hf download Soul-AILab/LiveAct --revision 1bcdef1d8941edf2a9a6e1d21f5657f0a69fcd37 --exclude "assets/*"
hf download TencentGameMate/chinese-wav2vec2-base --revision 3991242c806928916fff4a8c0e4f76acf661b743 --exclude "*.pt"
```

The profile's `aligner` node uses a forced-alignment worker on port 8010, which runs from a venv of its own:

```bash
uv venv aligner-venv -p 3.12
uv pip install --python aligner-venv/bin/python qwen-asr fastapi uvicorn regex httpx msgpack msgspec numpy pydantic websockets
```

## Launch

Start the forced-alignment worker on GPU 1 and wait until `curl http://127.0.0.1:8010/health` answers `{"status":"ready"}`:

```bash
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:1 --language English --port 8010
```

Then start the cascade from the repository root with a portrait image; the stage crops it to the frame size around its center:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-liveact/launch.yaml \
  --liveact.factory.image /path/to/portrait.png --enable-realtime --port 8765
```

The server starts the `chat`, `asr` and `tts` services in order, reusing a service already answering on its port, then the cascade. The `liveact` stage loads the model, encodes the prompt and the portrait once, compiles the transformer with `torch.compile` and renders three warm-up chunks; it was ready in about 3 minutes with a warm compile cache and about 15 minutes cold. To run without the alignment worker, append `--session_nodes.aligner.method asr --session_nodes.aligner.alignment_url ""`.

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

The playground draws the `jpeg_frame` stream in place of the orb. While the agent is silent the portrait holds its last picture; when a reply starts, the page holds the reply's audio until its first frame is due, so voice and mouth start together. Speak over a reply to interrupt it: the audio stops, the reply's frames the page has not shown are dropped, and the frames rendered past the cut close the mouth.

## Stage options

Set these under `stages.liveact` in `launch.yaml`, or on the command line as `--liveact.factory.<option>` and `--liveact.gpu`:

| Option | Default | Bundled profile | Effect |
|---|---|---|---|
| `image` | required | none | The portrait; it is scaled to cover `width` x `height` and cropped around its center. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `prompt` | `一个人在说话` | default | The text prompt, encoded once at start. |
| `render_lead_ms` | `1600` | `1200` | How far past the current frame a reply starts, which gives its first chunk time to render. |
| `tail_ms` | `0` | `400` | Rendering continues this long after a reply so the mouth closes before the picture holds. |
| `width`, `height` | `416`, `720` | `416`, `720` | Output frame size, multiples of 16; the authors use 416x720 and 512x512. |
| `gpu` | `0` | `2` | GPU of the stage process. |
| `runtime_gpu_ids` | the stage GPU | `[2, 3]` | GPUs the transformer splits its attention heads over, starting with `gpu`, with `allow_child_processes: true`; the heads (40) must divide among them. |

The pipeline option `max_output_lead_ms` (2800 in the bundled profile) bounds how far ahead of real time a reply's audio is delivered and its chunks render; a 1.6 s chunk needs it above the chunk plus its render time. The `jpeg_frame` port advertises `reply_media_wait_ms = 1600 + 100 + render_lead_ms` (2900 ms in the bundled profile), the latest time a reply's first frame is due; the playground holds a reply's audio at most that long.

## Performance

Measured on H100s with the stage alone over the authors' example speech, after warm-up:

| Layout | Render time per 1.6 s chunk, p50 / p95 | A Session's first chunk | Memory |
|---|---|---|---|
| Two GPUs, 416x720 (bundled profile) | 1189 / 1196 ms | 1127 ms | 61.0 GB on the first GPU |
| One GPU, 512x512 | 1742 / 1748 ms | 2610 ms | 65.2 GB |

Two GPUs render 416x720 at 1.35x real time: the transformer, its linear layers in FP8 on Hopper, takes 1020 ms of a chunk, and the VAE decoder, each GPU decoding half the rows, 154 ms. Where a copy of the first block's caches fits, as on two GPUs, every Session starts from that block rendered once on silence at startup, so its first chunk takes one block. One GPU renders at 0.92x real time, so its frames fall behind the voice.

## Troubleshooting

- **Startup fails without an image.** `image` has no default; without `--liveact.factory.image`, the `liveact` stage fails to start and the error names the missing argument.
- **The stage runs out of memory.** The model takes about 38 GB and its KV cache about 35 GB at 512x512 and 40 GB at 416x720, so 416x720 does not fit one 80 GB GPU.
- **A second conversation is refused.** The stage holds one Session, since the model's caches hold one, so a second Session is rejected with `admission_rejected` while the first is open.
