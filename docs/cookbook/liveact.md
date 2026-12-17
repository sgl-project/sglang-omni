# SoulX-LiveAct

[SoulX-LiveAct](https://github.com/Soul-AILab/SoulX-LiveAct) animates one portrait from speech with an autoregressive video diffusion model, an audio-driven Wan2.1 I2V 14B that keeps a KV cache and a compressed memory of the frames before. In SGLang-Omni it runs in process as the `liveact` stage of a streaming cascade: the stage reads the agent's reply audio and publishes one JPEG per frame at 20 fps on the `jpeg_frame` port, in chunks of 1.6 s.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> speech_video (SoulX-LiveAct) -> jpeg_frame
```

The [LiveAct weights](https://huggingface.co/Soul-AILab/LiveAct) are released under the Apache-2.0 license, as are the Wan2.1 weights they build on; the [chinese-wav2vec2-base](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base) audio encoder is MIT. The authors' code repository has no license file; SGLang-Omni implements the model itself and runs none of that code. Cite the authors' report ([arXiv:2603.11746](https://arxiv.org/abs/2603.11746)) when you use the model.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md). LiveAct needs no other package.

For Intel GPUs, follow the [LiveAct XPU recipe](../other_platforms/installation_xpu.md#soulx-liveact-avatar-rendering-stage-two-xpus).

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-liveact` runs on 4× H100:

| GPU | Runs |
|---|---|
| GPU 0 | Inkling-2-Mini (`chat`, port 8003) |
| GPU 1 | Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005) |
| GPUs 2 and 3 | the `liveact` stage at 416x720, its attention heads split over the two GPUs |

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

The server starts the `chat`, `asr` and `tts` services, those on different GPUs at the same time, reusing a service already answering on its port, then the cascade. The `liveact` stage loads the model, encodes the prompt and the portrait once, compiles the transformer and the VAE decoder with `torch.compile`, and renders a warm-up Session's first block and two chunks; compiling takes minutes on a first start. To run without the alignment worker, append `--session_nodes.aligner.method asr --session_nodes.aligner.alignment_url ""`.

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

The playground draws the `jpeg_frame` stream in place of the orb. While the agent is silent the portrait holds its last picture; when a reply starts, the page holds the reply's audio until its first frame is due, so voice and mouth start together. Speak over a reply to interrupt it: the audio stops, the reply's frames the page has not shown are dropped, and the picture holds. The model cannot go back to the cut, so the stage renders its next 1.6 s from the first frame it can still deliver in time, and the mouth closes there. The picture holds for about `render_lead_ms`, and for a chunk's render time more when a chunk was being rendered at the cut: 1.3 to 2.3 s on two H100s. The picture after the cut continues the last chunk the model rendered, which the page may not have shown, so it can jump.

## Stage options

Set these under `stages.liveact` in `launch.yaml`, or on the command line as `--liveact.factory.<option>` and `--liveact.gpu`:

| Option | Default | Bundled profile | Effect |
|---|---|---|---|
| `image` | required | none | The portrait of a Session that sets none; it is scaled to cover `width` x `height` and cropped around its center. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `prompt` | `一个人在说话` | default | The text prompt of a Session that sets none, encoded at start. |
| `render_lead_ms` | `1600` | `1200` | How far past the current frame a reply starts, which gives its first chunk time to render. |
| `tail_ms` | `0` | `400` | Rendering continues this long after a reply so the mouth closes before the picture holds. |
| `width`, `height` | `416`, `720` | `416`, `720` | Output frame size, multiples of 16; the authors use 416x720 and 512x512. |
| `gpu` | `0` | `2` | GPU of the stage process. |
| `runtime_gpu_ids` | the stage GPU | `[2, 3]` | One or two GPUs, starting with `gpu`; on two, with `allow_child_processes: true`, the transformer splits its attention heads over them. |
| `fp8` | `true` | default | On H100 and H200, runs the transformer blocks' linear layers in FP8; on Intel XPU, keeps their weights in FP8 and multiplies in bf16; `false` keeps them in bf16. |
| `prime` | `true` | default | Runs a Session's first block on silence when the Session opens, so its first chunk runs one block; `false` runs it on the Session's first chunk, on the 1.05 s before it. The stage shows none of that block's frames, where the authors' `generate.py` shows its 21. |
| `t5_device` | `cpu` | default | Where the T5 text encoder lives; `gpu` keeps it on the stage GPU in bf16, about 11 GB more, and encodes a Session's new prompt well under a second instead of about 5 s on the CPU. |
| `clip_offload` | `false` | default | `true` keeps CLIP on the CPU and moves it to the GPU only to encode a Session's picture, about 1.1 GiB less GPU memory; a new picture takes slightly longer. |

A Session can bring its own avatar, fixed for the Session: `session.sglang.avatar` in its first `session.update` over `/v1/realtime`, or `avatar` in the `params` of its open frame over `/v1/session`. It takes `image`, a PNG or JPEG picture of at most 8 MiB and 50 megapixels whose longer side is at most 4 times its shorter side, as `{"media_type": "image/png", "data": "<base64>"}`, whose `data` may also be bytes over `/v1/session`, scaled to cover `width` x `height` and cropped around its center; `prompt`, the text prompt, at most 2000 characters; and `seed`, where the Session's noise starts, an integer from 0 to 2^64 - 1, 42 by default. A field it leaves out is the stage's. The `jpeg_frame` port lists the fields the stage takes under `avatar_settings`, and the capabilities list them too; the `liveact` stage takes all three. An avatar that breaks these rules is refused when the Session opens: over `/v1/realtime` the `session.update` gets an error, and over `/v1/session` the open fails. A Session with its own picture shows that picture, scaled and cropped as above, until its first reply. The stage encodes a Session's own picture and prompt when the Session opens, so its first chunk comes that much later; if the encoding fails, the Session fails with the error at its next audio, or at once when its first chunk was already taken.

The pipeline option `max_output_lead_ms` bounds how far ahead of real time a reply's audio is delivered and its chunks render; the stage renders a chunk from `render_lead_ms` before its first frame is due, so it raises its own bound for rendering to the chunk plus `render_lead_ms` where the pipeline's is less (2800 ms in the bundled profile, with `render_lead_ms` 1200). The `jpeg_frame` port advertises `reply_media_wait_ms = 1600 + 100 + render_lead_ms` (2900 ms in the bundled profile), how long after a reply's first audio its first frame is due when that audio arrives in real time; the playground holds a reply's audio at most that long.

## Troubleshooting

- **Startup fails without an image or a speech sample rate.** `image` and `speech_sample_rate_hz` have no default; without them, or with an image that is not a picture or is cut short, `sgl-omni serve` stops before it starts any service; a missing option's error names the stage, and a picture that does not decode fails with the decoder's error.
- **The stage runs out of memory.** The model and its KV cache grow with `width` and `height`; split the stage over two GPUs with `runtime_gpu_ids`, which halves the KV cache and the activations on each while both hold the weights, or lower `width` and `height`.
- **Frames arrive after their timestamps.** The stage starts a chunk's render `render_lead_ms` before its first frame is due, so the lead has to cover the chunk's render time with a margin, and the bundled 1200 is set for two GPUs. If frames arrive late, raise `render_lead_ms`; a reply's first frame then comes that much later. On one H100 at 448x448, 25 of 1216 frames arrived up to 0.05 s late with 1200 in one run and 0 of 1632 with 1400, where a reply's first frame came about 0.2 s later.
- **A second conversation is refused.** The stage holds one Session, since the model's caches hold one, so a second Session is refused while the first is open, over `/v1/realtime` with `admission_rejected`.
- **The stage process ends.** On two GPUs the model spans both, so a step that fails on one GPU, or a GPU's process that exits, ends the stage process; the server log has the traceback. Restart the server.
