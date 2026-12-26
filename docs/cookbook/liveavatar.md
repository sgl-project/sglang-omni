# Live Avatar

[Live Avatar](https://github.com/Alibaba-Quark/LiveAvatar) turns speech into a talking-head video of one reference picture, block by block and without an end. It is Wan2.2-S2V-14B with the Live Avatar LoRA, distilled to four denoising steps and run causally, each 480 ms block attending to the blocks before it. In SGLang-Omni it runs in process as the `liveavatar` stage of a streaming cascade: the stage reads the agent's reply audio and publishes one JPEG per frame at 25 fps on the `jpeg_frame` port.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> liveavatar (Live Avatar) -> jpeg_frame
```

The Live Avatar code and LoRA (`Quark-Vision/Live-Avatar`) and the Wan2.2-S2V-14B weights are released under the Apache 2.0 license, as are the wav2vec2 and UMT5 encoders the stage loads; the authors describe the project as a research preview. Cite the authors' paper ([arXiv:2512.04677](https://arxiv.org/abs/2512.04677)) when you use the model.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md).

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-liveavatar` runs on 7× H100:

| GPU | Runs |
|---|---|
| GPUs 0–3 | The `liveavatar` stage's DiT, its 40 attention heads split over the four GPUs |
| GPU 4 | The `liveavatar` stage's VAE decoder and JPEG encoder |
| GPU 5 | Inkling-2-Mini (`chat`, port 8003) |
| GPU 6 | Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005), the alignment worker |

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
hf download Wan-AI/Wan2.2-S2V-14B --revision dab4e9c55bbe4c8c4d03db1c2c98c7f0ac9c454b --include "diffusion_pytorch_model*" --include "models_t5_umt5-xxl-enc-bf16.pth" --include "google/umt5-xxl/*" --include "wav2vec2-large-xlsr-53-english/config.json" --include "wav2vec2-large-xlsr-53-english/preprocessor_config.json" --include "wav2vec2-large-xlsr-53-english/model.safetensors"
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

Then start the cascade from the repository root with a reference picture and a prompt that describes it. The picture is turned upright by its EXIF orientation, scaled by its short side and cropped at its center to the frame size, which keeps the picture's shape within the authors' real-time area of 720 × 400 in multiples of 64, as their `--size 720*400` does: 384 × 704 for a 9:16 portrait, 704 × 384 for a 16:9 landscape and 512 × 512 for a square:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-liveavatar/launch.yaml \
  --liveavatar.factory.image /path/to/portrait.jpg \
  --liveavatar.factory.prompt "A woman with silver hair in a white dress speaks warmly to the camera in a bright living room." \
  --enable-realtime --port 8765
```

The server starts the `chat`, `asr` and `tts` services, those on different GPUs at the same time, reusing a service already answering on its port, then the cascade. The `liveavatar` stage starts one process per GPU, loads the weights, encodes the prompt and the picture, fills the attention sink, compiles the DiT and the decoder with `torch.compile` and renders two warm-up Sessions. To run without the alignment worker, append `--session_nodes.aligner.method asr --session_nodes.aligner.alignment_url ""`.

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

The playground draws the `jpeg_frame` stream in place of the orb. While the agent is silent the picture holds; when a reply starts, the page holds the reply's audio until its first frame is due, so voice and mouth start together. Speak over a reply to interrupt it: the audio stops, the reply's frames the page has not shown are dropped, and the picture holds. The model cannot go back to the cut, so the stage goes on from the first frame that can still arrive in time, and the mouth closes there. That picture continues the last block the model rendered, which the page may not have shown, so it can jump.

## Stage options

Set these under `stages.liveavatar` in `launch.yaml`, or on the command line as `--liveavatar.factory.<option>`:

| Option | Default | Bundled profile | Effect |
|---|---|---|---|
| `image` | required | none | The reference picture. |
| `prompt` | required | none | What the video shows, as the authors' examples word it. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `width`, `height` | from the picture | from the picture | Frame size, multiples of 64, given together; without them the picture's shape is fitted into 720 × 400. |
| `render_lead_ms` | `1600` | `1600` | How far past the current frame a reply starts, which covers a block's time through the GPUs. |
| `tail_ms` | `0` | `480` | Rendering continues this long after a reply so the mouth closes before the picture holds. |
| `fp8` | `true` | `true` | Runs the DiT's linear layers in FP8, as the authors' real-time scripts do; `false` keeps them in bf16. |
| `prime_session` | `true` | `true` | Renders five silent blocks when a Session opens, so the slower block that refills the attention sink is past before the first reply. |
| `seed` | `420` | `420` | Seeds each clip's noise and the reference distances, as the authors' `--base_seed`; their real-time scripts pass 420. |

A Session can bring its own avatar, fixed for the Session: `session.sglang.avatar` in its first `session.update` over `/v1/realtime`, or `avatar` in the `params` of its open frame over `/v1/session`, with the fields and limits the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#streaming-cascade) lists. It takes `image`, framed as the stage's picture is at the stage's frame size; `prompt`, which should describe that picture; and `seed`. A field it leaves out is the stage's. The stage encodes a Session's own picture and prompt and fills the attention sink from them when the Session opens, so its first reply can come that much later; a new prompt takes longer than a new picture.

`runtime_gpu_ids` lists the stage's GPUs: the last decodes and the others split the DiT's 40 attention heads, so their number divides 40. A block starts rendering `render_lead_ms` before its first frame is due, so the stage renders up to 480 ms plus `render_lead_ms` ahead of the user's audio where the pipeline's `max_output_lead_ms` is less. The `jpeg_frame` port advertises `reply_media_wait_ms = 480 + 240 + render_lead_ms` (2320 ms in the bundled profile), the latest time a reply's first frame is due; the playground holds a reply's audio at most that long.

## Troubleshooting

- **The server refuses to start without a picture or a prompt.** `image` and `prompt` have no default, and the server checks them, `speech_sample_rate_hz`, the picture's file and the number of `runtime_gpu_ids` before it starts any service.
- **The stage takes long to start.** Loading 14B parameters on every GPU and compiling take minutes on a first start; the weights should already be in the Hugging Face cache, and `SGLANG_OMNI_STARTUP_TIMEOUT` raises the launcher's 600 s limit between startup steps.
- **The picture stops when the client stops sending audio.** The stage's clock is the user's audio, so a client that stops streaming its microphone stops the frames, and a reply that arrives afterwards is not drawn; keep sending audio, silence included, for as long as the conversation is open.
- **The stage exits when one of its GPUs fails.** The model spans every GPU of `runtime_gpu_ids`, so the stage process ends when one GPU's process fails a step or exits; its log names the GPU process and the error. Restart the server.
- **A second conversation is refused.** The stage serves one Session at a time, so a second Session is rejected with `admission_rejected` while the first is open.
