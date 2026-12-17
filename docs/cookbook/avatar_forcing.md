# AvatarForcing (Kling)

[AvatarForcing](https://github.com/KlingAIResearch/AvatarForcing) ([arXiv:2603.14331](https://arxiv.org/abs/2603.14331)), from Kuaishou's Kling team, animates one portrait from speech with a streaming video diffusion model, a 1.3B student distilled on Wan2.1-T2V that denoises a sliding window of four blocks at once. In SGLang-Omni it runs in process as the `avatar_forcing` stage of a streaming cascade: the stage reads the agent's reply audio and publishes one JPEG per frame at 25 fps on the `jpeg_frame` port, and the head keeps moving while the agent is silent.

It is not KAIST's [Avatar Forcing](https://github.com/TaekyungKi/AvatarForcing) ([arXiv:2601.00664](https://arxiv.org/abs/2601.00664)), an unrelated model of the same name that also listens to the user. This one only speaks.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> speech_video (AvatarForcing) -> jpeg_frame
```

## License

Read the terms before you use this model. The AvatarForcing repository states two: its README says Apache 2.0, and its `LICENSE.txt` carries the terms of Tencent's RollingForcing, which allow academic use only and forbid commercial and production use. The [model card](https://huggingface.co/lycui/AvatarForcing) of the weights states no license. The other weights the stage loads are Wan2.1 and wav2vec2-base-960h, both Apache 2.0, and [TAEHV](https://github.com/madebyollin/taehv), MIT.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md). AvatarForcing needs no other package.

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-avatar-forcing` runs on three GPUs:

| GPU | Runs |
|---|---|
| GPU 0 | Inkling-2-Mini (`chat`, port 8003) |
| GPU 1 | Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005) |
| GPU 2 | the `avatar_forcing` stage |

Build the Inkling-2-Mini venv, download the cascade checkpoints and start the forced-alignment worker as for [SoulX-LiveAct](liveact.md#prerequisites), and download the stage's weights; the umt5-xxl text encoder takes about 11 GB of host memory while the stage runs:

```bash
hf download lycui/AvatarForcing model.pt --revision e2448919a7b535c29f34e07892884ae1a43c6ace
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --revision 0fad780a534b6463e45facd96134c9f345acfa5b --include "vae/*" --include "text_encoder/*" --include "tokenizer/*"
hf download facebook/wav2vec2-base-960h --revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156
```

TAEHV's 22 MB `taew2_1.pth` downloads from GitHub into PyTorch's hub cache on first start.

## Launch

Start the cascade from the repository root with a portrait image:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-avatar-forcing/launch.yaml \
  --avatar_forcing.factory.image /path/to/portrait.png --enable-realtime --port 8765
```

The stage loads the model, encodes the prompt and the portrait, and renders three warm-up chunks, which compile the transformer and record its CUDA graphs; compiling takes minutes on a first start. Start it without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, under which CUDA graphs do not replay.

Then start the playground as for [SoulX-LiveAct](liveact.md#talk-to-the-avatar).

## How a Session renders

- A chunk is one block: 16 frames, 640 ms. A block is finished once three more blocks have entered its window, so the stage reads the agent's speech 2240 ms past a chunk. The port advertises `reply_media_wait_ms = 640 + 2240 + render_lead_ms`, 4160 ms in the bundled profile, how long after a reply's first audio its first frame is due when that audio arrives in real time; speech that arrives faster brings the frame sooner.
- The stage renders while the agent speaks and while it is silent, so it keeps its GPU busy for as long as a Session is open.
- When a reply starts or is interrupted, the blocks already in the window are denoised again for the new speech, so that chunk takes longer than the others; `render_lead_ms` covers it.
- An interrupt takes back the chunks rendered past it and renders them again from the state they started from, with the reply ended where the user heard it end.
- The frames are 480x832 for an upright or square portrait and 832x480 for a wide one.

## Stage options

Set these under `stages.avatar_forcing` in `launch.yaml`, or on the command line as `--avatar_forcing.factory.<option>` and `--avatar_forcing.gpu`:

| Option | Default | Effect |
|---|---|---|
| `image` | required | The portrait of a Session that sets none; it is scaled to cover the frame and cropped around its center. |
| `speech_sample_rate_hz` | required | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 in the bundled profile. |
| `prompt` | `A person is talking to the camera.` | The text prompt of a Session that sets none. |
| `render_lead_ms` | `1280` | How long before its first frame is due a chunk starts rendering. |
| `tiny_decoder` | `true` | Decodes with TAEHV, a small network that approximates the Wan VAE: much faster, with slightly softer fine texture. `false` decodes with the Wan VAE. |
| `max_open_sessions` | `1` | Sessions the stage holds. They take turns on its one GPU, and each renders all the time. |

A Session can bring its own `image`, `prompt` and `seed` in its avatar, as described for [SoulX-LiveAct](liveact.md#stage-options): the same fields and limits, with the seed 42 by default. The Session's picture takes the stage's frame size. The prompt is encoded on the CPU, so a new one delays the Session's first chunk by seconds; other Sessions go on rendering meanwhile.
