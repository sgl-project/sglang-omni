# DyStream

[DyStream](https://github.com/RobinWitch/DyStream) ([arXiv:2512.24408](https://arxiv.org/abs/2512.24408)), by Bohong Chen (Zhejiang University) and Haiyang Liu (The University of Tokyo), animates a talking head that both speaks and listens: an autoregressive flow-matching model reads the agent's speech and the user's speech and generates one motion latent per frame, and a head animator draws each latent onto one portrait. In SGLang-Omni it runs in process as the `dystream` stage of a streaming cascade: the stage reads the agent's reply audio and the user's audio and publishes one 512x512 JPEG per frame at 25 fps on the `jpeg_frame` port, and the head keeps moving while the agent is silent.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> speech_video (DyStream) -> jpeg_frame
input:pcm16 ------------------------------------------------------------------> speech_video (the user's audio it listens to)
```

## License

Read this before you use the model. Neither the [DyStream repository](https://github.com/RobinWitch/DyStream) nor the [weights' repository](https://huggingface.co/robinwitch/DyStream) states a license, so neither grants permission to copy, modify or redistribute the code or the weights; ask the authors for terms. The head animator's motion encoder and flow estimator follow [LIA](https://github.com/wyhsirius/LIA), which is under CC BY-NC 4.0 and so for non-commercial use only. `sglang_omni/models/dystream/NOTICE` lists every source.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md). DyStream needs no other package.

The bundled profile `qwen3-asr-inkling-2-mini-vivian-tts-tool-dystream` runs on three GPUs:

| GPU | Runs |
|---|---|
| GPU 0 | Inkling-2-Mini (`chat`, port 8003) |
| GPU 1 | Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005) |
| GPU 2 | the `dystream` stage |

Build the Inkling-2-Mini venv, download the cascade checkpoints and start the forced-alignment worker as for [SoulX-LiveAct](liveact.md#prerequisites), and download the stage's weights. The motion checkpoint is 7.7 GB, most of it optimizer state that the stage leaves on disk:

```bash
hf download robinwitch/DyStream checkpoints/last.ckpt "tools/pretrained_model/epoch=0-step=312000.ckpt" --revision 9ad5b1d3b0ef7aece4b9855d972c1f819f04dfbb
hf download facebook/wav2vec2-base-960h config.json --revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156
hf download n0x1103/s3fd s3fd-619a316812.pth --revision 7cebac68bfcdf83590c457e8aac5e0ac4b6e3983
```

## Choose a portrait

The stage takes one picture, turns it upright by its EXIF orientation, finds the face and cuts a square 1.6 times the face's longer side around it, black where the square leaves the picture. Use a front-facing picture with some room around the head. A transparent background shows the color stored under it, usually black, so flatten it first.

The authors find the face with MediaPipe and SGLang-Omni with S3FD, whose box has slightly different edges, so the cut differs a little from theirs. To animate a picture the authors' tools cut already (`<name>_resize.png`), set `crop_portrait: false`, which takes a square picture whole.

## Launch

Start the cascade from the repository root with the portrait:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-dystream/launch.yaml \
  --dystream.factory.portrait /path/to/portrait.png --enable-realtime --port 8765
```

The stage loads the model, prepares the portrait and renders two warm-up chunks, which compile the per-frame networks with `torch.compile` and record their CUDA graphs. Start it without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, under which CUDA graphs do not replay.

Then start the playground as for [SoulX-LiveAct](liveact.md#talk-to-the-avatar).

## How a Session renders

- A chunk is 10 frames, 400 ms. The motion model generates its frames one after another, each from the 94 motion latents before it and the audio of both parties up to that frame.
- The authors encode a whole recording's audio at once. The stage encodes a window of 4.24 s for each chunk, 94 frames before it, the chunk and 80 ms after it, so its motion differs from the authors' offline output. The audio encoder their paper describes for streaming is not released.
- A chunk starts rendering `render_lead_ms` before its first frame is due, and the user's audio it hears ends there, the last of it that has arrived. The model reads both parties over windows of one length that end together, so to the model every sound of the user comes 400 + 80 + `render_lead_ms` later than it was, 880 ms at the default, and the avatar's reaction shifts with it.
- A chunk waits for the user's audio it hears. If that audio stalls while the agent speaks, the chunk waits one chunk more and takes what is missing as silence. A Session with more than one chunk waiting behind the next one holds the picture for the older ones and goes on from its newest.
- The stage renders while the agent is silent too, so it keeps its GPU busy for as long as a Session is open, and a reply can start up to one chunk later than on a stage that renders only speech. The port advertises `reply_media_wait_ms = 400 + 80 + render_lead_ms + 400`, 1280 ms in the bundled profile; the playground holds a reply's audio at most that long.
- An interrupt ends the reply where the user heard it end. The chunk that point falls in and the chunks rendered after it are rendered again from the state they started from, with silence after the cut, so the mouth closes; until the first of them is rendered the page holds its last picture.

## Stage options

Set these under `stages.dystream` in `launch.yaml`, or on the command line as `--dystream.factory.<option>` and `--dystream.gpu`:

| Option | Default | Effect |
|---|---|---|
| `portrait` | required | The portrait of a Session that sets none. |
| `speech_sample_rate_hz` | required | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 in the bundled profile. |
| `crop_portrait` | `true` | Cuts a portrait around its face; `false` takes a square one whole. It applies to a Session's own picture too. |
| `render_lead_ms` | `400` | How long before its first frame is due a chunk starts rendering. A lower value makes the avatar react sooner and has to stay above a chunk's render time. |
| `max_open_sessions` | `1` | Sessions the stage holds. They take turns on its one GPU, and each renders all the time. |

A Session can bring its own `image` and `seed` in its avatar, as described for [SoulX-LiveAct](liveact.md#stage-options): the same fields and limits, with the seed 222 by default, as in the authors' configuration. The picture is cut like the stage's portrait, and a Session whose picture shows no face, or is not square with `crop_portrait: false`, is refused when it opens. The model reads no text, so a Session that sets a `prompt` is refused.

## Troubleshooting

- **Startup fails without a portrait or a speech sample rate.** Neither has a default; without them, or with a picture that does not decode or is cut short, `sgl-omni serve` stops before it starts any service. A portrait without a face fails the stage as it starts, with `the portrait shows no face`.
- **A Session ends with an error.** An error while rendering or publishing a chunk fails that chunk's Session and the stage logs its traceback; the stage keeps serving its other Sessions. After a CUDA error every Session fails, and the server needs a restart.
- **A second conversation is refused.** The stage holds `max_open_sessions` Sessions, so one more is refused while they are open, over `/v1/realtime` with `admission_rejected`.
