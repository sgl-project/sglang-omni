# AVTR-1

[AVTR-1](https://huggingface.co/avaturn-live/avtr-1) animates a talking head that both speaks and listens: a flow-matching motion model reads the agent's speech and the user's speech, and LivePortrait networks render the motion onto one portrait. In SGLang-Omni it runs in process as the `avtr` stage of a streaming cascade: the stage reads the agent's reply audio and the user's audio and publishes one 1280x720 JPEG per frame at 25 fps on the `jpeg_frame` port.

```text
input:pcm16 -> vad -> asr -> dialog -> llm (Inkling-2-Mini) -> tts (Qwen3-TTS) -> speech_video (AVTR-1) -> jpeg_frame
input:pcm16 ------------------------------------------------------------------> speech_video (the user's audio it listens to)
```

## License

Read these terms before you run or distribute the stage:

- The AVTR-1 weights (the motion model, the fine-tuned HuBERT, the MODNet export, the portraits and backgrounds) are under the [AVTR-1 Community License](https://huggingface.co/avaturn-live/avtr-1/blob/main/LICENSE). An entity whose annual revenue, counted with its affiliates, is USD 10 million or more needs a paid commercial license from Goodsize to use AVTR-1 or a Derivative of it. Attachment A restricts uses for everyone, among them content that is not marked as machine-generated, impersonating a person without consent, and products or services that compete with or replace the licensor's own. Whoever distributes AVTR-1 or a Derivative must pass these restrictions on as enforceable terms and include the license.
- The code in `sglang_omni/models/avtr/` that implements the motion model and the chunk recipe is itself a Derivative of AVTR-1 under that license, as its definition covers architectures based on AVTR-1's; it carries the license in `LICENSE-AVTR-1` and a modification notice in `NOTICE`.
- The official AVTR-1 renderer and streamer code is under PolyForm Noncommercial 1.0.0 and was not used: this implementation was written from a specification of the released network. Their notices state that their patent licenses do not cover independent reimplementations, so this implementation is outside any patent license the release grants.
- The portrait preparation finds the face with the InsightFace SCRFD detector and 2d106det landmark model, as the authors' does; InsightFace's code is MIT but its pretrained models are for non-commercial research only. `--face-finder mediapipe` uses MediaPipe's models instead, which are Apache-2.0, and places the crop nearly the same.
- The LivePortrait networks are MIT (Kuaishou), repackaged by Ditto under Apache-2.0; MODNet and HuBERT are Apache-2.0.

## Prepare a portrait

The stage renders from a portrait prepared once on any machine:

```bash
pip install -e ".[avtr]"
python -m sglang_omni.models.avtr.prepare --image /path/to/portrait.png --output /path/to/avatar
```

This finds the face with InsightFace's models, which are for non-commercial research only; add `--face-finder mediapipe` to use Apache-2.0 models.

A 1920x1080 or 1280x720 RGBA PNG works best, such as one of `avatars_artifacts/reference_frames/*.png` in the AVTR-1 repository: its transparent part lets the stage put the avatar on a background. A three-channel picture is used as it is, without a background. A picture is turned upright by its EXIF orientation, and one that is not 16:9 gets borders, transparent for an RGBA picture, rather than a stretched face. `--pasteback-mask <png>` replaces the release's paste-back mask, which says how much of the rendered 512x512 face covers the portrait.

## Launch

Follow the prerequisites of [FlashHead](flashhead.md) for the cascade services and the forced-alignment worker, then start the cascade with the prepared avatar:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-avtr/launch.yaml \
  --avtr.factory.avatar_dir /path/to/avatar --avtr.factory.background /path/to/background.png --enable-realtime --port 8765
```

`--avtr.factory.background` is required: the stage composites an RGBA portrait onto that picture through MODNet matting, such as one of `avatars_artifacts/backgrounds/*.png` in the AVTR-1 repository, or onto black with the reserved value `transparent`. A three-channel portrait is shown as it is. `--avtr.factory.listen false` stops the avatar from hearing the user: it then renders only while the agent speaks, as the other avatar stages do. `guidance_own_speech`, `guidance_other_speech` and `guidance_identity` (2, 2 and 4) weigh the agent's speech, the user's speech and the portrait's identity, and `noise_alpha` and `noise_truncation` (2 and 1.2) shape the starting noise of each chunk; a Session's `guidance` and `noise` below set the same numbers by the same names.

`width` and `height` (1280 and 720, the size the model renders) take any smaller 16:9 size, and `jpeg_quality` is 80. `precision` is `fp16`, as the release's TensorRT engines run, with the normalizations in fp32; `fp32` runs everything in fp32. `max_open_sessions` Sessions share the GPU, and the chunks that are ready together render in one batch. One H200 renders a chunk of 200 ms in 43 ms for one Session and in 182 ms (p95) for six, with nothing else on the GPU; the profile serves one Session beside the speech models, where a chunk takes 47 ms at the median and 131 ms at p95, within the default `render_lead_ms`. Three Sessions talking at once there take up to 242 ms at p95, so raise `render_lead_ms` to 250 with `max_open_sessions` 3. The stage compiles its networks and records CUDA graphs as it starts, which takes about a minute and a half; each batch size up to `max_open_sessions` records a graph and renders a warm-up chunk of its own, so a larger `max_open_sessions` starts more slowly.

`portraits` and `backgrounds` name more prepared portraits and background pictures for Sessions to pick from, in `launch.yaml`:

```yaml
stages:
  avtr:
    factory:
      portraits: {maria: /avatars/maria, arnold: /avatars/arnold}
      backgrounds: {office: /backgrounds/office.png, black: transparent}
```

A Session sets its avatar once, as it opens: `session.sglang.avatar` in its first `session.update` over `/v1/realtime`, or `avatar` in the `params` of its open frame over `/v1/session`. Every field is optional and defaults to the stage's value:

| Field | Value |
| --- | --- |
| `portrait`, `background` | One of the names in the `jpeg_frame` port's `portraits` and `backgrounds` |
| `guidance` | `{"own_speech": 2, "other_speech": 2, "identity": 4}`, or some of them |
| `noise` | `{"alpha": 2, "truncation": 1.2}`, or one of them |
| `seed` | An integer from 0 to 2^64 - 1, 0 by default |

The stage refuses a Session's own `image` or `prompt`, as a portrait is prepared offline and the motion model reads no text.

## Full-duplex PersonaPlex

The avatar can also sit beside [PersonaPlex](personaplex.md), which speaks and listens at once, with no VAD, ASR, LLM or TTS service. The model runs on GPU 0 and the avatar on GPU 1:

```bash
sgl-omni serve --config examples/configs/personaplex_session_avtr.yaml \
  --avtr.factory.avatar_dir /path/to/avatar --avtr.factory.background transparent --enable-realtime --port 8765
```

The model's voice and the user's audio carry stamps on one timeline, so a chunk hears both over the same window, as the release's two-speaker mode does. A chunk needs 205 ms of the voice past its end, so its pictures come at least 405 ms after the voice they belong to; the cascade playground holds the voice until the first picture, and the two run together from there.

## How the stage times the user's audio

A chunk of 200 ms renders from the agent's speech of the chunk, 3 frames before it and 205 ms after it, and from 525 ms of the user's audio that ends `render_lead_ms` before the chunk starts, the moment the chunk has to start rendering for its frames to be on time. A chunk waits for that audio, so what the avatar hears does not depend on when packets arrive; a Session with more than one chunk waiting behind the one that renders goes on from its newest chunk and holds the picture for the others; if the user's audio stalls while the agent speaks, the chunk waits 200 ms more and takes the missing audio as silence. The first chunk that hears a sound therefore shows 200 to 400 ms after it at the default `render_lead_ms` of 200.

A chunk that listens renders while the agent is silent too, so the avatar reacts while the user speaks, and a reply can start up to one chunk later than on a stage that does not listen; `reply_media_wait_ms` on the `jpeg_frame` port includes that chunk.
