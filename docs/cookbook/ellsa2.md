# ELLSA 2

[ELLSA 2](https://github.com/bytedance/SALMONN/tree/ELLSA2) generates a speaking agent's upper-body, hand and face motion from two audio streams, its own reply audio and the user's audio, so the agent also moves while it listens. In SGLang-Omni its Standalone generator runs in process as the `ellsa2_motion` stage of a streaming cascade: the stage reads the user's audio and the agent's reply audio, generates the ready blocks of all its Sessions as one batch from per-Session key and value caches, and publishes 24 frames of 30 fps motion per 0.8 s block on the `smplh_flame_motion` port.

```text
input:pcm16 -> turn_detection -> asr -> dialog -> llm (Qwen3-4B) -> tts (Qwen3-TTS) -> motion (ELLSA 2) -> smplh_flame_motion
input:pcm16 -----------------------------------------------------------------------> motion (ELLSA 2)
```

The ELLSA 2 code and the `tsinghua-ee/ELLSA2` checkpoint are released under the Apache-2.0 license. The style clip the stage reads comes from the `tsinghua-ee/ELLSA2_data` dataset, whose clips are taken from Meta's Seamless Interaction dataset under CC BY-NC 4.0, so serving with it is for non-commercial use only. The playground draws the motion on the SMPL-X body model, which you download yourself: SMPL-X is licensed by the Max Planck Society for non-commercial use only under the [SMPL-X model license](https://smpl-x.is.tue.mpg.de/modellicense.html), and SGLang-Omni does not ship it.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md).

For Intel GPUs, follow the [ELLSA 2 XPU recipe](../other_platforms/installation_xpu.md#ellsa-2-body-and-face-motion-stage-single-xpu).

The bundled profile `qwen3-asr-qwen3-tts-base-clone-motion` runs every model on one H100 80GB. Measured there:

| Runs | Measured memory |
|---|---|
| Qwen3-4B-Instruct-2507 (`chat`, port 8000), Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005) and the forced-alignment worker (port 8010), with `--mem-fraction-static 0.15` for ASR and TTS | 51.9 GB |
| The cascade with the `ellsa2_motion` stage | 4.8 GB, of which 4.2 GB is the stage |

Download the checkpoints:

```bash
hf download tsinghua-ee/ELLSA2
hf download tsinghua-ee/ELLSA2_data --repo-type dataset --include "testset/style/*" "testset/style_flame/*"
hf download Qwen/Qwen3-4B-Instruct-2507
hf download Qwen/Qwen3-ASR-1.7B
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
hf download Qwen/Qwen3-ForcedAligner-0.6B
```

To see a body in the playground, download the SMPL-X NEUTRAL 2020 model, about 167 MB, into the Hugging Face cache of the machine that runs the playground. Downloading it means accepting the SMPL-X model license above.

```bash
hf download m-hamza-mughal/miburi-release-assets smplx_2020/smplx/SMPLX_NEUTRAL_2020.npz
```

Without it the playground draws the motion as a stick figure.

The profile's `aligner` node uses a forced-alignment worker on port 8010, which runs from a venv of its own:

```bash
uv venv aligner-venv -p 3.12
uv pip install --python aligner-venv/bin/python qwen-asr fastapi uvicorn regex httpx msgpack msgspec numpy pydantic websockets
```

## Launch

Start the forced-alignment worker and wait until `curl http://127.0.0.1:8010/health` answers `{"status":"ready"}`:

```bash
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:0 --language English --port 8010
```

Then start the cascade from the repository root:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone-motion/launch.yaml --enable-realtime --port 8765
```

The server starts the `chat`, `asr` and `tts` services in order, reusing a service already answering on its port, then the cascade. The `ellsa2_motion` stage loads the checkpoint and the style clip and runs every history length once before it reports ready; the server was ready about 5 minutes after it started, most of it starting the services. To use local copies of the checkpoint and the dataset, append `--ellsa2_motion.factory.model_path /path/to/ELLSA2 --ellsa2_motion.factory.data_path /path/to/ELLSA2_data`.

Check readiness in another terminal:

```bash
curl -fS http://127.0.0.1:8765/v1/realtime/capabilities
```

The server is ready when the response lists the `smplh_flame_motion` port under `plugin_output_ports`.

## Talk to the agent

Start the cascade playground against the server:

```bash
python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090
```

Once the terminal prints `Running on`, open <http://localhost:8090> and click **Start talking**. If the server is remote, first run `ssh -N -L 8090:127.0.0.1:8090 USER@SERVER` on your own machine; open the page through `localhost`, or the browser will not grant microphone access.

When the first motion arrives, the page draws an SMPL-X body with the face's expression in place of the orb, posed in the browser with WebGL2 the way the reference renders ELLSA 2's SMPL-H pose and FLAME motion code: it fetches the body once from the playground when the page opens, about 20 MB, and the browser keeps it for a day. Through an SSH tunnel that download shares one connection with the call, so a call started while the body is still downloading gets its first motion late. The body moves while you speak and while the agent replies. Without the SMPL-X model, or in a browser without WebGL2, the page draws a stick figure and its console says why. When a reply starts, the page holds its audio until the reply's first motion frame is due, at most 1000 ms, and times the reply's motion from the start of its voice. Speak over a reply to interrupt it: the audio stops, the reply's motion the page has not shown is dropped, and the motion that follows the cut, which carries no reply, closes the reply.

## Stage options

Set these under `stages.ellsa2_motion` in `launch.yaml`, or on the command line as `--ellsa2_motion.factory.<option>` and `--ellsa2_motion.gpu`:

| Option | Default | Bundled profile | Effect |
|---|---|---|---|
| `model_path` | `tsinghua-ee/ELLSA2` | default | The checkpoint, a Hub repository or a local copy with `standalone_generator/` and `tokenizers/`. |
| `data_path` | `tsinghua-ee/ELLSA2_data` | default | The dataset the style clip is read from, the Hub dataset or a local copy with `testset/style/` and `testset/style_flame/`. |
| `style` | `r2d_00073` | default | The style clip whose first 612 frames every Session moves like. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `max_open_sessions` | `1` | `16` | Sessions the stage holds, and the most blocks one batch generates. |
| `gpu` | `0` | `0` | GPU of the stage process. |

The port advertises `reply_media_wait_ms = 1000`, the latest a reply's first motion frame is due; the playground holds a reply's audio at most that long.

## Performance

Measured on one H100 with the profile, a spoken question over `/v1/realtime` and `/v1/session`:

| Metric | Value |
|---|---|
| Sessions within the 0.8 s block, stage alone, p95 | 64 at 0.16 s, 128 at 0.31 s, 160 at 0.40–0.42 s |
| Stage memory per Session | about 155 MB |
| Sessions with the profile's services replying on the same GPU | 16, each block within 0.72 s of when it is due; with 32 the motion falls up to 2 s behind |
| Extra wait before a reply's audio for its first motion frame, one Session | 398 ms |
| The interrupted reply's last motion before a barge-in / the closing motion after it | 0.14 s / 1.46 s |
| Posed vertices against the reference's SMPL-X rendering | max 6.7e-7 m over 1800 recorded frames |

## Troubleshooting

- **The page draws a stick figure, not a body.** The playground found no SMPL-X model in its Hugging Face cache, and the browser console names the `hf download` command. Download the model on the machine that runs `playground/cascade/app.py`, with the same `HF_HOME`, and reload the page.
- **The stage fails to start offline.** The stage downloads the checkpoint and the style clip from the Hub on first use; with `HF_HUB_OFFLINE=1`, download them first or pass local copies with `model_path` and `data_path`.
- **A Session ends with an error.** An error while generating a batch fails the Sessions in that batch, and an error in one Session's output fails that Session; the stage keeps serving the others. Check the server log for the exception.
- **A seventeenth conversation is refused.** The bundled profile holds 16 Sessions, the cascade's own limit (`max_open_sessions: 16`), so a seventeenth Session is rejected with `admission_rejected` while sixteen are open.
