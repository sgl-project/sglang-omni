# Duo

[Duo](https://huggingface.co/inclusionAI/Duo-1.0-distill) is inclusionAI's full-duplex audio-video model. It watches the user's camera, hears their speech, and answers with a talking video of an agent and stereo audio, 17 frames (about 708 ms) at a time. Each block runs three models: Intent (a Qwen3-VL) plans the reply, Realization (a diffusion transformer, four denoising steps) generates the block's video and audio latents, and the Codec decodes them. Speech reaches Intent as text from a Qwen3-ASR service that the server starts itself.

SGLang-Omni serves Duo only over `/v1/realtime`, one conversation at a time on eight H200s. The [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-duo) lists the stage settings and how the protocol differs for Duo.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md). Duo needs no extra packages.

Duo-1.0-distill holds the Realization adapters of the four-step deployment and runs over the Intent, Realization backbone and Codec of Duo-1.0-causal-base. Duo-1.0-causal-base also ships the speech recognizer under `speech/`; the server loads it from `Qwen/Qwen3-ASR-1.7B` instead, so that folder can be left out. Download the three, about 155 GB:

```bash
hf download inclusionAI/Duo-1.0-causal-base --revision 345945e90f7a4645b0b8234f38d786ff7a7ca8f6 --exclude "speech/*"
hf download inclusionAI/Duo-1.0-distill --revision 2ac57adb3f9de19cd814d1d59ee905f535894990
hf download Qwen/Qwen3-ASR-1.7B
```

The server reads the releases as downloaded and merges the Intent and Realization adapters while it loads them, so no prepared copy is written. For releases downloaded with `--local-dir`, pass their paths: `--model-path` for Duo-1.0-distill, `--base_model_path` for Duo-1.0-causal-base and `--asr_model_path` for the recognizer.

The default placement on eight GPUs:

| GPUs | Runs |
|---|---|
| 0–3 | Intent, tensor parallel 4 |
| 0–7 | Realization, tensor parallel 8 |
| 4–7 | Codec, one video tile per GPU; GPU 4 also decodes audio |
| 3 | Qwen3-ASR service on port 18084 |

## Launch

Duo generates the agent from a reference portrait of 576×768 that you provide, as the Duo release requires; use a portrait you have the rights to. To center-crop and resize a photo to that size:

```bash
ffmpeg -i photo.jpg -vf "scale=576:768:force_original_aspect_ratio=increase,crop=576:768" portrait.jpg
```

`--duo.factory.reference_image` sets the portrait of every session that does not send its own:

```bash
SGLANG_OMNI_STARTUP_TIMEOUT=3600 SGLANG_OMNI_WARMUP_TIMEOUT=1800 \
sgl-omni serve --model-path inclusionAI/Duo-1.0-distill@2ac57adb3f9de19cd814d1d59ee905f535894990 \
  --duo.factory.reference_image /path/to/portrait.jpg \
  --enable-realtime --port 8000
```

The server fails to start if the file does not decode or is not 576×768.

The stage loads Intent, Realization and the Codec one after another, about 17 minutes on eight H200s, and reports no progress in between, so `SGLANG_OMNI_STARTUP_TIMEOUT` raises the 600-second startup deadline. Before it reports ready, the server runs one warm-up session of 40 blocks, which compiles the kernels of the first block and takes about 7 minutes; `SGLANG_OMNI_WARMUP_TIMEOUT` raises its deadline. Without `warmup_sample_directory` the warm-up session is silence over a gray frame.

Check readiness in another terminal:

```bash
curl -fS http://localhost:8000/v1/realtime/capabilities
```

The server is ready when the response contains `"native_full_duplex":true`, `"native_unit_ms":708` and the `jpeg_frame` port under `plugin_output_ports`.

## Talk to Duo

Start the realtime playground against the server:

```bash
python playground/realtime/app.py --api-base http://127.0.0.1:8000 --port 8080
```

Once the terminal prints `Running on`, open <http://localhost:8080> and click **Start talking**. The camera starts with the microphone, every unit carries the frames it takes, and the generated video replaces the orb. If the server is remote, first run `ssh -N -L 8080:127.0.0.1:8080 USER@SERVER` on your own machine and open the page through `localhost`, or the browser will not grant camera and microphone access.

A session can set the agent with `sglang.model_options`: `description` (`appearance`, `environment` and `initial_pose`, each a sentence) and `reference_image` (a base64 JPEG or PNG of the configured size), which replaces the server's portrait for that session.

## Performance

One conversation on 8× H200 at 576×768, 60 blocks with the first 5 skipped:

| Measure | p50 / p90 |
|---|---|
| Real-time pace, submit to whole block received | 719 / 747 ms |
| Inputs sent at once, interval between blocks | 552 / 589 ms |

A block covers 708 ms of input.

## Troubleshooting

- **The start ends after 600 s.** Loading takes about 17 minutes; set `SGLANG_OMNI_STARTUP_TIMEOUT` as above.
- **A session is refused with `invalid_request_error` on `reference_image`.** The server has no `--duo.factory.reference_image` and the session sent none; provide one of the two.
- **A second conversation is refused.** The deployment serves one conversation at a time; close the first one before starting another.
- **A session ends on a unit.** A unit must hold exactly 17 frames; send frame `n` with `sglang.t_ms` of `n * 1000 / 24`, as the guide describes.
