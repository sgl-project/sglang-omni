# MIBURI

[MIBURI](https://github.com/m-hamza-mughal/miburi) (Mughal et al., CVPR 2026) holds a full-duplex spoken conversation and moves a body and face while it talks. In SGLang-Omni a Moshi-family speech LM, `kyutai/moshiko-pytorch-bf16` by default, runs the conversation as [PersonaPlex](personaplex.md) does, and MIBURI's gesture LM reads each 80 ms agent frame's text token and Mimi codes and publishes SMPL-X body, hand and face motion at 25 fps on the `smplx_motion` port.

```text
input:pcm16 -> speech (moshiko) -> reply audio
                      |
                      +-> gesture (MIBURI gesture LM, motion codecs) -> smplx_motion
```

The MIBURI checkpoint `m-hamza-mughal/miburi-release-checkpoints` is licensed under CC BY-NC 4.0 and may be used for non-commercial purposes only; serving it through SGLang-Omni does not change its license. The speech backbone `kyutai/moshiko-pytorch-bf16` is licensed under CC BY 4.0. The playground draws the motion on the SMPL-X body model, which you download yourself: SMPL-X is licensed by the Max Planck Society for non-commercial use only under the [SMPL-X model license](https://smpl-x.is.tue.mpg.de/modellicense.html), and SGLang-Omni does not ship it. If you use MIBURI, please cite it as the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-with-motion-miburi) shows.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md), and download the checkpoint and the speech backbone:

```bash
hf download m-hamza-mughal/miburi-release-checkpoints
hf download kyutai/moshiko-pytorch-bf16
```

Speech and gesture run on one GPU. On one H100 80 GB the speech LM's weights took 14.6 GB and its KV cache 8.9 GB.

To see a body in the playground, download the SMPL-X NEUTRAL 2020 model that the MIBURI demo uses, about 167 MB, into the Hugging Face cache of the machine that runs the playground. Downloading it means accepting the SMPL-X model license above.

```bash
hf download m-hamza-mughal/miburi-release-assets smplx_2020/smplx/SMPLX_NEUTRAL_2020.npz
```

Without it the playground draws the motion as a skeleton.

## Launch

```bash
python -m sglang_omni.cli serve \
  --model-path m-hamza-mughal/miburi-release-checkpoints \
  --enable-realtime --port 8000
```

For Intel GPUs, follow the [MIBURI XPU recipe](../other_platforms/installation_xpu.md#miburi-speech-to-speech-with-body-motion-single-xpu): the speech backbone fills most of a 24 GB card, so that launch raises the speech stage's memory budget on the command line.

On one H100 the server was ready in 70–81 s. Check readiness in another terminal:

```bash
curl -fS http://127.0.0.1:8000/v1/realtime/capabilities
```

The server is ready when the response contains `"plugin_output_ports":[{"modality":"motion","format":"smplx_motion","params":{"fps":25}}]`. The [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-with-motion-miburi) lists the speech and gesture settings and the layout of an `smplx_motion` chunk.

## Talk to MIBURI

Start the realtime playground against the server:

```bash
python playground/realtime/app.py --api-base http://127.0.0.1:8000 --port 8080
```

Once the terminal prints `Running on`, open <http://localhost:8080> and click **Start talking**. If the server is remote, first run `ssh -N -L 8080:127.0.0.1:8080 USER@SERVER` on your own machine; open the page through `localhost`, or the browser will not grant microphone access.

When the first motion arrives, the page draws an SMPL-X body with the face's expression in place of the orb. The server sends 271 numbers per frame, about 36 kB/s as base64, and the page poses the mesh itself with WebGL2: it fetches the body once from the playground, about 20 MB, and the browser keeps it for a day. The body follows the reply audio the page has played, so it holds while playback stalls and keeps time with the voice over a slow link. Without the SMPL-X model, or in a browser without WebGL2, the page draws a skeleton and its console says why.

## Performance

Measured on one H100 with speech and gesture on the same GPU and one conversation at a time, three sessions on each of three server starts:

| Metric | Value |
|---|---|
| Reply frames with one motion chunk | 70 / 70 in every session |
| Motion lag behind the reply | p50 12.9–13.7 ms, p95 13.0–19.1 ms, max 25.5–45.4 ms |
| Gesture motion against the MIBURI reference package | identical codes in 13 / 13 sessions, max abs diff 7.7e-4 |
| Posing one frame in the browser | about 10 ms of one Intel i7-12700H core |
| Posed vertices against the `smplx` package | max 2.2e-6 m over 280 recorded frames |

## Troubleshooting

- **The page draws a skeleton, not a body.** The playground found no SMPL-X model in its Hugging Face cache, and the browser console names the `hf download` command. Download the model on the machine that runs `playground/realtime/app.py`, with the same `HF_HOME`, and reload the page.
- **The body appears a few seconds after the voice.** The page fetches the body when the first motion arrives; over a slow link the 20 MB take a while, and the motion before it is not shown. Later conversations reuse the body.
- **The page shows only the orb.** The page draws motion only from the `smplx_motion` port. Check that the capabilities list it; a server started with another model has no motion to draw.
