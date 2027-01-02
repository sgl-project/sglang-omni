# SentiAvatar

[SentiAvatar](https://github.com/SentiAvatar/SentiAvatar) generates the body and face motion of a 3D character from its speech: a fine-tuned Qwen2-0.5B plans a keyframe every 0.4 s from an action label and Chinese HuBERT audio tokens, an audio-aware mask transformer fills the frames between keyframes, and an RVQ-VAE decodes them into the root position and 63 joint rotations; a face VQ-VAE decodes 52 blendshape channels from the same audio. In SGLang-Omni it runs in process as the `sentiavatar` stage of a streaming cascade, with the planner in an SGLang engine the stage owns: the stage reads the agent's reply audio and publishes one pose per frame at 20 fps on the `bvh_motion` port, in chunks of 0.8 s.

```text
input:pcm16 -> turn_detection -> asr -> dialog -> llm (Qwen3-4B) -> tts (Qwen3-TTS) -> motion (SentiAvatar) -> bvh_motion
```

The SentiAvatar code, the `Chuhaojin/SentiAvatar` weights and the motion statistics the stage reads are released under the SentiPulse Non-Commercial Source License v1.0, which forbids commercial use, including any use by or on behalf of a for-profit entity and any hosted service. The stage's model code is adapted from the authors' code and carries the same license, a copy of which is in `sglang_omni/models/sentiavatar/LICENSE`. Cite the authors' report ([arXiv:2604.02908](https://arxiv.org/abs/2604.02908)) when you use the model.

The model was trained on Chinese conversational speech of one character.

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md). SentiAvatar needs no other package.

The bundled profile `qwen3-asr-qwen3-tts-base-clone-sentiavatar` runs on two GPUs:

| GPU | Runs |
|---|---|
| GPU 0 | Qwen3-4B-Instruct-2507 (`chat`, port 8000), Qwen3-ASR-1.7B (`asr`, port 8002), Qwen3-TTS-12Hz-1.7B-Base (`tts`, port 8005), the forced-alignment worker (port 8010) |
| GPU 1 | the `sentiavatar` stage |

Download the checkpoints; the stage reads SentiAvatar at the pinned revision and leaves out its evaluation model and training state:

```bash
hf download Chuhaojin/SentiAvatar --revision 242b2031a913dd1b25f43fe1f3e112611864c9cc --include "llm/*" --include "mask_transformer/config.json" --include "mask_transformer/model.safetensors" --include "rvqvae/model/epoch_30.pth" --include "face_vqvae/*" --include "chinese-hubert-base/*" --include "hubert_kmeans/model.mdl"
hf download Qwen/Qwen3-4B-Instruct-2507
hf download Qwen/Qwen3-ASR-1.7B
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
hf download Qwen/Qwen3-ForcedAligner-0.6B
```

The motion normalization, the placeholder hand clip and the neutral face are only in the authors' source repository. The stage downloads these four files, under 200 KB, from GitHub at a pinned commit on first start, keeps them under `~/.cache/sglang-omni/sentiavatar`, and refuses a file whose SHA-256 is not the pinned one. On a machine without access to GitHub, set `meta_dir` to a copy of the repository's `motion_generation/meta` directory.

The profile's `aligner` node uses a forced-alignment worker on port 8010, which runs from a venv of its own:

```bash
uv venv aligner-venv -p 3.12
uv pip install --python aligner-venv/bin/python qwen-asr fastapi uvicorn regex httpx msgpack msgspec numpy pydantic websockets
```

## Launch

Start the forced-alignment worker and wait until `curl http://127.0.0.1:8010/health` answers `{"status":"ready"}`:

```bash
PYTHONPATH=. aligner-venv/bin/python examples/streaming_cascade/alignment_worker.py --model Qwen/Qwen3-ForcedAligner-0.6B --device cuda:0 --language Chinese --port 8010
```

Then start the cascade from the repository root:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone-sentiavatar/launch.yaml --enable-realtime --port 8765
```

The stage starts the planner's SGLang engine, loads the other models and renders one warm-up chunk of silence, whose last frame is the pose a Session shows before its first reply. A file that does not download, an engine that does not start or a warm-up chunk without motion fails the start.

Check readiness in another terminal:

```bash
curl -fS http://127.0.0.1:8765/v1/realtime/capabilities
```

The server is ready when the response lists the `bvh_motion` port under `plugin_output_ports`. The cascade playground does not draw `bvh_motion` yet: it plays the voice and keeps the orb. A client of its own reads the poses.

## Read the motion

Each frame is 307 float32 values, little-endian: the root position in cm with y up, then each of the 63 joints' rotation relative to its parent as a unit quaternion (w, x, y, z) in the order of the port's `joints`, then the 52 face channels in the order of the port's `face`. The port's `params` carry the skeleton, `joints`, `parents` and the rest `offsets`, so a client can rebuild the BVH hierarchy the authors' code writes. An empty frame keeps the previous pose. The hands are the authors' placeholder clip, not generated motion.

A reply's first chunk starts on the reply's first frame. Each chunk is planned, infilled and decoded over a window of the reply audio from 3.2 s before it, the motion decoder's receptive field rounded up to whole keyframe intervals, to `lookahead_ms` after it. Its first frames go from what the previous window predicted for them over to its own, and the root's horizontal motion goes on from the last pose, so poses join across chunks. The pose holds while the agent is silent. When the planner returns fewer than two keyframes, the pose holds for that chunk. An interrupt cuts the reply where the user heard it end, and the chunk it falls in is rendered again with the reply ended there.

## Stage options

Set these under `stages.sentiavatar` in `launch.yaml`, or on the command line as `--sentiavatar.factory.<option>` and `--sentiavatar.gpu`:

| Option | Default | Bundled profile | Effect |
|---|---|---|---|
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio; 24000 for `openai_speech`. |
| `action_text` | `动作：说话` | default | The action label every plan reads; the default is the authors'. |
| `temperature`, `top_p` | `0.2`, `0.2` | default | The planner's sampling, the authors' values. |
| `lookahead_ms` | `400` | default | Reply audio after a chunk that its window reads, in steps of 400 ms, a keyframe interval. |
| `render_lead_ms` | `800` | default | How far past the current frame a reply starts, which gives its first chunk time to render. |
| `tail_ms` | `0` | default | Rendering continues this long after a reply. |
| `max_open_sessions` | `1` | default | Sessions the stage holds; its one renderer draws one chunk at a time. |
| `meta_dir` | none | default | A local copy of the authors' `motion_generation/meta` directory. |
| `gpu` | `0` | `1` | GPU of the stage, its engine included. |

`--sentiavatar.engine.<option>` sets an option of the planner's SGLang engine. Its defaults are the authors' vLLM settings: a context of 1600 tokens, one request at a time and `mem_fraction_static` 0.2. The fraction covers the engine only; the stage's other models take their memory beside it.

A Session can set the `seed` of its plans, an integer from 0 to 2^64 - 1, 42 by default: `session.sglang.avatar.seed` in its first `session.update` over `/v1/realtime`, or `avatar.seed` in the `params` of its open frame over `/v1/session`. Each chunk samples from a seed of its own derived from it, and a chunk rendered again samples the same plan. `image` and `prompt` are refused.

The port advertises `reply_media_wait_ms = 800 + lookahead_ms + render_lead_ms`, how long after a reply's first audio its first frame is due when that audio arrives in real time.

## Troubleshooting

- **The start fails with a SHA-256 mismatch.** The file named in the error is not the authors' file at the pinned commit. Delete it if it is under `~/.cache/sglang-omni/sentiavatar`, or replace it in `meta_dir`.
- **The stage runs out of memory beside other services.** The planner's engine reserves a fifth of the GPU's memory; lower `--sentiavatar.engine.mem_fraction_static`.
- **The stage process ends.** The planner's engine runs in child processes, and one that crashes ends the stage process; the server log has the traceback. Restart the server.
- **A second conversation is refused.** The stage holds `max_open_sessions` Sessions, one by default, so another is refused while it is open.
