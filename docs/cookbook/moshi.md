# Moshi

[Moshi](https://arxiv.org/abs/2410.00037) is Kyutai's 7B full-duplex speech-to-speech model. Every 80 ms it reads one text token and 16 [Mimi](https://huggingface.co/kyutai/mimi) codes (8 for what it says, 8 for what it hears) and writes the next frame without a separate VAD.

| Checkpoint | Voice | Access | GPUs |
|---|---|---|---|
| [kyutai/moshiko-pytorch-bf16](https://huggingface.co/kyutai/moshiko-pytorch-bf16) | Male | Open (CC BY 4.0) | One GPU |
| [kyutai/moshika-pytorch-bf16](https://huggingface.co/kyutai/moshika-pytorch-bf16) | Female | Open (CC BY 4.0) | One GPU |

SGLang-Omni recognizes a Moshi checkpoint automatically from its depformer weights and serves it through the PersonaPlex runtime in both **session** (`/v1/realtime`) and **offline** (`/generate`, `/v1/chat/completions`) modes.

## Prerequisites

Follow [Installation](../get_started/installation.md). No extra packages or Hugging Face login are required:

```bash
hf download kyutai/moshiko-pytorch-bf16
```

Everything runs on one GPU. On an 80 GB H100/H200, the LM reserves `mem_fraction_static=0.3` and both Mimi codec instances stay under 1 GB each; raise `--lm.engine.mem_fraction_static` on smaller GPUs. On Intel Xeon CPUs, follow the [PersonaPlex Intel CPU section](personaplex.md#intel-cpu) with this checkpoint.

## Live full-duplex serving

Start a realtime server with the `session` variant:

```bash
sgl-omni serve \
  --model-path kyutai/moshiko-pytorch-bf16 \
  --variant session \
  --enable-realtime \
  --port 8000
```

Check readiness in another terminal:

```bash
curl -fS http://localhost:8000/v1/realtime/capabilities
```

Continue when this returns JSON containing `"native_full_duplex":true` and `"native_unit_ms":80` (with no `voices` field). To talk to the server in a browser, launch the realtime playground:

```bash
python playground/realtime/app.py --api-base http://127.0.0.1:8000 --port 8080
```

For Intel GPUs, follow the [Moshi XPU recipe](../other_platforms/installation_xpu.md#moshi-full-duplex-speech-to-speech-single-xpu).

See [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-personaplex) for session flags, concurrency settings, and the `/v1/realtime` protocol.

## Offline and HTTP serving

Run one caller recording directly:

```bash
python examples/run_personaplex.py \
  --model-path kyutai/moshiko-pytorch-bf16 \
  --audio /path/to/caller.wav \
  --out reply.wav
```

Or serve offline HTTP endpoints (`/generate` and `/v1/chat/completions`):

```bash
sgl-omni serve --model-path kyutai/moshiko-pytorch-bf16 --port 8000
```

```bash
curl -fS http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "kyutai/moshiko-pytorch-bf16",
  "messages": [{"role": "user", "content": ""}],
  "audios": ["/path/to/caller.wav"],
  "modalities": ["text", "audio"]
}'
```

## Differences from PersonaPlex

Moshi runs with the reference Moshi server's framing and prompt rules:

- **No voice or role prompt.** Each conversation starts from one frame with every stream at its initial token. Requests setting `voice`, `instructions`, or `text_prompt` return HTTP 400, and launching a session server with `--voice` or `--instructions` fails at startup. Realtime sessions ignore client `instructions` and advertise no voices.
- **Zero-lag caller framing.** The caller's first 80 ms frame is skipped and Mimi encodes from the second frame, so each caller frame is read one frame earlier than PersonaPlex reads it.
- **Output length.** A realtime session's first unit returns no audio and every later unit returns 80 ms. An offline reply is two frames (160 ms) shorter than the caller recording.

Sampling parameters, opt-in FP8 weights/KV, CUDA graph flags, non-CUDA backends, and unit tests are shared with [PersonaPlex](personaplex.md).
