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

### Interrupting the reply

`response.cancel` ends the reply at once and keeps the conversation: the model goes on hearing the caller, stays silent for `--cancel_silence_frames` frames (12, about 1 s) and then answers under a new response. The playground's stop button sends it. The model may finish the sentence it was stopped in, because it decides itself when to talk. The [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-personaplex) has the events.

### Realtime capacity on Intel XPU

Every 80 ms frame passes all stages before the next one starts, so a conversation is live while a frame takes less than 80 ms.

**Verified** on 24 GB Intel Arc Pro B60 cards, one server per card, Linux 6.17, each server limited to 16 hyperthreads of a host whose other cores were partly busy. *Frame* is the server's time for one frame; *lag* is what the client sees from sending a frame to receiving its reply. A frame is late when its server time passes 80 ms.

| Conversation | Weights | Frames | Frame p50 / p95 / p99 | Lag p50 / p99 / max | Late frames |
|---|---|---|---|---|---|
| Alone, 224 s | BF16 | 2,799 of 2,799 | 69 / 73 / 74 ms | 71 / 77 / 81 ms | 0 |
| Alone, 224 s | FP8 | 2,799 of 2,799 | 62 / 67 / 68 ms | 65 / 71 / 127 ms | 1 |
| One busy thread on each of its CPUs, 16 s | BF16 | 199 of 199 | 70 / 81 / 83 ms | 72 / 90 / 100 ms | 13 |
| One busy thread on each of its CPUs, 16 s | FP8 | 199 of 199 | 64 / 73 / 75 ms | 66 / 103 / 130 ms | 0 |
| The same with `SGLANG_OMNI_SCHEDULER_SLICE_US=0` | BF16 | 155 of 199 | 64 / 315 / 320 ms | 6.7 / 9.4 / 9.5 s | 51 of 153 timed |
| Two busy threads on each of its CPUs, 16 s | BF16 | 199 of 199 | 80 / 114 / 117 ms | 734 / 1,002 / 1,012 ms | 28 of 52 timed |
| Two busy threads on each of its CPUs, 16 s | FP8 | 199 of 199 | 68 / 98 / 106 ms | 83 / 644 / 646 ms | 4 of 52 timed |

- **Sessions.** One conversation per card, enforced: `max_sessions` is 1 and a second caller gets HTTP 503. Two conversations on one card took at least 119 ms per frame. Up to three servers on separate cards ran at once at the normal frame time. To serve more callers, start one server per card and send each caller to a free one.
- **First conversation.** The warm-up conversation adds 1.5 to 5 s to the startup. The first caller then saw a lag of at most 90 ms, against 787 to 1,029 ms without it.
- **FP8.** `--lm.engine.quantization fp8` shortens the LM step from 45 to about 40 ms. Replies stayed sensible in short conversations; no quality benchmark was run.
- **Attention.** `--lm.engine.attention_backend intel_xpu` made no measurable difference.
- **Interruption.** `response.done` arrived within 2.3 ms of `response.cancel` with no audio of the old reply after it, over 8 interruptions in one 48 s conversation; every caller frame was still answered.

**CPU load.** The LM thread waits for the card by yielding its CPU, and Linux hands the CPU to a competing thread for a whole time slice, about 3 ms, at each yield. On XPU the server therefore asks for 100 µs slices for its own threads, which needs no privilege, changes no other process and takes effect from Linux 6.12. `SGLANG_OMNI_SCHEDULER_SLICE_US` sets another length, and `0` keeps the system's. One competing thread per CPU of the server then costs a few milliseconds; two per CPU are too many for BF16 weights.

**Recommended**, not required:

- Start the server under `taskset -c <cpus>` with 16 or so CPUs that no other job uses; every stage process inherits them. `lscpu -e` lists them.
- Leave the NUMA node and `OMP_NUM_THREADS` alone: a server on the far node was as fast, and no stage runs OpenMP work during a conversation.
- Prefer FP8 weights on a host with other CPU work.

**Overload.** The server never drops a caller's frame, since the model has to step on each one. A conversation that fell behind catches up by the time each frame leaves of its 80 ms: BF16 weights recovered 0.9 s of lag per 10 s. It logs a warning after 12 late frames in a row, a line when it has caught up, and a summary when the conversation ends. If the load stays, the lag grows; with about 40 s of input waiting, further appends are refused with `buffer_overflow`. Lower the load, or reconnect to start again without the lag.

CPU placement does not protect a conversation from every load. In one session of 224 s, frames took about 100 ms for the first 140 s while three test suites ran on the shared host; the lag reached 39.8 s and shrank by 0.9 s per 10 s afterwards. Every stage was slower at once, and a server with FP8 weights on another card fell behind too. The same suites repeated later had no such effect, so the cause is not known. A host shared with heavy jobs has no real-time guarantee.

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
