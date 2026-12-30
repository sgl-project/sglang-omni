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

Everything runs on one GPU. On an 80 GB H100/H200, the LM reserves `mem_fraction_static=0.3` and both Mimi codec instances stay under 1 GB each; raise `--lm.engine.mem_fraction_static` on smaller GPUs. On Intel GPUs, follow [Intel XPU](#intel-xpu). On Intel Xeon CPUs, follow the [PersonaPlex Intel CPU section](personaplex.md#intel-cpu) with this checkpoint.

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

See [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-personaplex) for session flags, concurrency settings, and the `/v1/realtime` protocol.

### Interrupting the reply

`response.cancel` ends the reply at once and keeps the conversation. It is not available on Intel CPU. The model goes on hearing the caller and stays silent until the caller has spoken again: at least `--cancel_silence_frames` frames (12, about 1 s) and at most `--max_cancel_silence_frames` (125, 10 s). Audio that was already waiting when the cancel arrived is heard but not answered aloud. The answer to the new speech is a new response. The playground's stop button sends the event; the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-personaplex) has the details.

The model decides itself what to say after that. Most of the time it answers the new question; now and then it ends its old sentence first.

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

## Intel XPU

Follow the [Intel XPU installation guide](../other_platforms/installation_xpu.md), then download the checkpoint as in [Prerequisites](#prerequisites). Moshi was validated with `kyutai/moshiko-pytorch-bf16` on the 24 GB Intel Arc Pro B60. `kyutai/moshika-pytorch-bf16` and the playground page in a browser have not been tested on XPU.

Every command needs a larger `mem_fraction_static` than the default 0.3, which is below the model's weights on a 24 GB card. For live conversations:

```bash
sgl-omni serve \
  --model-path kyutai/moshiko-pytorch-bf16 \
  --variant session \
  --enable-realtime \
  --port 8000 \
  --lm.engine.mem_fraction_static 0.80
```

The server is ready 25 to 75 s after launch. The readiness check, the playground command and [interruption](#interrupting-the-reply) are the same as on other GPUs.

For one recording without a server:

```bash
python examples/run_personaplex.py \
  --model-path kyutai/moshiko-pytorch-bf16 \
  --audio /path/to/caller.wav \
  --out reply.wav \
  --lm.engine.mem_fraction_static 0.80
```

For recordings over HTTP, with the request of [Offline and HTTP serving](#offline-and-http-serving):

```bash
sgl-omni serve \
  --model-path kyutai/moshiko-pytorch-bf16 \
  --port 8000 \
  --lm.engine.mem_fraction_static 0.80
```

A 45 s recording took 26 s over HTTP, and 29 s as the first request after startup.

### XPU memory and settings

The KV cache takes what `mem_fraction_static` leaves after the weights, and its size limits the length of a conversation, at 12.5 positions per second:

| `mem_fraction_static` on a 24 GB card | KV cache | Longest conversation |
|---|---|---|
| 0.3 (default) | none | The server does not start |
| 0.70 | 4437 positions | About 5.9 minutes |
| 0.80 | The whole context, 8192 positions | About 10.9 minutes |

At 0.80 the live server holds about 21 GiB of the card.

Every stage of a live frame replays an XPU graph: Mimi encode, the backbone, the Depformer and Mimi decode.

| Setting | Default | On XPU |
|---|---|---|
| `--lm.engine.disable_cuda_graph` | `false` | Keep it: it also controls the XPU graphs. With `true` a frame takes about 95 ms and the conversation falls behind |
| `--lm.engine.quantization` | unset (BF16) | `fp8` saves 4 to 6 ms per frame; see [the comparison](#realtime-capacity-on-intel-xpu) |
| `--max_sessions` | 1 | Keep it: one card does not keep up with two conversations |
| `--warmup_units` | 4 | A short silent conversation before the server reports ready; `0` skips it, and the first caller then starts up to 1 s behind |

### Realtime capacity on Intel XPU

A conversation is live while the server takes in frames faster than one per 80 ms. On XPU the server encodes the next frame while the model still answers the last one, so a late conversation catches up sooner; at most two frames are in the pipeline, and a frame that arrives on time does not wait for another.

**Verified** on 24 GB Intel Arc Pro B60 cards, one server per card, Linux 6.17, each server limited to 16 hyperthreads. *Lag* is what the client sees from sending a frame to receiving its reply; every frame was answered in every row.

| Conversation | BF16 weights | FP8 weights |
|---|---|---|
| Shortest time per frame, with input waiting | 57 to 59 ms | 53 ms |
| Lag recovered per 10 s | 3.5 to 3.7 s | 5.0 s |
| Alone, 224 s: lag p50 / p99 / max | 75 / 80 / 84 ms | 70 / 72 / 108 ms |
| One busy thread on each of its CPUs, 16 s: max lag | 93 ms | 99 ms |
| Two busy threads on each of its CPUs, 16 s: max lag | 109 ms | 97 ms |
| Five busy threads on each of its CPUs, 8 s: max lag | 0.5 to 1.5 s | 0.8 to 1.1 s |

After the last case the conversation caught up within 1 to 4 s.

- **Sessions.** One conversation per card, enforced: `max_sessions` is 1 and a second caller gets HTTP 503. Two conversations on one card took at least 119 ms per frame. To serve more callers, start one server per card and send each caller to a free one.
- **First conversation.** The warm-up conversation adds 1.5 to 5 s to the startup. The first caller then saw a lag of at most 104 ms, against 787 to 1,029 ms without it.
- **FP8.** `--lm.engine.quantization fp8` is optional; BF16 is the default and the reference. In five calls each with four factual questions, BF16 answered 15 of 20 correctly and FP8 16 of 20. That is too small a sample to call the quality equal.
- **Interruption.** `response.done` arrived within 2.6 ms of `response.cancel`, with no audio of the old reply after it, also with 119 frames waiting. The answer to the next question began 0.07 to 0.23 s after its end.
- **Transcript.** The first word of a sentence can be missing from the text while the audio speaks it. The model does not produce that text token.

**CPU load.** The LM thread waits for the card by yielding its CPU, and Linux hands the CPU to a competing thread for a whole time slice, about 3 ms, at each yield. On XPU the server therefore asks for 100 µs slices for its own threads, which needs no privilege, changes no other process and takes effect from Linux 6.12. `SGLANG_OMNI_SCHEDULER_SLICE_US` sets another length, and `0` keeps the system's.

**Recommended**, not required:

- Start the server under `taskset -c <cpus>` with CPUs that no other job uses; every stage process inherits them. `lscpu -e` lists them. With 2 instead of 16 a frame takes about 4 ms less, because the CPUs stay warm, but other work on those 2 then has nowhere else to go.
- Leave the NUMA node and `OMP_NUM_THREADS` alone: a server on the far node was as fast, and no stage runs OpenMP work during a conversation.

**Overload.** The server never drops a caller's frame, since the model has to step on each one. If the load stays, the lag grows; with about 40 s of input waiting, further appends are refused with `buffer_overflow`. Lower the load, or reconnect to start again without the lag.

The log tells what happened. After 12 late frames in a row it warns, and while the conversation is behind it adds a line every 10 s such as:

```text
host load while behind: busiest thread scheduler-lm ran 92 ms and waited for a CPU 603 ms per second, on CPU 286 at 3599 MHz; all threads waited 999 ms per second; host load 32
```

A long wait means that other work holds the server's CPUs. A short wait with a low clock points to the host's power or thermal limit, and a short wait at a normal clock to the card. A summary of the frame ages follows when the conversation ends. For the time of each stage, use the [request profiler](../developer_reference/profiler.md).

No CPU placement protects a conversation from every load. In one earlier session frames took about 100 ms for 140 s while test suites ran on the shared host, and the lag reached 39.8 s. It never happened again, so its cause is not known.

### XPU troubleshooting

| Symptom | Cause and fix |
|---|---|
| Startup fails with `Loaded weights leave no GPU memory for the KV cache` | `mem_fraction_static` is too low for the card. The message names the minimum, 0.614 on a B60; use 0.80 |
| A second caller gets HTTP 503 | The card already holds a conversation. Start one server per card |
| A conversation ends with WebSocket close code 1013 and `session_capacity_exhausted` | It filled the KV cache. Reconnect to start a new one; `mem_fraction_static` 0.80 gives the longest |
| `/generate` or `/v1/chat/completions` fails on the live server | The `session` variant serves `/v1/realtime` only. Start the default pipeline without `--variant session` for recordings |
| The reply comes later and later | The server takes more than 80 ms per frame. Read the `host load while behind` line as described above, and check that no other process uses the card |
| The model stays silent after an interruption | It waits until the caller has spoken, and it sometimes chooses not to answer. Ask again |

## Differences from PersonaPlex

Moshi runs with the reference Moshi server's framing and prompt rules:

- **No voice or role prompt.** Each conversation starts from one frame with every stream at its initial token. Requests setting `voice`, `instructions`, or `text_prompt` return HTTP 400, and launching a session server with `--voice` or `--instructions` fails at startup. Realtime sessions ignore client `instructions` and advertise no voices.
- **Zero-lag caller framing.** The caller's first 80 ms frame is skipped and Mimi encodes from the second frame, so each caller frame is read one frame earlier than PersonaPlex reads it.
- **Output length.** A realtime session's first unit returns no audio and every later unit returns 80 ms. An offline reply is two frames (160 ms) shorter than the caller recording.

Sampling parameters, opt-in FP8 weights/KV, CUDA graph flags, non-CUDA backends, and unit tests are shared with [PersonaPlex](personaplex.md).
