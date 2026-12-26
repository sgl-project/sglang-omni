# LLaVA-OneVision-2.5

LLaVA-OneVision-2.5 answers questions about text, images and videos, in text. It comes in two sizes, [4B](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct) and [9B](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct), which share the commands and fields on this page. It takes no audio and produces no speech; the [voice assistant](#voice-assistant) adds both with two other models.

| Mode | Endpoint | Use it for |
|---|---|---|
| Chat | `/v1/chat/completions` | One request, one reply, in text, streamed or whole |
| [Streaming sessions](#streaming-sessions) | `/v1/session` | Watching a live stream of frames and answering while it goes on |
| [Voice assistant](#voice-assistant) | `/v1/realtime` | Talking with the model while it watches a camera |

## Quick start

### Installation requirements

Follow [Installation](../get_started/installation.md), then run the commands on this page from the repository root. The server needs one CUDA GPU.

Video input needs `decord`, which is published for Linux x86_64 only and is installed there with SGLang-Omni. On other platforms, text and image requests work and a video request fails with an error that names `decord`.

### Start the server and check readiness

Serve the 4B model:

```bash
sgl-omni serve --model-path lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct --port 8000
```

Or the 9B model:

```bash
sgl-omni serve --model-path lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct --port 8000
```

In another terminal, check readiness:

```bash
curl -fS http://localhost:8000/health
```

The server is ready when this returns HTTP 200 with `"status": "healthy"`.

## Send a chat request

### Image

With a content part:

```bash
curl -fS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "tests/data/cars.jpg"}},
      {"type": "text", "text": "Describe this image."}
    ]}],
    "max_tokens": 256
  }'
```

With the top-level `images` field:

```bash
curl -fS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Describe this image."}],
    "images": ["tests/data/cars.jpg"],
    "max_tokens": 256
  }'
```

The answer is in `choices[0].message.content`. Add `"stream": true` to receive it as it is generated.

### Video

With a content part:

```bash
curl -fS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": [
      {"type": "video_url", "video_url": {"url": "tests/data/draw.mp4"}},
      {"type": "text", "text": "What is happening in this video?"}
    ]}],
    "video_fps": 1,
    "max_tokens": 256
  }'
```

With the top-level `videos` field:

```bash
curl -fS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is happening in this video?"}],
    "videos": ["tests/data/draw.mp4"],
    "video_fps": 1,
    "max_tokens": 256
  }'
```

A local path, an HTTP URL and a data URL are all accepted. `--allowed-local-media-path` and `--allowed-media-domain` restrict where media may come from.

### Several images and videos

A request may carry any number of images and videos, mixed, as long as the prompt fits in the context. They keep the order of the message. Media in the top-level fields are placed before the parts of the final user message, images first and then videos.

When one request holds both pictures and videos, the processing code in the checkpoint pairs the pads with the wrong features or writes a wrong number of pads. The server therefore prepares each picture and video on its own and joins them in message order.

### Media limits

One request may bring at most this much media. The bytes are those of the encoded file, however it was sent.

| Item | Limit |
|---|---|
| One image | 64 MiB, and 134217728 pixels (128 × 1024 × 1024) |
| One video | 1 GiB, and 67108864 pixels (64 × 1024 × 1024) per frame |
| All images and videos of a request | 2 GiB, and 300 seconds to fetch and decode them |
| A local path | An ordinary file, not a pipe or a device |
| The address of an image or video, a URL or a path | 16384 characters; inline data is not an address |

A video whose frame size cannot be read from the file is refused.

A picture may be JPEG, PNG, WebP, GIF, BMP or TIFF. Of an animated or multi-page file, only the first picture is read.

## Video options

The options are top-level fields of the request and apply to every video in it.

| Field | Default | Effect |
|---|---|---|
| `video_fps` | unset | Frames sampled per second of video, at least one frame |
| `video_max_frames` | 64 | Most frames taken from one video, from 1 to 768 |
| `video_min_pixels` | 153664 | Smallest area of the first resize, at most 1605632 |
| `video_max_pixels` | 153664 | Largest area of the first resize, at most 1605632 |

Without `video_fps`, a video shorter than 10 seconds gives 8 frames, one shorter than 30 seconds gives 16, and a longer one gives `video_max_frames`. `video_max_frames` does not lower the 8 or the 16; set `video_fps` to take fewer frames from a short video. A video with fewer frames than that gives all of them.

A frame is resized twice: first within these limits, then to sides that are multiples of 48. The final area can therefore be a little outside the limits.

The defaults of 153664 apply when a request sets neither pixel limit. If it sets only `video_max_pixels`, the minimum is 200704, so a maximum below 200704 still enlarges small frames to 200704. If it sets only `video_min_pixels`, the maximum is 1605632.

## Generation defaults

A request that sets no sampling values is answered greedily. Without `max_tokens`, an answer has at most 2048 tokens, and fewer when less of the context is left.

| Field | Accepted values |
|---|---|
| `temperature` | From 0 to 100; 0 is greedy |
| `top_p` | Above 0, up to 1 |
| `top_k` | -1, or from 1 to the vocabulary size |
| `min_p` | From 0 to 1 |
| `repetition_penalty` | From 0.01 to 2 |
| `presence_penalty` | From -2 to 2 |
| `stop` | Strings that are not empty, at most 1024 bytes together |
| `seed` | A signed 64-bit integer |

Values in `stage_sampling.thinker` or `stage_params.thinker` replace those of the request, except `stop`: the stop strings of the request and of both fields all apply and count together toward the 1024 bytes.

## Errors

These requests are refused with status 400. A streamed request reports the same code in an error event.

| Request | Reason |
|---|---|
| An image or video that cannot be fetched or decoded | The media is damaged, unreachable, not allowed or not an ordinary file |
| Media over a byte, pixel or time limit | See [Media limits](#media-limits) |
| A sampling value out of range | See [Generation defaults](#generation-defaults) |
| `audios`, or an audio content part | The model takes no audio |
| `use_audio_in_video` set to true | The model takes no audio |
| `modalities` other than `["text"]` | The only output is text |
| `video_total_pixels` | Not supported; use `video_max_pixels` and `video_max_frames` |
| A video option out of range, or `video_min_pixels` above `video_max_pixels` | See [Video options](#video-options) |
| A control token of the model, such as `<\|image_pad\|>`, written in a text | User text must not act as a control token |
| A message role other than `system`, `user` or `assistant` | Not part of the chat format |
| A prompt longer than the limit under [Configuration](#configuration) | Send fewer or smaller images and frames, or raise the context length |

## Configuration

The context holds 32768 tokens, prompt and answer together, and a prompt may have at most 3 tokens fewer than that. If the engine's token pool is smaller than the context length, because `--thinker.engine.max_total_tokens` is set lower or the GPU has too little memory, the prompt limit is a few tokens below the size of the pool instead. Change the context when starting the server:

```bash
sgl-omni serve --model-path lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct --port 8000 \
  --thinker.engine.context_length 65536
```

Up to 16 requests generate at the same time by default.

## Performance

Measured on one H100 80 GB in bfloat16 with the 50-question Video-MME subset used by CI, at 2 frames per second, at most 128 frames and 401408 pixels per frame, about 12900 prompt tokens per request. Correct answers are counted with the repository's scorer at concurrency 16; the reference implementation has 31 with the 4B and 33 with the 9B checkpoint.

| Checkpoint | Concurrency | Requests/s | First token, median | Whole answer, median and p95 | Correct of 50 |
|---|---|---|---|---|---|
| 4B | 1 | 0.56 | 1.3 s | 1.8 and 2.6 s | |
| 4B | 4 | 1.20 | 1.8 s | 3.0 and 6.2 s | |
| 4B | 16 | 1.44 | 4.8 s | 9.9 and 22.1 s | 31 |
| 9B | 1 | 0.64 | 1.5 s | 1.5 and 2.7 s | |
| 9B | 4 | 1.26 | 2.4 s | 2.6 and 5.0 s | |
| 9B | 16 | 1.24 | 11.3 s | 11.4 and 14.9 s | 33 |

The rows at concurrency 1 use the first 25 questions. The 9B answers have about 9 tokens and the 4B answers about 90, so from concurrency 4 on the 9B model is limited by reading the videos.

## Streaming sessions

The `session` variant takes a live stream of frames and questions and answers while it watches. Every append from the client is one step. At each step the model samples a control token: it stays silent or it starts an answer. An answer is written in the background while later steps go on, a session writes up to three at once, and a later step knows what a finished answer said. Questions and answers are text, and the model hears nothing: there is no audio input and no speech output. Controls and answers are greedy.

### Start a session server

```bash
sgl-omni serve --model-path lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct \
  --variant session --enable-realtime --port 8000
```

Use `lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct` for the 9B model. `serve` refuses the variant without `--enable-realtime`, which mounts `/v1/session`. The server is ready when `curl -fS http://localhost:8000/health` returns HTTP 200. Video files are decoded by the client, so the server does not need `decord` for a session.

| Option | Default | What it sets | What it costs |
|---|---|---|---|
| `--max_sessions` | 2 | Sessions open at the same time | Each session reserves two contexts and its answers in KV memory, and five recurrent state slots at the default of three answers, all at startup |
| `--max_answers_per_session` | 3 | Answers one session writes at the same time | Each one reserves `answer_max_tokens + 1` KV tokens and one state slot per session, and running answers share the GPU with the steps |
| `--answer_max_tokens` | 256 | Longest answer | It is reserved for every answer, and a step keeps as much free in its history, so a larger value rebuilds the history sooner |
| `--answer_history` | `shared` | `shared`: an answer reads the history of its session in place. `recomputed`: it computes the history again | `recomputed` reserves one more context for every answer, about 10 GiB in total instead of 4 at the defaults, and reads the whole history again for each answer |
| `--thinker.engine.context_length` | 32768 | Tokens of one session's history | Two contexts per session are reserved, because running answers keep the old history after a rebuild. A shorter context rebuilds sooner and lowers the limits on questions and instructions |

### Reserved memory

The server reserves the memory of every session at its largest and does not start unless all of it fits. In KV tokens that is, for each session, two contexts and `max_answers_per_session` answers of `answer_max_tokens + 1` tokens. The defaults need 132614 tokens at 32 KiB each, about 4 GiB, beside the weights. Each recurrent state slot takes about 49 MiB more, and the defaults use 11 slots.

A server that cannot hold this, or whose context cannot hold one step with its answer, stops with a message that says what it needs, what it has and what to change:

| Message names | Change |
|---|---|
| `KV tokens` | Raise `--thinker.engine.mem_fraction_static`, and `--thinker.engine.max_total_tokens` if it is set, or lower `--thinker.engine.context_length`, `--max_sessions` or `--max_answers_per_session` |
| `recurrent state slots` | Raise `--thinker.engine.max_mamba_cache_size`, or lower `--max_sessions` or `--max_answers_per_session` |
| `request rows` | Raise `--thinker.engine.max_running_requests`, or lower `--max_sessions` or `--max_answers_per_session` |
| `a step with an answer of ... tokens` | Lower `--answer_max_tokens` or raise `--thinker.engine.context_length` |

### Python client

This client sends one frame a second from a folder of pictures or from a video file, asks one question with the first frame, and prints every control and every piece of answer text as it arrives. It uses `websockets`, `msgpack`, `av` and Pillow, which are installed with SGLang-Omni. Save it as `session_client.py` and run `python session_client.py tests/data/draw.mp4 "What is being drawn?"`.

```python
import asyncio
import io
import sys
from pathlib import Path

import av
import msgpack
import websockets
from PIL import Image

URL = "ws://localhost:8000/v1/session"


def read_frames(source):
    """One picture per second of a video, or every picture of a folder in name order."""
    if Path(source).is_dir():
        for path in sorted(Path(source).iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                yield Image.open(path)
    else:
        with av.open(source) as container:
            next_second = 0.0
            for frame in container.decode(video=0):
                if frame.time >= next_second:
                    next_second += 1.0
                    yield frame.to_image()


def encode_frame(image):
    """A JPEG that is well below the 1 MiB limit of an append."""
    image = image.convert("RGB")
    image.thumbnail((896, 896))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def pack(message):
    return msgpack.packb(message, use_bin_type=True)


def append_message(seq, payload, *, eos=False):
    """seq counts from 0 without gaps; the time of a step is its second of the stream."""
    chunk = {
        "modality": "video",
        "t_start_ms": seq * 1000.0,
        "duration_ms": 0.0,
        "seq": seq,
        "payload": payload,
        "format": None if eos else "frames",
        "eos": eos,
        "turn": None,
    }
    return pack({"op": "append", "chunk": chunk})


async def send_stream(socket, source, question, finished_steps):
    loop = asyncio.get_running_loop()
    start = loop.time()
    seq = 0
    for image in read_frames(source):
        await asyncio.sleep(max(0.0, start + seq - loop.time()))
        payload = {"frames": [encode_frame(image)], "text": question if seq == 0 else None}
        await socket.send(append_message(seq, payload))
        await finished_steps.get()
        seq += 1
    # The empty end of input is finished once every running answer has ended.
    await socket.send(append_message(seq, b"", eos=True))
    await finished_steps.get()
    await socket.send(pack({"op": "close"}))


async def receive_messages(socket, finished_steps):
    async for data in socket:
        message = msgpack.unpackb(data, raw=False)
        if message["op"] == "error":
            raise RuntimeError(message["message"])
        elif message["op"] == "rejected":
            raise RuntimeError(message["reason"])
        elif message["op"] == "closed":
            return
        elif message["op"] == "output":
            chunk = message["chunk"]
            if chunk["kind"] == "input_done":
                finished_steps.put_nowait(chunk["input_seq"])
                continue
            event = chunk["payload"]
            if event["event"] == "control":
                print(f"step {event['step']}: {event['control']}", flush=True)
            elif event["event"] == "text":
                print(f"answer {chunk['turn']}: {event['text']!r}", flush=True)
            elif event["event"] == "end":
                print(f"answer {chunk['turn']} ended: {event['end_reason']}", flush=True)
    raise RuntimeError("the server closed the connection")


async def main(source, question):
    async with websockets.connect(URL, max_size=None) as socket:
        await socket.send(pack({"op": "open", "params": {}}))
        reply = msgpack.unpackb(await socket.recv(), raw=False)
        if reply["op"] != "opened":
            raise RuntimeError(reply["message"])
        finished_steps = asyncio.Queue()
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(receive_messages(socket, finished_steps))
            tasks.create_task(send_stream(socket, source, question, finished_steps))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
```

The client waits for each step to finish before it sends the next frame, so a slow step delays the stream instead of filling the server's queue. The printed pieces of different answers can be interleaved; `turn` says which answer each belongs to.

### What the client sends

Every message is one msgpack map in a binary WebSocket frame.

| Message | Fields | Meaning |
|---|---|---|
| `{"op": "open", "params": {...}}` | `params.instructions`, optional | The first message. `instructions` replaces the default system prompt; a blank string keeps the default |
| `{"op": "append", "chunk": {...}}` | A chunk whose `payload` is `{"frames": [bytes, ...], "text": str or None}` | One step, with frames, a question or both |
| `{"op": "append", "chunk": {...}}` | A chunk with `payload` `b""`, `duration_ms` 0 and `eos` true | The empty end of input, which runs no step |
| `{"op": "control", "chunk": {...}, "stages": ["thinker"], "should_preempt": True}` | See [Cancel, end and close](#cancel-end-and-close) | Cancels one answer. Any other control ends the session with an error |
| `{"op": "close"}` | None | Ends the session |

A chunk has the fields `modality`, `t_start_ms`, `duration_ms`, `seq`, `payload`, `format`, `eos` and `turn`. The `seq` of the appends counts up from 0 without gaps. `t_start_ms` is the time of the step in the stream and never goes back; all frames of one append share it, and the model is told it.

### What the server sends

| Message | Meaning |
|---|---|
| `{"op": "opened", "session": {...}}` | The session is open |
| `{"op": "accepted", "seq": n}` | The append is queued |
| `{"op": "rejected", "seq": n, "reason": ...}` | Too many appends are waiting; send this `seq` again |
| `{"op": "controlled", "seq": n}` | The control was delivered |
| `{"op": "output", "chunk": {...}}` | An event or the end of an append, described below |
| `{"op": "closed"}` | The session is closed |
| `{"op": "error", "message": ...}` | The session failed; the connection closes with code 1011 |

An output chunk with `kind` `input_done` says that the append with the sequence number `input_seq` is finished. An output chunk with `kind` `data` has `format` `llava_onevision.event`, the time of its step in `t_start_ms`, the number of its answer in `turn`, and one of these payloads:

| `event` | Other payload fields | `turn` | Sent |
|---|---|---|---|
| `control` | `step`, `control` (`silence` or `response`), `answer` | None | Once for every step. `answer` is the number of the answer it starts, or None |
| `start` | `step`, `text` (empty), `end_reason` (None) | Answer number | Once, before the first text or the end of an answer |
| `text` | `step`, `text`, `end_reason` (None) | Answer number | Each time there is more text, grouped about every 50 ms |
| `end` | `step`, `text` (empty), `end_reason` | Answer number | Once |

`step` is the `seq` of the append, so in an answer event it names the step that caused the answer. Answers are numbered from 0 in each session. Events of an answer keep arriving while later steps run.

| `end_reason` | When | Remembered by later steps |
|---|---|---|
| `finished` | The model ended the answer | Yes |
| `length` | The answer reached `--answer_max_tokens`; what was written is still sent | No |
| `cancelled` | The client cancelled it | No |
| `evicted` | A new answer started while the session already had `--max_answers_per_session` running, so the oldest one ended | No |
| `capacity` | The engine had no room for the answer, or the history it reads was given up: the history was rebuilt a second time while the answer was still running, or a step came after a failed one | No |

A finished answer is remembered from the next step on. One that spells the model's image placeholder in ordinary text is not remembered either.

### Cancel, end and close

To cancel answer 0 while it runs, send this control, the only one a session takes. The `seq` of a control is only repeated in the `controlled` reply. Cancelling an answer that already ended does nothing.

```python
chunk = {
    "modality": "control", "t_start_ms": 0.0, "duration_ms": 0.0, "seq": 0,
    "payload": {"answer": 0}, "format": "llava_onevision.cancel_answer",
    "eos": False, "turn": None,
}
await socket.send(pack({"op": "control", "chunk": chunk, "stages": ["thinker"], "should_preempt": True}))
```

With `should_preempt` false the control waits behind the append in progress, which behind an end of input means until every answer has ended.

The empty end of input is finished, with its `input_done`, after every running answer has ended. It waits 30 seconds at most, like any append, and a session whose answers need longer fails with an error. No append may follow it. `close` cancels the answers that still run, and no more of their events are sent.

### Session limits

| Limit | Value |
|---|---|
| Sessions at once | `--max_sessions`, 2 by default. A further one is refused at `open` |
| Frame format | JPEG, PNG or WebP |
| Frames per append | 16 |
| Frame size | At most 4096 × 4096 pixels as sent; scaled to at most 258048 pixels |
| Append size | At most 1 MiB, frames and text together |
| Question | At most `context_length // 64` tokens as stored, which is JSON-escaped (512 by default), and 16 characters for each of those tokens |
| Instructions | At most `context_length // 8` tokens (4096 by default) |
| Text | No control tokens of the model |
| Idle time | A session closes after 300 seconds without input; `--realtime-idle-timeout-s` does not change this |

A frame or a question that breaks a limit ends the session with an `error` that says why, and so does a control other than `llava_onevision.cancel_answer`. Open a new session to continue.

A client that disconnects frees its running answers at once. The server sets no limit on how long an answer may wait for room. With the environment variable `SGLANG_REQ_WAITING_TIMEOUT` set to a number of seconds, an answer that waits longer ends and its session fails with `Request waiting timeout reached.`

### Long sessions

When the next step would no longer fit in the context, together with its control and a full answer, the history is rebuilt. The new history holds the system prompt, the latest 32 questions and 32 answers of the steps left out, and as many of the latest steps as fit while the whole takes at most half the context. When the new history is still too long, the oldest of those questions and answers are given up until it has room, and after them the oldest of the finished answers that wait to enter the step. Frames of the steps left out are gone. Running answers go on and keep reading the old history.

A step is refused, and the session ends with an error, only when the instructions and the step alone leave no room for an answer, as with long instructions, many large frames and a short context.

### Not served by this variant

`/v1/realtime`, `/v1/chat/completions` and audio are not served. `/v1/realtime` answers a session update with a `not_supported` error that points to `/v1/session`. Start the default variant for chat.

### Session performance

Measured on one H100 80 GB.

Over `/v1/session`, one frame and one question per second for 40 seconds. The step time runs from sending an append until its `input_done`. The answers of this load are short, so they rarely overlap.

| Measure | 4B, one session | 4B, two sessions | 9B, one session | 9B, two sessions |
|---|---|---|---|---|
| Step time, median, p95 and largest | 33, 38 and 191 ms | 32, 34 and 35 ms | 35, 45 and 195 ms | 35, 39 and 43 ms |
| Whole answer, median and largest | 82 and 98 ms | 80 and 90 ms | 286 and 297 ms | 286 and 292 ms |

With three answers running, measured in process, without the network and the server's coordinator. The step time runs from the second a frame is due until its step has finished, which includes decoding and encoding the picture. Answers are forced to go on for up to 1024 tokens, and the histories start nearly full, so each session is rebuilt once.

| Measure | 4B, one session | 4B, two sessions | 9B, one session | 9B, two sessions |
|---|---|---|---|---|
| Step time without the rebuild, median and largest | 129 and 159 ms | 150 and 214 ms | 162 and 198 ms | 192 and 276 ms |
| Step that rebuilds the history | 466 ms | 462 and 815 ms | 674 ms | 657 and 1191 ms |
| Control to first text, median and largest | 25 and 38 ms | 24 and 353 ms | 21 and 23 ms | 24 and 533 ms |

The rebuild of one session holds up the other: the largest times with two sessions come from there.

Start of an answer, by length of the history: the time from the control to the first text, with one answer at a time, measured in process on an otherwise idle engine. A shared answer adds 1 KV slot for its first token, and a recomputed one adds its whole history besides.

| History tokens | 4B, shared | 4B, recomputed | 9B, shared | 9B, recomputed |
|---|---|---|---|---|
| 1,200 | 17 to 19 ms | 27 to 29 ms | 18 to 20 ms | 40 to 43 ms |
| 8,200 | 17 to 22 ms | 149 to 156 ms | 18 to 19 ms | 246 to 251 ms |
| 30,000 | 20 to 27 ms | 599 to 608 ms | 20 to 22 ms | 925 to 953 ms |

## Voice assistant

The voice assistant hears a user through a microphone, watches a camera and answers in speech, on `/v1/realtime`. Qwen3-ASR turns what the user says into questions, LLaVA-OneVision-2.5 gets the questions and one picture a second, and Qwen3-TTS speaks its answers. It also speaks without being asked when the model finds something worth saying in the picture, and a user who starts to talk stops the reply.

### Start a voice server

Install the dependencies of [Qwen3-ASR](qwen3_asr.md) and [Qwen3-TTS](qwen3_tts.md), and run the command from the repository root, because the launch file names a reference recording by its path there:

```bash
sgl-omni serve --config examples/llava_onevision2_5/voice.yaml --enable-realtime --port 8000
```

For the 9B model, add its path:

```bash
sgl-omni serve --config examples/llava_onevision2_5/voice.yaml \
  --model-path lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct \
  --enable-realtime --port 8000
```

The command starts Qwen3-ASR-1.7B on port 8002 and Qwen3-TTS-12Hz-1.7B-Base on port 8005, unless something already answers there, and then the model, all on one GPU. It also loads Smart Turn, a small model that hears whether a pause ends what the user says. Without internet access, fetch it before, with `hf download pipecat-ai/smart-turn-v3 smart-turn-v3.2-gpu.onnx`, or name the file with `--turn_detection.factory.model_path`. The server is ready when this returns JSON with `"interaction":"turn_based"` and `"input_modalities":["audio","image"]`:

```bash
curl -fS http://localhost:8000/v1/realtime/capabilities
```

The launch file is for a GPU with 80 GB. It gives the model half of the card, weights included, and leaves the rest to the two speech services. [Voice performance](#voice-performance) lists the memory in use. The model reserves its sessions as described under [Reserved memory](#reserved-memory); if the server stops because `KV tokens` are missing, raise `--thinker.gpu_memory_fraction` here instead of `--thinker.engine.mem_fraction_static`.

| Option | Default | What it sets |
|---|---|---|
| `--thinker.gpu_memory_fraction` | 0.5 | Share of the card for the model |
| `--max_sessions` | 2 | Conversations at the same time |
| `--session_nodes.voice.is_proactive` | `true` | `false`: the model speaks only when it was asked. The capabilities report it as `proactive_output` |
| `--session_nodes.voice.frame_interval_ms` | 1000 | Time between two pictures for the model, from 200 to 10000 |
| `--turn_detection.factory.eagerness` | `medium` | How readily a pause ends what the user says: `low`, `medium` or `high`, see [End of an utterance](#end-of-an-utterance) |
| `--session_nodes.tts.language` | `auto` | Language tag of the speech, see [Voice limits](#voice-limits) |

`--answer_max_tokens`, `--max_answers_per_session`, `--answer_history` and `--thinker.engine.context_length` work as in a [session server](#start-a-session-server).

### Voice demo

Talk to the server through the microphone and the camera of a browser. With the voice server running, start the page from the repository root on the same machine:

```bash
python playground/cascade/app.py --api-base http://127.0.0.1:8000 --port 8090
```

Open <http://localhost:8090> in Chrome, click **Start talking** and allow the microphone, then turn on the camera with the camera button. Until then the model has no pictures. Nothing else needs to be set; the settings panel can replace the system prompt and change what ends an utterance. Speaking, or the stop button, stops the reply. If the server is remote, forward the port of the page as described under [Browser Demo](../developer_reference/full_duplex_guide.md#browser-demo), because a browser gives microphone and camera only to `localhost` and HTTPS pages.

### Voice client

This client plays a recording and a video to the server as if they came from a microphone and a camera, prints what was heard and answered, and saves the speech of all replies to `reply.wav`. The recording must be 16 kHz mono PCM16. It uses `websockets`, `av` and Pillow, which are installed with SGLang-Omni. Save it as `voice_client.py` and run `python voice_client.py tests/data/query_to_draw.wav tests/data/draw.mp4`.

```python
import asyncio
import base64
import io
import json
import math
import sys
import wave
from itertools import count

import av
import websockets

URL = "ws://localhost:8000/v1/realtime"
UNIT_MS = 200
UNIT_BYTES = 6400  # 200 ms of 16 kHz mono PCM16


def read_speech(path):
    with wave.open(path) as recording:
        if recording.getparams()[:3] != (1, 2, 16000):
            raise ValueError("the recording must be 16 kHz mono PCM16")
        return recording.readframes(recording.getnframes())


def read_pictures(path):
    """One JPEG per second of the video, well below the limit of 512 KiB."""
    pictures = []
    with av.open(path) as container:
        for frame in container.decode(video=0):
            if frame.time >= len(pictures):
                image = frame.to_image()
                image.thumbnail((896, 896))
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=90)
                pictures.append(buffer.getvalue())
    return pictures


def encode(data):
    return base64.b64encode(data).decode("ascii")


async def send_stream(send, speech, pictures):
    """Send at the pace of a microphone; the audio is the clock of the conversation."""
    loop = asyncio.get_running_loop()
    start = loop.time()
    unit_count = max(math.ceil(len(speech) / UNIT_BYTES), len(pictures) * 1000 // UNIT_MS)
    for unit in range(unit_count):
        await asyncio.sleep(max(0.0, start + unit * UNIT_MS / 1000 - loop.time()))
        second, rest = divmod(unit * UNIT_MS, 1000)
        if rest == 0 and second < len(pictures):
            await send(
                "sglang.input_image.append",
                image=encode(pictures[second]),
                sglang={"t_ms": second * 1000.0},
            )
        audio = speech[unit * UNIT_BYTES : (unit + 1) * UNIT_BYTES]
        await send(
            "input_audio_buffer.append",
            audio=encode(audio.ljust(UNIT_BYTES, b"\0")),
            sglang={"seq": unit},
        )
    await send("sglang.input_audio.end")


async def main(speech_path, video_path):
    speech, pictures = read_speech(speech_path), read_pictures(video_path)
    reply_audio = bytearray()
    event_numbers = count()
    async with websockets.connect(URL, max_size=None) as socket, asyncio.TaskGroup() as tasks:

        async def send(event_type, **fields):
            event = {"type": event_type, "event_id": f"event-{next(event_numbers)}", **fields}
            await socket.send(json.dumps(event))

        async for message in socket:
            event = json.loads(message)
            if event["type"] == "session.created":
                session = {"type": "realtime", "output_modalities": ["text", "audio"]}
                await send("session.update", session=session)
            elif event["type"] == "session.updated":
                tasks.create_task(send_stream(send, speech, pictures))
            elif event["type"] == "conversation.item.input_audio_transcription.completed":
                print(f"heard: {event['transcript']}", flush=True)
            elif event["type"] == "response.output_text.delta":
                print(event["delta"], end="", flush=True)
            elif event["type"] == "response.output_audio.delta":
                reply_audio += base64.b64decode(event["delta"])
            elif event["type"] == "response.done":
                response = event["response"]
                print(f"\n[{response['status']}: {response['status_details']['reason']}]", flush=True)
            elif event["type"] == "sglang.input_audio.drained":
                # Every question is answered and every reply has been sent.
                await send("session.close")
            elif event["type"] == "session.closed":
                break
            elif event["type"] == "error":
                raise RuntimeError(event["error"]["message"])
        else:
            raise RuntimeError("the server closed the connection")
    with wave.open("reply.wav", "wb") as recording:
        recording.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        recording.writeframes(reply_audio)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
```

A client that plays the reply while it arrives gets up to a second of audio ahead of time, and after `sglang.input_audio.end` all of the rest as soon as it is there. When a reply is cancelled, the client must stop playing and drop what it has not played yet.

### Voice events

Every message is one JSON text message with a `type`, and those of the client also need an `event_id`. The events are those of the [streaming cascade](../developer_reference/full_duplex_guide.md#cascade-protocol), with pictures added.

| The client sends | Fields | Meaning |
|---|---|---|
| `session.update` | `session` with `type` `realtime` and `output_modalities`; `instructions`, optional | The first event. `instructions` replaces the system prompt and cannot change later |
| `sglang.input_image.append` | `image`, a base64 JPEG or PNG; `sglang.t_ms`, its time in the audio | At most one picture for every 200 ms of audio, sent before that audio, and at most 512 KiB |
| `input_audio_buffer.append` | `audio`, base64 PCM16 at 16 kHz mono; `sglang.seq`, counted from 0 | The microphone at the pace it records, silence included |
| `response.cancel` | None | Stops the open response, and everything that the model would say by itself about the pictures it has, unless it may still answer a question that ended with `empty_turn`. A picture that was sent just before the cancel can still bring a remark. Later questions and late answers that already wait are still spoken |
| `input_audio_buffer.commit` | None | Ends an utterance by hand, see [End of an utterance](#end-of-an-utterance) |
| `sglang.input_audio.end` | None | Ends the input; no audio may follow. The last question is still answered, but the model gets no further picture for anything else |
| `session.close` | None | Ends the conversation |

| The server sends | When |
|---|---|
| `input_audio_buffer.speech_started`, `input_audio_buffer.speech_stopped` | The user starts to speak, and a pause has ended the utterance |
| `conversation.item.input_audio_transcription.completed` | An utterance is recognized. One without words, or with only a filler such as "um", gets no response. When the user speaks again before it arrives, its `item_id` can be that of the later speech |
| `response.created` | A question was recognized, or something the model says without being asked begins. While another response is open, it comes when that one has ended |
| `response.output_text.delta`, `response.output_audio.delta` | The text of the reply, and its speech as base64 PCM16 at 24 kHz mono. A time that the model writes in front of an answer, such as `At 12 seconds:`, is left out of both |
| `response.done` | The reply has ended, see below |
| `sglang.input_audio.drained` | After the end of the input, once every question is answered and every reply is sent |
| `error` | A message was refused, or the conversation failed. `admission_rejected` means that `--max_sessions` conversations are open; send `session.update` again within 60 seconds of connecting (`--realtime-session-update-timeout-s`), or connect again |

Every question gets exactly one response, which ends in one of these ways:

| Status and reason in `response.done` | Meaning |
|---|---|
| `completed`, `stop` | The reply was spoken to its end |
| `completed`, `empty_turn` | The model gave no answer to the question. It may still answer later, in a response of its own |
| `cancelled`, `interrupted` | The user spoke over the reply, or spoke again before its first word, or the client cancelled it, or too many questions waited, see [Voice limits](#voice-limits). Nothing of this response follows |
| `incomplete`, `max_output_tokens` | The model did not finish the answer, for example at `--answer_max_tokens`. It may have been cut off before its first word |
| `failed`, `speech_error` | The speech service failed, or sent no audio or audio that cannot be played. The conversation goes on |

### End of an utterance

A client chooses what ends an utterance with `turn_detection`, in the first `session.update` or in a later one:

| `turn_detection` | An utterance ends |
|---|---|
| Not set, or `{"type": "semantic_vad", "eagerness": "medium"}` | After a pause, whose length depends on how finished the speech sounds to Smart Turn: 250 ms, 640 ms or 2 s. With `high` it is 200 ms, 320 ms or 1.2 s, and with `low` 500 ms, 1.2 s or 3 s |
| `{"type": "server_vad", "silence_duration_ms": 800}` | After this silence, whatever was said. Always send `silence_duration_ms`; without it, 160 ms are enough, and a sentence falls apart |
| `null` | With `input_audio_buffer.commit` |

```json
{"type": "session.update", "event_id": "event-1", "session": {"type": "realtime", "audio": {"input": {"turn_detection": {"type": "server_vad", "silence_duration_ms": 800}}}}}
```

Change `turn_detection` only between utterances, after the transcript of the last one has arrived. A change can take effect before audio and commits that were sent ahead of it.

With `null`, send the commit right after the last audio of the utterance, and no more audio until its transcript has arrived; audio sent earlier can become part of the utterance. The end of the input ends an utterance as well, so send no silence between the last commit and `sglang.input_audio.end`, or it is recognized as if somebody had spoken.

With `null`, the server also does not notice when the user begins to speak. A reply goes on until the client sends `response.cancel`, and the model may begin to say something by itself while the user speaks. To have it speak only when it was asked, start the server with `--session_nodes.voice.is_proactive false`.

### Change the voice

The speech service clones the recording in the launch file. To use another one, name it and its transcript when starting the server. The speech service opens the path, so it is absolute or relative to the directory the server is started in:

```bash
sgl-omni serve --config examples/llava_onevision2_5/voice.yaml --enable-realtime --port 8000 \
  --session_nodes.tts.reference_audio_path /path/to/voice.wav \
  --session_nodes.tts.reference_text "What the recording says."
```

To choose a voice for each conversation, start the server without a recording and with the name of a default voice:

```bash
sgl-omni serve --config examples/llava_onevision2_5/voice.yaml --enable-realtime --port 8000 \
  --session_nodes.tts.reference_audio_path "" --session_nodes.tts.voice narrator
```

Upload the voices to the speech service, which keeps them across restarts, as described under [Uploaded Voices](../basic_usage/tts.md#uploaded-voices):

```bash
curl -X POST http://localhost:8005/v1/audio/voices \
  -F "name=narrator" \
  -F "consent=consent-recording-id" \
  -F "ref_text=What the recording says." \
  -F "audio_sample=@/path/to/voice.wav;type=audio/wav"
```

A client then picks another uploaded voice by name, in the first `session.update` or in a later one, which applies from the next reply on:

```json
{"type": "session.update", "event_id": "event-2", "session": {"type": "realtime", "sglang": {"nodes": {"tts": {"voice": "guide"}}}}}
```

As long as the server has a recording, the name of a voice changes nothing. A name that was not uploaded ends every reply with `speech_error`.

### Voice limits

- The model gets at most one picture a second, the newest one that is there when the last step is over and the second has passed. A picture that arrives while that one is being decoded waits for the next time. `--session_nodes.voice.frame_interval_ms` changes the interval. What is visible only between two pictures is not seen.
- With a question, the model gets the newest picture that has arrived when the question is recognized, unless it has that picture already or the picture is from more than one interval before the end of the utterance. The question then goes out without a picture.
- With `--session_nodes.tts.language auto`, a sentence with Chinese characters is tagged Chinese and every other one English, whatever language the user speaks. For another language, set its name, such as `French`, with this option or with `sglang.nodes.tts.language` in `session.update`. A sentence with Chinese characters stays tagged Chinese, also in Japanese.
- A question is cut at `context_length // 64` bytes as stored, which is JSON-escaped (512 by default).
- An answer that the model has finished writing stays in its memory whole, also when the user interrupted its speech. `conversation.item.truncate` is accepted and does not change that. An answer that was interrupted while it was written is forgotten.
- With turn detection, the model goes on looking while the user speaks, but what it says by itself to a picture from that time is not spoken. Between the end of a speech and its transcript it begins nothing that it was not asked for.
- At most 8 responses can be without a `response.done` at a time: the open one and one for each question behind it, also when the model has already met the question with silence. Late answers and what the model would say by itself do not count before they begin. One question more gives up all of this: the reply stops, the responses end as `cancelled`, or as `empty_turn` where the model has already kept silent, and only the new question is answered. In a conversation with turn detection it hardly comes to that, because speech already gives up the questions that the model has.
- A picture that cannot be decoded, has more than 4096 × 4096 pixels or has one side more than 200 times the other is skipped.
- `instructions` have the limit of a [session](#session-limits). Tools, `sglang.sampling` and speaker recognition are not supported.
- `/v1/chat/completions` is not served. Start the default variant for chat.

### Voice performance

Measured on one H100 80 GB with the launch file and the defaults above. Two conversations ran at a time, with 20 recorded questions for each model and 8 more in which it was asked to announce a blue square; it announced the square in all 8 and never before it appeared.

| Measure | 4B | 9B |
|---|---|---|
| Server start, both speech services included | 137 s | 138 s |
| GPU memory in use, both speech services included | 63.8 GiB, at the end 64.8 GiB | 64.0 GiB, at the end 65.0 GiB |
| End of speech to first sound, median and largest | 0.87 s and 2.32 s | 0.97 s and 2.39 s |
| Detected end of speech to first sound, median and largest | 0.19 s and 0.40 s | 0.27 s and 0.48 s |
| Detected barge-in to the end of the reply | 0.01 s | 0.01 s |
| Event in the picture to the first sound of a remark | 0.37 s to 1.19 s | 0.39 s to 1.23 s |
| Remarks in 60 seconds of a still scene | 0 | 0 |

The first sound is the arrival of the first `response.output_audio.delta`, whatever silence that audio begins with. The end of speech is the last sample of the recorded question. The detected end is the arrival of `input_audio_buffer.speech_stopped`, which comes after the pause that ends the utterance. A barge-in is measured from its detected start, the arrival of `input_audio_buffer.speech_started`, to `response.done`; how long the detector takes to hear the speech is not part of it.

The model may choose silence on a question too, and the question then gets an empty response. The 9B model did so on two of the 20: when it was asked to wait for the blue square, and on the second question in a row about the same picture. The times to the first sound are of the questions that were answered aloud, 17 with the 4B model and 15 with the 9B model. The user spoke again before the first sound of the other three, as the test has it.

## Limitations

- The model runs on one GPU in one process.
- These engine settings are fixed, and the server refuses to start with other values: `disable_radix_cache=true`, `page_size=1`, `chunked_prefill_size=-1`, `disable_overlap_schedule=true` and `mamba_ssm_dtype=float32`. Prompts are therefore not cached between requests, and a long prompt is read in one prefill.
- Online weight updates are refused. Restart the server with the new weights.
- On a Blackwell GPU, SGLang may resolve `page_size` to 64, and the server then refuses to start. `--thinker.engine.attention_backend triton` may avoid this; it has not been tested.
- The limits shared by all omni models are in [Known Limitations](../basic_usage/omni.md#known-limitations).

## Next steps

For the request format shared by omni models, see [Omni Model Usage](../basic_usage/omni.md). Its examples use `qwen3-omni` on port 8008; use port 8000 here.
