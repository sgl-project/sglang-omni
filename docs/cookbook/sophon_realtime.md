# Sophon-Realtime

[adventists-ai/Sophon-Realtime-4B-Flash](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash) is a 4B speech-to-speech model (Apache-2.0). A speech-native thinker (the Qwen3-ASR encoder, an Ultravox-style projector and a Qwen3-4B language model) hears the user and writes the reply, including sound tags such as `[laughter]` and `<strong>…</strong>`. A Qwen3-TTS-based talker speaks the reply while it is being written, one codec frame every 80 ms, and the Qwen3-TTS codec decoder turns the frames into 24 kHz audio.

The thinker also answers the model's own turn question: given the user's speech so far, is the user finished, not finished, back-channeling or hesitating. A full-duplex client asks it at pauses to decide when to reply.

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md). The talker runs on the Qwen3-TTS package, so install its dependencies as in the [Qwen3-TTS cookbook](qwen3_tts.md#prerequisites):

```bash
apt-get update && apt-get install -y sox
uv pip install --no-deps sox einops
uv pip install --no-deps qwen-tts==0.1.1
```

The CUDA 13 wheels need a driver for CUDA 13 (580 or newer). On an older driver no stage finds the GPU (`NotImplementedError` from `set_device`); put the `cuda-compat-13-0` libraries first on `LD_LIBRARY_PATH`. Without `nvcc`, the thinker fails at startup in `deep_gemm.set_pdl`; set `SGLANG_ENABLE_JIT_DEEPGEMM=0`.

The checkpoint holds three folders, `thinker/`, `talker/` and `voices/`, named in its root `config.json`. `--model-path` takes the repository id or a local copy:

```bash
hf download adventists-ai/Sophon-Realtime-4B-Flash
```

Everything runs on one GPU. The example below reserves about 30 GB on an H100; the model itself needs about 21 GB.

For Intel GPUs, follow the [Sophon-Realtime XPU recipe](../other_platforms/installation_xpu.md#sophon-realtime-speech-to-speech-single-xpu).

## Serving over HTTP

```bash
sgl-omni serve --model-path adventists-ai/Sophon-Realtime-4B-Flash --port 8000 \
  --thinker.gpu_memory_fraction 0.18 --thinker.engine.mem_fraction_static 0.16 \
  --tts_engine.gpu_memory_fraction 0.14 --tts_engine.engine.mem_fraction_static 0.12 \
  --vocoder.gpu_memory_fraction 0.06
```

`POST /v1/chat/completions` takes the conversation as messages. Each `input_audio` part is heard where it stands, so earlier user turns and earlier spoken replies can be audio. With `"modalities": ["text", "audio"]` the reply comes back as text and 24 kHz audio; with `"stream": true` both stream as they are produced.

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "adventists-ai/Sophon-Realtime-4B-Flash",
  "messages": [
    {"role": "system", "content": "You are a friendly voice assistant. Keep replies short."},
    {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "<base64 wav>", "format": "wav"}}]}
  ],
  "modalities": ["text", "audio"],
  "temperature": 0.7,
  "top_p": 0.9,
  "stage_params": {"talker": {"voice": "chelsie", "language": "en"}}
}'
```

The `text` variant serves the thinker alone (speech in, text out), for transcription-style use and for the turn question: `sgl-omni serve --model-path adventists-ai/Sophon-Realtime-4B-Flash --variant text`.

## Request parameters

Options without a request field of their own go under `stage_params.thinker` or `stage_params.talker`. The request's own `temperature` and `top_p` sample the reply text; the talker samples speech with its own settings.

| Parameter | Stage | Effect |
|---|---|---|
| `instructions` (or a system message) | thinker | The system prompt. |
| `prompt` | thinker | Text placed before the speech in the user turn, for single-clip requests. |
| `temperature`, `top_p`, `max_new_tokens` | thinker | Reply sampling; defaults greedy, 240 tokens. |
| `assistant_prefix` | thinker | Words the assistant already said; the reply continues after them. |
| `say` | thinker | The reply is exactly this text, spoken in the session's voice. |
| `turn_question`, `language`, `assistant_said` | thinker | Ask the turn question instead of replying. The reply text is JSON with the answer letter and the probabilities of finished, not finished, back-channel and hesitating. |
| `voice` | talker | A voice in `voices/`: `chelsie` and `brand` (x-vectors for zh and en) or a 1–15 s reference clip placed there. Default `chelsie`. |
| `language` | talker | Speech language, two letters; default from the checkpoint config. |
| `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed` | talker | Talker sampling; defaults from `talker/generation_config.json`. |

Sound tags in the reply are kept for the talker, while markdown, bracketed asides and `<tool_call>` blocks are never spoken.

## Full duplex on `/v1/realtime`

`examples/sophon_realtime/realtime_4b_flash.yaml` serves the model as a voice assistant on the realtime API. The speech server above is the profile's `sophon` service, started when its port does not answer; the Session graph around it runs on the CPU:

```bash
sgl-omni serve --config examples/sophon_realtime/realtime_4b_flash.yaml --enable-realtime --port 8001
```

The service command takes the checkpoint by its repository id; for a local copy, put its root after `--model-path` in the profile.

- `policy` listens with a 20 ms energy VAD. At each pause it asks the model's own turn question at 0.2, 0.35, 0.5, 0.8, 1.3 and 2.0 s, with thresholds falling from 0.95 to 0.25, and replies after 2 s of silence at the latest. The answer is drafted 50 ms into each pause and played once the turn is judged finished; speech that resumes drops the draft.
- Each reply hears the whole conversation: the system prompt, earlier user speech, and earlier replies as audio when they were heard whole or as the text heard when they were cut.
- Speech over a reply stops it (`vad` reads a Silero VAD node; `energy` the policy's own onset). Speech within 2 s of a reply's start is merged with the utterance before it. A back-channel right after a cut continues the cut reply from the words already heard. `conversation.item.truncate` shortens the last reply in the history.
- `speaker` streams each reply's text and 24 kHz speech from the speech server.

Per-session options go in `session.sglang.nodes.policy`, for example `{"language": "zh", "voice": "chelsie", "fallback_s": 1.5}`; `instructions` replaces the system prompt. A session may set only the tuning options a node lists in `session_fields`; its address, model, credentials and limits stay as the server declared them.

## Native full duplex

The same server also serves the model natively on `/v1/realtime`, with no Session graph and no second process: the model itself decides, unit by unit, when to speak and when to stop. The capabilities report `"interaction": "native"` and `"native_full_duplex": true`, with 200 ms units. It needs a checkpoint trained to answer the action question at every unit; use [adventists-ai/Sophon-Realtime-4B-Flash-Preview](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash-Preview):

```bash
sgl-omni serve --model-path adventists-ai/Sophon-Realtime-4B-Flash-Preview --enable-realtime --port 8000 \
  --thinker.gpu_memory_fraction 0.18 --thinker.engine.mem_fraction_static 0.16 \
  --tts_engine.gpu_memory_fraction 0.14 --tts_engine.engine.mem_fraction_static 0.12 \
  --vocoder.gpu_memory_fraction 0.06 --duplex.language en
```

- While the assistant is idle, the model hears the last 2 s of the user's side at every unit and answers whether to take the turn now. The evidence accumulates over units (`evidence_decay` 0.5, `evidence_bound` 1.5), and the reply starts once it reaches the bound. A lower bound answers sooner but talks into more of the user's pauses.
- The model is asked only within `listen_s` (3 s) of the user's voice, so silence and noise alone never make it speak. After an utterance of at least 0.3 s, `fallback_s` (2 s) of silence makes it answer even if it has not judged the turn finished; 0 turns the fallback off.
- While a reply plays, the model judges, on the user's side since the reply started, whether to keep talking or stop and listen (`barge_in: model`, `stop_decay` 0.5, `stop_bound` 1.2), and only when that side had voice in the last second. `barge_in: energy` stops at the onset of the user's voice instead. Speech within 2 s of a reply's start merges the two utterances.
- Each reply hears the conversation as in the Session cascade above, bounded to 15 s of the user's latest audio and 60 s of history so that a prompt fits the thinker's context.
- The client should cancel echo: with loudspeakers and no echo cancellation, the model hears its own voice over the reply and may stop.

Options are `--duplex.<field>` on the command line (`language`, `voice`, `system_prompt`, `evidence_bound`, `listen_s`, `fallback_s`, `barge_in`, `max_sessions`, …); a Session's `instructions` replace the system prompt, and `session.sglang.voice` and `session.sglang.sampling` set the voice and the reply sampling.

Each session asks the thinker at every unit while the user talks, so a GPU holds fewer native sessions than cascade ones. `max_sessions` defaults to 8: on an H100 of its own, twelve sessions kept up with real time (each unit judged at most 0.43 s late), while a GPU shared with another job falls behind sooner. A connection beyond it gets HTTP 503 and can retry.
