# Sophon-Realtime v2

[adventists-ai/Sophon-Realtime-v2-29B](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B) is a full-duplex speech-to-speech model (Apache-2.0) that thinks while it speaks. One weight, DuplexJev-27B (the Qwen3-ASR encoder, an Ultravox-style projector and the hybrid Qwen3.5 language model, with its vision tower), does three jobs at once:

- it answers the turn question at the user's pauses ("has the user finished?"), which decides when to speak;
- as the thinker, it writes a thought about the user's turn;
- as the speaker, it writes the reply clause by clause, each clause seeing the thought that has arrived so far.

A Qwen3-TTS CustomVoice talker says the reply. Everything runs on one GPU in one server.

## Prerequisites

The checkpoint holds `thinker/`, `talker/`, `prompts/` and optionally `vision/` (the vision tower, `visual.safetensors` with its `config.json` and image processor). Its root `config.json` names the architecture and the folders, as the released package does:

```json
{"model_type": "sophon_realtime", "architectures": ["SophonRealtimeV2"], "version": "2.0", "thinker_subdir": "thinker", "talker_subdir": "talker", "default_voice": "chelsie", "default_language": "en"}
```

The weights take about 60 GB. The example below uses about 73 GB of an H100 80 GB.

## Serving

```bash
sgl-omni serve --model-path adventists-ai/Sophon-Realtime-v2-29B --port 8000 --enable-realtime \
  --thinker.gpu_memory_fraction 0.78 --thinker.engine.mem_fraction_static 0.76 \
  --tts_engine.gpu_memory_fraction 0.13 --tts_engine.engine.mem_fraction_static 0.40 \
  --vocoder.gpu_memory_fraction 0.05
```

`ws /v1/realtime` runs a native full-duplex session per connection. The client streams 16 kHz PCM16 in `input_audio_buffer.append` events without a turn detector of its own; the session decides when to speak and sends the reply as 24 kHz audio with its text. A picture sent with `sglang.input_image.append` is shown to the model with what the user says within 10 s. `POST /v1/chat/completions` serves the same pipeline turn by turn (see the thinker options below), and with `"modalities": ["text"]` it is a plain chat with the thinker, images included.

### Intel XPU

**Hardware.** Five 24 GB Intel Arc Pro B60 cards. The 27B thinker does not fit one card and runs tensor-parallel over four (its 4 KV heads allow 1, 2 or 4 ranks); the talker and the vocoder share the fifth. The session logic runs on the CPU.

**Install.** Follow the [Intel XPU installation](../other_platforms/installation_xpu.md), add the `qwen-tts` package from its [Qwen3-TTS section](../other_platforms/installation_xpu.md#qwen3-tts-text-to-speech-single-xpu), and download the model (about 60 GB) with `hf download adventists-ai/Sophon-Realtime-v2-29B`.

**oneCCL.** Decode graphs need a oneCCL that records the all-reduce in a graph. The 2022.1.1 that `torch==2.14.0+xpu` pins drops it, and the replies are then wrong. Install 2022.1.2 as in the [Nemotron Transcribe section](../other_platforms/installation_xpu.md#nemotron-transcribe-speech-to-text-multi-xpu-tensor-parallel), or decode without graphs with `--thinker.engine.disable_cuda_graph true`.

**Launch**

```bash
sgl-omni serve --model-path adventists-ai/Sophon-Realtime-v2-29B --port 8000 --enable-realtime \
  --thinker.process thinker_engine --thinker.tp_size 4 --thinker.gpu "[0, 1, 2, 3]" \
  --thinker.engine.mem_fraction_static 0.80 \
  --thinker.engine.attention_backend intel_xpu --thinker.engine.linear_attn_backend intel_xpu \
  --tts_engine.gpu 4 --tts_engine.gpu_memory_fraction 0.55 --tts_engine.engine.mem_fraction_static 0.45 \
  --vocoder.gpu 4 --vocoder.gpu_memory_fraction 0.20 \
  --duplex.thought_yield 2.0
```

| Setting | Why |
|---|---|
| `--thinker.process thinker_engine` | Required. A tensor-parallel stage cannot share a process with the preprocessing and decode stages. |
| `attention_backend intel_xpu` | SYCL kernels for the 16 full-attention layers. The default is `triton`. |
| `linear_attn_backend intel_xpu` | SYCL kernels for the 48 Gated DeltaNet layers. The default is `triton`. |
| `--duplex.thought_yield 2.0` | A prefill takes longer here than on an H100. At the default 0.6 s the thought's prefill starts inside the first clause and holds it back by more than a second. |

Decode graphs (`xpugraph`) are on by default. The server decodes every vocoder chunk width and runs one short turn before it reports ready, so the first conversation does not wait for kernels to be built.

**Use.** Requests are the same as on CUDA. Over HTTP, for text and speech:

```bash
curl -s http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "sophon", "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "modalities": ["text", "audio"], "max_tokens": 80,
  "stage_params": {"talker": {"voice": "chelsie", "language": "en"}}}'
```

For full duplex, open `ws://localhost:8000/v1/realtime`, send `session.update`, then keep sending 16 kHz PCM16 in `input_audio_buffer.append`, silence included: the session hears the end of a turn, and a barge-in, from that stream. Turn-taking and barge-in work as described under [How a session behaves](#how-a-session-behaves).

**Performance.** Five B60 cards, torch 2.14.0+xpu, SGLang 1.0.0, oneCCL 2022.0.0 core, the launch above. Latency runs from the end of the user's speech to the first audio, in sessions of five turns.

| Metric | Value |
|---|---:|
| Server start, warm-up included, three starts | 83-96 s, about 37 s of it for the vocoder chunk widths |
| Memory in use, each thinker card and the talker card | 21.0 and 12.9 GiB |
| First audio, one session, 25 replies on two servers | median 1.5 s, 1.2-2.1 s |
| First audio, first turn after a start, two starts | 1.8 and 1.9 s |
| Longest wait inside a reply, same replies | median 0.2 s, at most 0.9 s |
| First audio, two sessions at once | 1.6-2.3 s; 4.9 s for a turn taken while the other session began a long reply |
| Start of the user's voice to a stopped reply | 0.6 s |
| Thinker decode, one request | 41 ms per token |
| Thinker prefill, 92, 312, 862 and 3,412 tokens | 0.16, 0.37, 0.89 and 3.4 s |
| Vocoder, one chunk of up to 0.64 s of speech | 0.02 s |
| 80-token spoken reply through `/v1/chat/completions`, 23.8 s of speech | first audio after 0.4 s, RTF 0.37-0.38 |
| Compute engine busy, thinker cards and talker card | 58% and 16% with one session, 71% and 21% with two |

What each setting is worth, on otherwise the same launch, first audio in one session:

| Change | Replies | Median | Range |
|---|---:|---:|---:|
| None | 25 | 1.5 s | 1.2-2.1 s |
| `thought_yield` at its default 0.6 | 10 | 2.5 s | 1.3-3.4 s |
| Both attention backends `triton`, `lead` 2.0 | 5 | 1.9 s | 1.5-2.0 s |
| Decode graphs off, `lead` 2.0 | 5 | 2.6 s | 1.8-2.9 s |

Raising `lead` to 2.0 on its own changed nothing measurable (10 replies, median 1.4 s), so the two rows that carry it compare fairly. At 3,412 tokens a prefill takes 4.8 s with both backends on `triton` and 3.2 s with only the attention on `intel_xpu`; at 92 tokens the Gated DeltaNet kernels bring it from 0.22 to 0.16 s.

**Tested on XPU.** Seven greedy replies to English and Chinese text and speech are identical to those of a CPU server that matches the Transformers model, with either attention backend and with decode graphs on or off. Also tested: a picture question over HTTP, conversations of up to 12 turns, barge-in before and at several points of a reply, a dropped connection followed by a new session, and two sessions at once, one of them dropped in the middle of a reply. No session heard another's conversation, and no audio was repeated or came after a stop.

**Not tested on XPU.** oneCCL 2022.1.2 with this model, client tools, more than two sessions, and other cards than the B60.

**Limitations.** Every turn question, clause and thought prefills its whole context, because a prefix cache would need the state of the Gated DeltaNet layers as well as the KV. Most of a prefill is the all-reduce between the cards over PCIe (0.61 s of 0.89 s at 862 tokens), so long instructions and histories delay a reply. With two sessions, one can wait for the other's prefill.

**Troubleshooting**

| Symptom | Cause |
|---|---|
| One correct token, then nonsense; `ext_oneapi_get_graph() can only be called on recording queues` in the log | The oneCCL in use drops the all-reduce from the graph. See oneCCL above. |
| `cannot be shared with` at launch | `--thinker.process` is missing. |
| `EADDRINUSE` from a thinker rank at launch | Another server took the rendezvous port at the same moment. Start again. |
| First audio after 2.5 to 3.5 s in most turns | `--duplex.thought_yield` is at its default. |
| Speech stops while the health check passes | Another process on the talker's card pushed its memory out. Give the card to this server alone. |

## How a session behaves

- **Taking the turn.** A 20 ms energy detector finds the user's speech. At 0.2, 0.35, 0.5, 0.8, 1.3 and 2.0 s of silence the model answers the turn question, and the reply is released once P(finished) reaches 0.8, 0.7, 0.55, 0.4, 0.3 or 0.2 at that point; 1.4 s of silence releases it whatever the model says. The reply is already being prepared from the first pause, so it starts at once. On the thinker, the turn question goes first, the reply's first clause second and the thought last: the thought's prefill waits at most `thought_yield` seconds while the others are waiting or running, so the reply speaks before the thought is read.
- **Barge-in.** 450 ms of the user's voice over a playing reply stops it; shorter sounds are ignored. If the user goes on within 2 s after the turn was taken, the reply is withdrawn and the next one hears both parts of the utterance. Audio is sent ahead of playback; a client that sets `session.sglang.priority_output_control` to `true` also gets `sglang.output.stop` for a stopped reply or say, and the audio still queued for it is dropped. `response.cancel` stops the reply or say that is speaking; `input_audio_buffer.clear` drops the utterance whose turn has not been taken yet.
- **Thinking while speaking.** The thinker starts with the reply. The speaker writes ahead of the listener by at most 1.2 s of speech. A clause that states an answer, a verdict or a number before the thought is complete is not said yet: the speaker first says a short lead-in it writes itself ("Let me …"), then waits at most 3 s for the thought.
- **Tools.** With `tools` in the session, the thinker may call them. The call goes to the client as `response.function_call_arguments.done` and closes the response; the client answers with a `function_call_output` item, and the answer comes as a new response. The speaker never reads a call aloud (its instructions leave out the sentences that name a tool or its parameters) and does not claim a result before it has arrived. A tool round writes its call without a thought first (`tool_thinking`); if it then answers in words and calls nothing, it is asked once more with a thought, so a round that needs one still gets it. The call goes out as soon as every declared parameter is written, and a decided call takes the turn once the user has been quiet 300 ms, so a command such as "stop", which the turn question may read as a pause, does not wait for the fallback. The functions a client may declare are set per deployment (`--duplex.tool_names`).
- **Words the client gives.** `sglang.say` (`text`) is said verbatim as its own response, after the reply that is speaking; the user's voice stops it, until its audio has played, and drops those queued behind it. To tell the model something it should know but not say, such as what a tool has done so far, the client sends `session.update` with new `instructions`; the next reply reads them.
- **History.** The last four exchanges (the user's speech and what the assistant said) are part of every reply.

## Deployment options

`--duplex.<field>` on the command line:

| Option | Default | Effect |
|---|---|---|
| `language` | `en` | The session's language when nothing has been said yet. |
| `voice` | `chelsie` | The talker's speaker. |
| `turn_question_version` | `1` | `3` asks the six-option turn question, which adds "only the conditions so far" and "talking to someone else". |
| `turn_question_language` | `auto` | `auto` asks the turn question in the conversation's language; `zh` or `en` fixes it. The 27B is more decisive with `zh`, whatever the conversation's language. |
| `turn_checks`, `turn_thresholds` | see above | Seconds of silence at which the turn question is asked, and the P(finished) that takes the turn at each. |
| `fallback`, `barge_ms`, `merge_t` | `1.4`, `450`, `2.0` | Silence that always takes the turn; voice that stops a reply; how soon after the turn was taken the user's voice merges the reply back. |
| `side_gate` | `false` | With the six-option question: backchannels and side talk neither stop a reply nor get answered, and a reply they cut goes on. |
| `think_budget`, `lead`, `hold_max`, `end_max` | `1600`, `1.2`, `3.0`, `8.0` | Thought tokens; speech written ahead; the longest waits for the thought. |
| `thought_yield` | `0.6` | Seconds the thought's prefill lets the turn question and the speaker's first clause go first; `0` admits them together. |
| `tool_thinking` | `false` | `true`: every tool round thinks before it writes its call. `false`: it thinks only when the round without a thought called nothing. |
| `first_min_words` | `6` | Words the first clause needs before it ends at a clause mark; `2` lets a short acknowledgment ("On it.") be said at once. |
| `tool_names` | `["delegate"]` | The functions a client may declare as tools. |
| `max_sessions` | `8` | Concurrent sessions. |

A session may set some of them for itself in `session.sglang.engine`: `fallback`, `vad_k` (the voice threshold over the noise floor), `long_hold` (seconds the first sound waits after an utterance of 6 s or more), `twait` (the longest wait for a tool result; keep it above the longest time a client holds a call before it answers, such as SGLive's `SOPHON_CONFIRM_WAIT_S`), `direct_tools` (tools whose result is the answer: the thinker does not think again), `silent_tools` (nothing more is said after their call; the client speaks for them with `sglang.say` when it has to), `fill_hist` (`false` keeps the engine's lead-ins out of the history) and `fill_once` (`true`: a lead-in the session has already heard is not said again; the reply waits quietly for the thought). The sophon-realtime engine takes the same options in `session.extra_body.engine`.

## SGLive

[SGLive](../../examples/sglive) runs on this server with Sophon as its voice and its brain: Sophon hears the user and decides by calling `computer_task`, `stop_task` and `answer_confirmation`, and the same server reads the screen for the executor. Declare the three tools at deployment:

```bash
sgl-omni serve --model-path adventists-ai/Sophon-Realtime-v2-29B --port 8000 --enable-realtime \
  --duplex.tool_names '["computer_task", "stop_task", "answer_confirmation"]' \
  --duplex.first_min_words 2 \
  --duplex.turn_thresholds '[0.7, 0.6, 0.5, 0.35, 0.25, 0.15]' --duplex.turn_question_language zh \
  --duplex.fallback 2.0 --duplex.merge_t 0 ...
```

`first_min_words 2` lets the reply say its two- or three-word acknowledgment as soon as it is written, as SGLive's instructions ask. The turn options on the last two lines are the ones the SGLive timings of this integration were measured with: they take the turn a little sooner than the defaults (`turn_thresholds`), ask the turn question in Chinese whatever the user speaks (`turn_question_language`), leave a turn the model keeps open 2 s of silence before the fallback takes it (`fallback`), and merge a reply back into the utterance the user resumes by how little of it was sent, not by time (`merge_t 0`). They are optional; the defaults work too.

The gateway sets `session.sglang.engine.silent_tools` to `["computer_task", "stop_task", "answer_confirmation"]` and says their answers, the confirmation question and the task's outcome itself with `sglang.say`; it reports what the executor did by updating the session's `instructions`. The executor posts screenshots to `POST /v1/chat/completions` with `"modalities": ["text"]`; the model name is not checked, so `sophon-v2-executor`, the name of the hosted engine, works as is.

## Thinker and talker options

Through `stage_params` on `POST /v1/chat/completions`:

| Parameter | Stage | Effect |
|---|---|---|
| `enable_thinking` | thinker | The reply opens with a thought. |
| `assistant_reasoning`, `reasoning_open` | thinker | A thought placed in the reply's think block: closed, the reply continues after it; open, the thought continues. With `assistant_prefix`, the reply goes on from words already said. |
| `tools` | thinker | Tools in the chat template; calls come back as `<tool_call>` text. |
| `turn_question_version` | thinker | `3` for the six-option turn question. |
| `text` | talker | Say this text, without the thinker. |
