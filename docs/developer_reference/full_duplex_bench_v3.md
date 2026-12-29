# Full-Duplex-Bench v3 (Omni Agent FC)

This page describes the Omni Agent FC evaluation against [Full-Duplex-Bench v3](https://github.com/DanielLin94144/Full-Duplex-Bench). It is a separate benchmark from the v1.0 and v1.5 continuous-stream runbook in the [Full-Duplex Guide](full_duplex_guide.md#full-duplex-bench-runbook). Read the v1.0/v1.5 numbers as turn-taking and overlap measurements; read this page as a tool-calling agent measurement.

## What the benchmark measures

Full-Duplex-Bench v3 (FDB v3) has 100 recorded cases from human speakers with natural disfluency, self-corrections and interruptions. Each case asks a voice agent to complete a task by calling deterministic mock APIs, often in a chain across several tools. The Omni Agent FC setup runs those cases through MiniCPM-o 5.5's FC tool-calling protocol: the model listens and speaks every second, writes tool calls in the non-spoken slot, and the evaluation client executes the tools and returns their outputs.

The benchmark is not a conversation-quality or turn-taking run in the style of v1.0/v1.5. A case succeeds only when the agent selects the right tools, fills their arguments correctly, and delivers a spoken reply that addresses the user's intent. Report the metrics below together; `Pass@1` is the strict headline, and the component metrics show where cases fail.

## Server requirements

The server must run a MiniCPM-o checkpoint with the FC slot tokens and a deployment whose `sampling.duplex_protocol` is `fc`. The deployment setting decides whether the server accepts the benchmark's tool schemas in `session.tools`; without it the server refuses tools other than `delegate`, and a session that does not override its sampling uses the chat protocol instead of the FC slot state machine.

Launch it with the FC example configuration, from the repository root:

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_duplex_fc.yaml \
  --enable-realtime --port 8000
```

The example sets the evaluation preset: `duplex_protocol: fc`, `greedy: true`, `max_new_tokens_per_unit: 24`, `non_spoken_budget_while_listening: 45`, `non_spoken_budget_while_speaking: 25`, `tts_pad_protocol: revised`, `force_listen_count: 0`, `strict_unit: true`, `log_prob: true`, `listen_speak_decision_mode: binary`, `speak_threshold: 0.3`, and top-level `speech.n_timesteps: 5` matching the checkpoint. `speech.n_timesteps` is not a field of `stages.speech`. Replace the placeholder model and reference audio paths before launch. See [MiniCPM-o 5.5](../cookbook/minicpm_o_5_5.md#full-duplex-agent-fc) for the fields and their meanings.

## Lock-step client and session preset

The evaluation client is lock-step. It opens one WebSocket session per case, sends one one-second unit of input audio, waits for that unit to finish (`sglang.unit.done`), executes any tool calls the server reported, returns the outputs, and only then sends the next unit. It does not stream ahead or compare servers by throughput.

Each case's `session.update` is built from the benchmark session preset:

| Preset field | Realtime session field | Value or effect |
|---|---|---|
| `prefix_text` | `session.instructions` | Prompt prefix placed after `<|im_start|>system\n`, before the reference audio |
| `system_audio_path` | `session.sglang.reference_audio` | Base64 PCM16 WAV used as the input reference audio |
| `tts_prompt_audio_path` | `session.sglang.tts_reference_audio` | Base64 PCM16 WAV used as the output voice reference |
| task prompt and tool definitions | `session.sglang.post_audio_instructions` and `session.tools` | Text placed after the reference audio; matching JSON schemas declared as tools |
| `unit_policy` 45/25 | `session.sglang.sampling.non_spoken_budget_while_listening: 45`, `non_spoken_budget_while_speaking: 25` | Non-spoken slot budgets while listening and speaking; used with `max_new_tokens_per_unit: 24` |
| `decode_mode` greedy | `session.sglang.sampling.greedy: true` | Greedy FC token decoding |
| `tts_pad_protocol` revised | `session.sglang.sampling.tts_pad_protocol: "revised"` | Keeps the spoken slot open on `<|tts_pad|>` |

The client also sends `duplex_protocol: "fc"` and the rest of the FC sampling preset above, and declares the case's tools in `session.tools` with their JSON schemas. When the model emits a `<tool_call>` block in the non-spoken slot, the client receives `response.function_call_arguments.done` with `call_id`, `name` and JSON `arguments`, runs the deterministic mock API, and sends a `conversation.item.create` event with an item of type `function_call_output` for that `call_id`. The result reaches the model in the next unit's `input_event_slot`. A `<tool_call>` block may span units, so the client keeps waiting until the call completes or the case ends.

## Output timeline and playback delay

The client builds the scored output audio on the same one-second unit timeline as the input, with playback delay `D = 1.7 s`. Audio returned for unit `n` is placed at unit `n`'s position plus `D`; any gap is filled with silence. This keeps the scored timeline independent of network and process timing, so turn-taking, interruption and latency metrics compare the model's behavior, not the machine's scheduling.

Two trace fields are required for scoring:

- `units[].spoken` records for each one-second unit whether the model spoke. It marks the model's speech intervals on the output timeline, which sets turn-taking, interruption and filler measurements and places the unit audio. Read it from the unit's decision/audio events along with `sglang.unit.decision` (`is_listen`, `end_of_turn`, `speak_probability`); `is_listen` is absent when the unit chose neither listen nor speak.
- `model_text` is the model's decoded spoken text for the case. It is the reference for the response-quality judge and for the two WER checks; without it the transcript and tool-call trace cannot be scored against the spoken output.

## Metrics

| Metric | What it measures | Direction |
|---|---|---|
| `Pass@1` | Strict per-case success: the expected tool calls with correct arguments and a correct spoken response, averaged over the 100 cases | Higher |
| `ToolSel` | Tool-selection F1 against the expected tool calls, penalizing missed and spurious calls | Higher |
| `ArgAcc` | Argument correctness for the selected tools, including valid formatting and types | Higher |
| `RespQ` | Response quality: whether the spoken response fulfills the user's intent | Higher |
| `RespQ_bb` | The companion `RespQ` score the harness prints next to `RespQ`; compare it only with numbers from the same harness version | Higher |
| `TurnTake` | Fraction of turns taken at an appropriate moment | Higher |
| `Interrupt` | Fraction of turns begun before the user finished speaking | Lower |
| `Filler` | Fraction of turns prefaced by a conversational placeholder | Lower |
| `Latency` | Task latency on the scored output timeline, with the playback delay applied | Lower |
| `WER_TTS` | Word error rate between `model_text` and an ASR transcript of the synthesized speech; separates speech-output errors from reasoning errors | Lower |
| `WER_judger` | Word error rate between `model_text` and the transcript the response judge used; a gap points to the judge's input path | Lower |
| `ProtoErr` | Protocol errors for the run: malformed events, rejected session fields or missing receipts | Lower |
| `wer_micro` | Word error rate pooled over all words across cases, alongside the per-case average | Lower |

`ToolSel`, `ArgAcc`, `RespQ` and `Pass@1` measure tool use and the spoken answer. `TurnTake`, `Interrupt`, `Filler` and `Latency` measure how the agent behaves over time. `WER_TTS` and `WER_judger` catch audio or judge-path failures that could make the quality metrics misleading, and `wer_micro` catches a few very long cases dominating the average. `ProtoErr` should be zero before comparing runs.

## Limitations and concurrency

- The evaluation is single-session serial. The lock-step client drives one case and one WebSocket session at a time; it is not a concurrency or throughput benchmark. Launch with `max_sessions: 1` when you want the cleanest single-session measurement. A higher `max_sessions` lets other sessions share the server, but batching and queueing change latency and make runs incomparable.
- The exact session preset and harness version are part of the result. Changing the reference audio, voice prompt, tool prompt, sampling or budget changes `Pass@1` and the component metrics; record the preset with the run.
- The dataset is 100 cases from a small speaker set. Differences of a few cases are within sampling noise, and `Pass@1` counts a case as passed only when every required tool call and argument is right.
- These numbers are not comparable with Full-Duplex-Bench v1.0 or v1.5 runs: the dataset, task and interaction protocol differ.
- FC requires an FC-trained checkpoint and an FC deployment. A checkpoint without the FC slot tokens cannot serve this protocol, and a non-FC deployment rejects the benchmark's tool declarations and defaults to the chat protocol.
