# LLaDA3.0-Live on sglang-omni: findings on feat/llada3-live-duplex (7bba1f86a2)

Checked on one H100 node with checkpoint revision b7a2ee1, the official runtime at inclusionAI/LLaDA3.0-Live 978590d as the reference, and the server started exactly as in docs/cookbook/llada3_live.md. Each script below is self-contained and was run on the branch as is.

## 1. A response.cancel right after an audio append wedges the session (severe)

A `response.cancel` sent within a few tens of milliseconds after an `input_audio_buffer.append`, while that unit is still in the Thinker, stops the session: no further `sglang.unit.decision` arrives, and 30 s later the server sends `error {server_error, internal, "session append timed out"}` and closes the WebSocket with 1011. Users press stop at any moment, so this hits normal use.

Reproduce (server per the cookbook, any 16 kHz mono question WAV):

```bash
python llada3_live_repro/repro_cancel_timeout.py --url ws://127.0.0.1:8080/v1/realtime --wav question.wav --delay-ms 20
```

| Delay after the append | Decisions after the cancel | Connection |
|---|---|---|
| 5 ms | 0 | 1011 after 30 s, "session append timed out" |
| 20 ms | 0 | 1011 after 30 s, "session append timed out" |
| 200 ms | 110 | normal |

With a stress client that stops on every reply chunk at 1, 12, 25 and 40 ms, 4 of 4 sessions failed, and 16 of 16 with eight concurrent sessions.

Cause: `LiveSession` in `sglang_omni/models/llada3_live/realtime.py` does not override `cancel()`, so the inherited `SessionBridge.cancel` (`serve/realtime/session_bridge.py:380-393`) sends the stop to every stage with `should_preempt=True`. The append that was in flight finishes prefill and never returns a result. A cancel that only needs to silence speech can go to the Talker stage alone and without preemption, for example `control_session(..., stages=["talker"])`, which is what we use in our port.

## 2. Emoji in a Chinese reply reach the Talker and add a stray sound

`talker/speech_text.py` keeps emoji, so they are tokenized into the Talker input. The official runtime strips emoji first for Chinese replies (`StreamingTextNormalizer` in `talker/infer_reindex.py`), and with or without emoji the official audio is identical sample for sample.

Reproduce on one GPU:

```bash
python llada3_live_repro/repro_emoji_talker.py /path/to/LLaDA3.0-Live/thinker
```

Output on the branch:

```
text the Talker receives: '完成了🎉🎉'
emoji: 完成了🎉🎉 -> 1.76 s, per-80 ms dB [-68, -34, -27, -26, -35, -28, -28, -25, -29, -62, -64, -66, -65, -32, -32, -62, -35, -26, -24, -23, -34, -63]
plain: 完成了 -> 0.96 s, per-80 ms dB [-68, -35, -28, -25, -30, -30, -26, -24, -29, -56, -65, -66]
```

After "完成了" there is a short silence and then about 0.6 s of extra voiced sound; by ear it is a yawn-like noise. The official runtime gives 0.96 s for both texts. Suggested fix: strip emoji from Chinese replies before the Talker, most simply by using the official `StreamingTextNormalizer`.

## 3. A delegation finished after response.cancel is not dispatched (differs from the official runtime)

After the client stops a reply, the Thinker may still finish a delegation in the same turn. The branch drops it: `SpeechSession.step` returns early while muted (`speech.py:231-233`), before the delegation branch (`speech.py:282-301`). The official runtime dispatches every delegation of a chunk after `speak()` (`sglang/src/duplex_live/server.py:497-499`), muted or not.

Reproduce on CPU, without the model:

```bash
CUDA_VISIBLE_DEVICES= python llada3_live_repro/repro_delegation_after_cancel.py
```

```
without cancel -> tool calls: [[{'id': 'r2:0', 'name': 'start_task', 'arguments': {'content': '查询杭州明天的天气'}}]]
with response.cancel -> tool calls: []
```

On the server, replaying a delegation request and stopping after the first or second reply chunk gave no `response.function_call_arguments.done`, and one without the stop. The cookbook states that a manual stop suppresses unfinished requests, so this looks intended, and it matches how other realtime servers treat calls of a cancelled response. We list it only because it differs from the official runtime; please confirm which behaviour you want.

## Appendix

- "好的😊我们出发吧" (Chinese): the branch output is 1.84 s against 1.44 s without the emoji, with about 240 ms of low-energy audio at the emoji. By ear it sounds fine, only the intonation differs.
- English replies are not normalized by the official runtime either (the reply language is chosen from the first packet, `server.py:407-411`), and the branch matches it sample for sample there, emoji included.
- In Chinese replies the branch and the official runtime diverge from the first number on, because digits are read differently (official: 12月 → 十二月, 3点 → 三点; the branch keeps integers below four digits as written). When a reply begins with a long number, the branch's first audio comes one unit later (415 ms against 15 ms).
