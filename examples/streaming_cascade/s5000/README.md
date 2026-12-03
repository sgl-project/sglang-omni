# Running the speech cascade on a single S5000

The profile generator adapts the upstream speech and speech-tool examples to
local snapshots on a single MUSA GPU. Run the commands from the repository
root in a MUSA environment with compatible SGLang, Torch and Omni dependencies.

```bash
python examples/streaming_cascade/s5000/render_profile.py speech \
  --thinking --chat-model-name Qwen/Qwen3-8B --chat-port 8008 \
  --chat "$CHAT_MODEL_PATH" --chat-memory-fraction 0.42 \
  --asr "$ASR_MODEL_PATH" --tts "$TTS_MODEL_PATH" \
  --smart-turn "$SMART_TURN_ONNX" --output /tmp/speech.yaml
sgl-omni serve --config /tmp/speech.yaml --enable-realtime --host 127.0.0.1 --port 8765
```

For this example use a Qwen3-8B checkpoint, Qwen3-ASR-1.7B,
Qwen3-TTS-12Hz-1.7B-Base and the Smart Turn v3.2 ONNX model. The Qwen3
reasoning parser separates the thinking stream from the spoken answer.
Omit the thinking options and use the upstream profile's chat model for
a non-thinking run. The profile defaults to ASR-backed alignment for
interrupted playback. Pass `--alignment-url` to use a running forced
alignment worker.

Launch the playground in another terminal:

```bash
python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090
```

Open http://127.0.0.1:8090 and allow microphone access. The page displays
generated text as it arrives and follows playback to highlight the current
word. Word timing is estimated between server-provided span endpoints. When
port forwarding, use a localhost browser origin for microphone access.

Run a two-turn interruption smoke with two 16 kHz mono PCM16 WAV files:

```bash
python examples/streaming_cascade/s5000/smoke_realtime.py \
  first.wav followup.wav --url http://127.0.0.1:8090 --require-heard
```

The smoke checks first-turn audio, interruption, same-session follow-up
audio and heard-prefix reporting. It can save the received audio with
`--output-dir`.

For a Chinese playback experiment, run the ForcedAligner worker in a
separate environment and add `--alignment-url http://127.0.0.1:8010
--min-cjk-clause-chars 6` to the speech profile command. With forced
alignment, the client uses aligned boundaries as they arrive. Until those
boundaries arrive, the client can use the short-span timing estimate.
The playground holds initial audio for at most 500 ms waiting for a
timing anchor.

Use `--prefetch-next` to enable the optional one-span lookahead. Compare
with the same profile and this flag omitted. Run the same two WAVs and
pass `--trace-timing` to record caption anchor arrival and simulated
playback underruns. In four alternating single-S5000 Chinese story and
barge-in trials per variant, both variants passed and neither recorded
a simulated underrun. Prefetch remains opt-in.

With `min_cjk_clause_chars: 6`, the optional
`session_nodes.tts.first_cjk_clause_chars: 3` allows an earlier natural
break only at the beginning of a reply. On three alternating pairs of
the same Chinese story and interruption inputs, all six replays passed.
Median time from end of user speech to first PCM was 5.58 s with a common
threshold and 4.64 s with the shorter opening threshold. Median time
from first PCM to the first aligned anchor was 1.85 s and 1.61 s,
respectively. Generated spans vary between runs. Both anchor medians
exceeded the browser's 500 ms hold, so initial highlighting may still
start after audio.

A Chromium replay of the deployed shorter-opening variant displayed text
738 ms before the first PCM event and queued the first PCM 501 ms after
it arrived. The first visible highlight followed the worklet queue push
by 1.30 s. The browser received 50 forced-aligned anchors and completed
the story. The initial highlight still lagged because its timing arrived
after playback had started. These are browser event times and model
alignment outputs, rather than human-labeled acoustic timing errors.
