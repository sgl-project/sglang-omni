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

For word highlighting timed to the generated audio, run the alignment worker
with Qwen3-ForcedAligner and add the following flags when rendering the speech
profile.

```text
--timed-speech --alignment-url http://127.0.0.1:8010 --first-cjk-clause-chars 3 --min-cjk-clause-chars 6
```

```bash
python examples/streaming_cascade/alignment_worker.py --model "$ALIGNER_MODEL_PATH" --device cpu --port 8010
```

In the MUSA image, use `--device musa:0` to run the worker on the visible S5000.
The worker can share the card with ASR, chat and TTS if the profile leaves
enough VRAM. In an alternating replay of eight recorded Chinese speech
segments on a single S5000, the CPU worker's warm request medians were
129–181 ms and the MUSA worker's were 90–103 ms. The two workers returned
identical text and audio intervals for all eight segments.

Qwen3-TTS streams PCM. By default, timed speech collects a complete synthesized
span, aligns it, and sends the word offsets before that span's PCM. The LLM
keeps streaming text. With prefetch enabled, the next span can be synthesized
and aligned in parallel. A shorter first clause can reduce the wait in
Chinese replies. An oversized span or alignment failure falls back to playing
the original audio with span-end progress.

If the Qwen3-TTS service returns all-zero PCM on this MUSA image, disable
the stateful codec decoder. This selects the left-context streaming decoder
while retaining the configured vocoder dtype. Run `smoke_realtime.py` after
restarting TTS to verify both replies contain an audio signal. For changes to
the decoder or its precision, also compare recordings of the same text with
the same reference voice. The smoke test checks for audible PCM and cannot
verify pronunciation or tone.

```text
--vocoder.factory.enable_stateful_codec_decoder false
```

Use `--whole-sentences` for sentence-by-sentence narration. Each completed
sentence becomes a single TTS request while chat text continues to stream.
Commas and length limits do not split the speech in this mode. The voice
prompt asks the model to open with a short, complete sentence. Add
`--incremental-alignment` with `--timed-speech` and `--alignment-url` to send
stable word timings and corresponding PCM while the full sentence is still
being synthesized. Word timings are committed before playback and emitted
once. If the prefix is still unstable, the synthesizer waits for more PCM
and uses whole-span alignment at the end. Continuous playback still depends
on how quickly TTS produces audio.

Qwen3-TTS can return low-level audio at the start of each new sentence.
Use `--drop-quiet-start` to try trimming that audio before forced
alignment. The synthesizer keeps 50 ms before the first sample above the
onset threshold.

### Inkling-2-Mini chat on S5000

The `speech` and `tool` modes of `render_profile.py` configure Qwen chat. Changing
`--chat-model-name` does not switch the reasoning parser, tool syntax, or runtime
to Inkling. For the standalone Inkling check, use the launcher below.

The Inkling chat server runs in a separate SGLang environment. The default installer builds the CUDA environment. For MUSA, set `INKLING_MUSA_PYTHON` to the absolute path of a prebuilt interpreter with the Inkling port installed. The [tested runtime requirements and SGLang patch](https://github.com/yingzhou-bjtu/sglang-omni/tree/d98a6d51964ffcc3f4f507165015fa662e4669aa/examples/streaming_cascade/s5000/inkling_musa) describe the required MUSA source baseline and wheels. A vanilla SGLang checkout does not provide that runtime.

```bash
bash examples/streaming_cascade/inkling_chat_service.sh serve \
  --model-path "$INKLING_MODEL_PATH" --speculative-algorithm DSPARK \
  --attention-backend triton --speculative-draft-attention-backend triton \
  --sampling-backend pytorch --reasoning-parser inkling --tool-call-parser inkling2 \
  --context-length 2048 --max-total-tokens 2048 --swa-full-tokens-ratio 1 \
  --cuda-graph-backend-prefill full --cuda-graph-bs-prefill 16 32 64 128 \
  --cuda-graph-bs-decode 1 --host 127.0.0.1 --port 18003
```

With the server running, use `python3 examples/streaming_cascade/s5000/inkling_musa/check_service.py --base-url http://127.0.0.1:18003` to check a first token, a deterministic answer, a streamed speech-tool call and actual DSpark verification. This checks the chat service in isolation.

### TTS priority on a dedicated single-GPU demo

When the chat and TTS servers share one S5000, use the optional speech proxy
to give pending TTS requests bounded GPU time. The proxy uses the SGLang chat
server's `in_place` pause mode, which retains the current generation and KV
cache. It resumes chat between bursts and after the last speech request ends.
The pause applies to the whole chat server, so use a chat instance dedicated
to this demo.

```bash
python examples/streaming_cascade/s5000/tts_priority_proxy.py \
  --llm-url http://127.0.0.1:8008 \
  --tts-url http://127.0.0.1:8005 \
  --port 18005 \
  --speech-burst-seconds 0.65 \
  --llm-window-seconds 0.50
```

Set `session_nodes.tts.base_url` in the cascade profile to
`http://127.0.0.1:18005/v1`. The proxy and both upstreams use loopback addresses.
The example uses the measured single-card windows for `--whole-sentences
--timed-speech --incremental-alignment --prefetch-next`. Keep the BF16 stateful
vocoder on a working device. Check both time to first playback and Worklet
stalls at the first sentence boundary when comparing configurations.

### Debug timeline

Launch `sgl-omni serve` with `SGLANG_OMNI_CASCADE_TRACE=1`, then open
the playground's **Debug timeline** and enable **Record timings**.
Adding `?timeline=1` to the playground URL opens it and starts recording.
The panel shows LLM streaming, TTS synthesis, Qwen alignment, PCM arrival,
and browser playback for each reply. The sentence rows show the wait from a speakable span to its TTS request, the estimated quiet at both edges of the raw PCM, any inserted pause, and the audio gap between aligned words. **Worklet buffer** shows how much audio was queued ahead of each span when it arrived at the Worklet. Playback stalls show when that queue ran dry and later resumed.

Use **Export JSON** to save a shareable recording with stage names, timings,
response IDs, and audio/text offsets. It contains no conversation text or PCM.
For each span, `tts.first_pcm`, `tts.pcm_progress`, and `tts.done` report
the cumulative duration of raw audio received from TTS as `audio_ms`.
Progress events are sampled after at least 240 ms of additional audio.
The export keeps server, browser receipt, and Worklet times in separate clock
domains. Compare timestamps from the same clock to measure an interval.

The player normally buffers 300 ms of PCM before starting and after an underrun; a completed response flushes the tail. To compare playback reserves, rerun the same turn with `?timeline=1&playbackBufferMs=300`, `200`, and `100`. The exported `playback_buffer_ms` labels each recording. Compare speech end to `playback.start` on the client clock, and each reply's `playback_stalls` count and duration. A smaller reserve is not necessarily faster to the last word.

As a controlled comparison, four saved direct TTS delivery traces per model were replayed through the same 24 kHz worklet in 128-sample blocks. For Qwen3-TTS, median simulated playback start from the HTTP request was 184 ms at a 300 ms reserve and 115 ms at 100 ms, with no underruns in either arm. For Drama 3 with MATE, the corresponding medians were 373 and 171 ms, but lowering the reserve introduced four underruns across the four traces (longest 32 ms). This isolates buffering with fixed arrivals; it does not include realtime WebSocket delivery, browser scheduling, or device output latency.

Use **Interrupt fade** in the Timeline to adjust the tail of interrupted speech. The options are Off, ½, 1, 1½, and 2 characters, at approximately 180 ms per character. The default is 1 character. Changes apply on the next interruption. Set the initial value with `?timeline=1&interruptFadeChars=0.5`.

The fade uses audio already queued in the browser, so it can be shorter when the queue is low. When timing recording is enabled, the Timeline shows the actual length in **Fade ms**, and the `playback.stop` event exports it as `fade_ms`.

To start an unpunctuated Chinese opening earlier, install `rjieba` in the
cascade environment and add `--first-cjk-span-max-chars 8` to the profile
command. The cascade prefers an earlier sentence or clause boundary. When a
continuous run of Han characters exceeds the limit, it chooses a word
boundary within eight characters and tries to keep short phrases together.
The default is disabled and the limit applies to the first spoken span only.
To bound later unpunctuated Chinese spans as well, add
`--max-cjk-span-chars 14`. The first spoken span uses that limit unless
`--first-cjk-span-max-chars` supplies a separate limit.

Launch the playground in another terminal:

```bash
python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090
```

Open http://127.0.0.1:8090 and allow microphone access. The page displays
generated text as it arrives. With word intervals it highlights the current
word according to the browser's playback position and clears the highlight
during pauses. When port forwarding, use a localhost browser origin for
microphone access.

Run a two-turn interruption smoke with two 16 kHz mono PCM16 WAV files:

```bash
python examples/streaming_cascade/s5000/smoke_realtime.py \
  first.wav followup.wav --url http://127.0.0.1:8090 --require-heard
```

The smoke checks first-turn audio, interruption, same-session follow-up
audio and heard-prefix reporting. With `--timed-speech`, add
`--require-word-timing` to verify that intervals arrive before their PCM.
Use `--output-dir` to save the received audio.

Use `--prefetch-next` to prepare one upcoming span. With timed speech the
next request can start when TTS returns the current span's first raw PCM.
Its PCM and word intervals are prepared in advance and delivered in reply
order. Untimed speech prefetches the next span's first PCM chunk. Compare
with the same profile and this flag omitted. Run the same two WAVs and
pass `--trace-timing` to record caption anchor arrival and simulated
playback underruns.

With both options enabled, `--timing-startup-reserve-ms` can protect very
short openings. If the first span's audio is shorter than the reserve,
the cascade gives the pending second span up to that many milliseconds to
finish before releasing the first span. The limit is zero by default.

### History prefill during transcription

For a chat server with prefix caching and support for zero output tokens, add `--prefill-history` when rendering a profile. The one-H100 Inkling voice demo already enables `session_nodes.dialog.prefill_history`. Speech end starts a request for committed history; only the final transcript starts generation. To measure net benefit, alternate off/on with the same warmed backend, history and recordings. Start each arm with equivalent cache contents. Check request overlap and prefix cache hits, then compare speech end to first playback p50/p90.

### Qwen3-TTS and Drama 3 on S5000

On one S5000 (80 GiB), the services ran sequentially with the same reference recording, transcript and Mandarin/English inputs, two repetitions per language. First PCM is measured at the HTTP client; RTF is request time divided by generated audio duration. These are individual samples, not H100 or browser latencies.

| Service | First measured request, zh (ms) | Second zh: first PCM (ms) / RTF | Second en: first PCM (ms) / RTF |
|---|---:|---:|---:|
| Qwen3-TTS 1.7B Base | 91 | 66 / 0.231 | 77 / 0.225 |
| Drama 3 with MATE codec | 263 | 168 / 0.452 | 168 / 0.449 |

For an authorized offline listening comparison, the [paired sample client and commands](https://github.com/yingzhou-bjtu/sglang-omni/tree/bd8983ebc946800a0e2a1aa1d6a77d906a2821c5/examples/streaming_cascade/s5000#compare-streaming-speech-services) save validated WAVs from both endpoints. Use fresh WAV paths. Hide model names and alternate sample order for listeners. Record intelligibility, naturalness and voice similarity separately. Timing and ASR agreement are not listening scores.
