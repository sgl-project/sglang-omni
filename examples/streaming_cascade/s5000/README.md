# S5000 model services

For Inkling-2-Mini, use `inkling_chat_service.sh` with `INKLING_MUSA_PYTHON` pointing to an existing MUSA-enabled SGLang interpreter that supports the Inkling model, tool parser and DSpark. The launcher does not install that external runtime. The Qwen `speech` and `tool` profile renderer does not select an Inkling parser, even when given a different served-model name.

```bash
python examples/streaming_cascade/s5000/render_profile.py speech \
  --chat "$CHAT_MODEL_PATH" --asr "$ASR_MODEL_PATH" --tts "$TTS_MODEL_PATH" \
  --output speech.yaml
sgl-omni serve --config speech.yaml --enable-realtime
```

The default profile uses ASR-backed alignment. To use a running forced aligner, pass `--alignment-url`. The optional `--prefill-history`, `--prefetch-next` and `--min-cjk-clause-chars` switches generate configuration for runtimes that implement those options; leave them unset on a runtime without them.

The [paired TTS sampler](../../../benchmarks/tts_serving/README.md) compares two running speech services using the same inputs.

To check a running service, replay two 16 kHz mono PCM16 recordings. The first should ask for a long reply; the second interrupts it. The replay fails unless both inputs have final transcripts, the first audible reply is cancelled and the second completes with non-silent PCM:

```bash
python examples/streaming_cascade/s5000/smoke_realtime.py long-request.wav follow-up.wav \
  --require-heard --trace-timing --output-dir replies
```

Add `--require-word-timing` to the replay when testing a runtime that publishes word timing. For a speech runtime with incremental alignment, render with `--alignment-url`, `--timed-speech`, `--whole-sentences` and `--incremental-alignment`. `probe_prefix_alignment.py` compares Chinese word boundaries on growing PCM prefixes against the full recording. Client-side cancellation does not itself prove that the LLM scheduler stopped decoding.

Before testing the full cascade, isolate the Inkling chat service with `python examples/streaming_cascade/check_inkling_service.py --base-url <URL>`. This HTTP-only check requires DSpark and tool calling, not MUSA. It verifies generation, streamed tool arguments and nonzero speculation counters independently of ASR and TTS.
