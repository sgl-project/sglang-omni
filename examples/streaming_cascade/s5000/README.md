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
