# S5000 cascade helpers

## TTS priority proxy

`tts_priority_proxy.py` sits in front of a loopback TTS service and a dedicated
loopback SGLang server. The first speech request in each continuous speech
period pauses generation in place for at most 1.25 seconds, lets TTS produce its
first audio burst, then resumes chat decoding. Further speech requests in that
same active period do not pause the LLM again. A later speech period after all
speech requests drain gets one fresh priority burst.

On SGLang versions that protect `/pause_generation` and `/continue_generation`,
set `SGLANG_ADMIN_API_KEY` in the dedicated LLM and proxy environments before
starting them. The proxy sends that credential only to its loopback LLM control
origin, never to TTS. A successful speech response by itself does not prove
priority was applied: check that both control endpoints accepted the request.

```bash
python examples/streaming_cascade/s5000/tts_priority_proxy.py \
    --port 8006 \
    --tts-url http://127.0.0.1:8005 \
    --llm-url http://127.0.0.1:8000
```

Both origins must be plain HTTP loopback origins and must be different
services. The proxy forwards only `/v1/audio/speech` and `/v1/models`, preserves
streamed response bodies, and resumes the LLM when a client disconnects or the
proxy is cancelled. Tune both windows only from measured first-PCM and decoding
progress results.
