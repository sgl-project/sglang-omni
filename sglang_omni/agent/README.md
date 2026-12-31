# Event-Driven Async Agent Runtime (`sglang_omni/agent`)

Runtime layer on top of PR #7085's shared-cache inference substrate (`SharedCacheScheduler` / `SharedCacheAsyncLLM`), implementing the proposals in PR #7085 comments #11–#14 and bridging both DuplexCUA-Bench (`openai_realtime`) and SGLive.

## Layer boundaries

- `SharedCacheScheduler` / `SharedCacheAsyncLLM`: KV/GDN/PLE blocks, CacheViews, batching, graphs and MTP. No business state machine lives there.
- `sglang_omni/agent`: events, session reducer and epochs, concurrency arbitration, `ActionDraft -> ActionCommit` CAS gate, runtime view lifecycle hooks, and protocol adapters.
- Peripherals (VAD, ASR, TTS, desktop/browser executors) exchange typed text and events through adapters and never share KV with the text backbone.

## Module map

| File | Responsibility |
|---|---|
| `event.py` | `Priority` (P0/P1/P2), `EventKind`, immutable `Event`, per-session priority-ordered `EventBus` with append-only log |
| `session.py` | `SessionState`, `ItemRecord`, `reduce_session` epoch reducer, `SessionStore` (also stores ordered `items` indexed by client item id) |
| `transaction.py` | `ActionTransaction`, `ActionCommit` CAS gate, epoch-bound confirmation, idempotency keys, expiry, `UNKNOWN` / `TOMBSTONE` / `VERIFIED` state machine |
| `validation.py` | Tool argument JSON schema catalog (`type`, `required`, `enum`, `additionalProperties`, bounds) |
| `modes.py`, `arbiter.py` | Concurrent `Mode` specs, per-session priority+EDF queues, epoch-aware `asyncio` task preemption |
| `stream_sink.py` | `BranchStreamSink` — drops stale-epoch model outputs and routes action candidates through `commit_and_dispatch` |
| `tool_parser.py` | Incremental `<tool_call>` parser; keeps partial tags and unclosed JSON inside server drafts only |
| `coordinator.py` | `AsyncAgentCoordinator` — implements the 8 runtime hooks from comment #14 (`create_session`, `create_view`, `append_observation`, `emit_typed_event`, `cancel_stream`, `tombstone_view`, `flush_committed_block`, `subscribe_output`) plus interruption, confirmation, verification |
| `mock_backend.py` | `MockAgentBackend` (scripted steps or coroutine behaviors, probe weights) for CPU tests and bring-up |
| `adapters/shared_cache_backend.py` | `SharedCacheAgentBackend` wrapping PR #7085 `SharedCacheAsyncLLM` on NPU/CUDA (imports torch; never imported by CPU core) |
| `adapters/audio_io.py` | 20 ms-frame `EnergyVoiceActivityDetector` (exact `audio_start_ms`/`audio_end_ms`), `Transcriber` / `SpeechSynthesizer` protocols, CPU test implementations |
| `adapters/openai_realtime.py` (+ `session_update.py`, `realtime_response.py`, `realtime_protocol.py`) | GA `openai_realtime` wire handler (20-tool echo, continuous base64 audio append, server VAD, server-side barge-in cancel + `response.done(cancelled)`, `conversation.item.create/delete/truncate` with `previous_item_id` and client item ids, `finish_task` audio completion) |
| `adapters/realtime_server.py` | FastAPI app factory (`create_realtime_app`) mounting a standalone WS bridge with optional Bearer auth |
| `adapters/sglive_bridge.py` | `SGLiveBridge` and `SGLiveOutputPort` connecting SGLive gateway callbacks (partial ASR, final utterance, stop, steer, physical takeover, observations, confirmations) to the same coordinator |

## Key invariants enforced in code

1. **Epoch CAS without TOCTOU**: `ActionTransactionManager.commit` and `commit_and_dispatch` read live session state from `SessionStore` while holding `self.lock`, with no intervening `await`. Epoch updates land in `SessionStore` before task cancellation, so an old-epoch commit cannot slip through during interrupt handling. `commit_and_dispatch` transitions directly to `EXECUTING` inside one lock acquisition.
2. **No stale output after interruption**: `BranchStreamSink` re-checks current epoch before broadcasting any text or committing any action; even a backend that swallows `CancelledError` cannot emit into a newer epoch.
3. **Only committed actions cross the wire**: partial JSON or unclosed `<tool_call>` stays in `IncrementalToolCallParser` drafts; on GA Realtime the client executes tools only on `response.output_item.done` (`function_call`, `status="completed"`), which is emitted only for accepted commits (or confirmed high-risk commits).
4. **Executor ACK is not semantic success**: tool results move `EXECUTING -> ACK` (`NACK` on error); only verifier reconciliation moves `ACK`/`UNKNOWN -> VERIFIED` (or `RECOVERY`). `TOMBSTONE` and `ABORTED` never resurrect on late results. Irreversible actions interrupted after dispatch become `UNKNOWN`, never success.
5. **Client context folding mirrored in KV view item order**: server-emitted `function_call` and assistant `message` items are stored before `output_item.done` is sent, so client `conversation.item.delete` + `conversation.item.create(previous_item_id=...)` folds replace items in their exact original slot. `SharedCacheAgentBackend.flush_committed_block` commits finalized branch tails into the root chain non-destructively via `merge_blocks` (never mutating blocks referenced by other branch views).

## External DeepSeek ASR and TTS API integration

Speech input and output do not consume NPU HBM. `adapters/deepseek_audio_client.py` implements DeepSeek's official tool endpoints (note their paths and fields differ from OpenAI's default `/audio/*`):

- **ASR** (`DeepSeekAsrTranscriber`): `POST {base_url}/v1/tools/asr`, multipart `file` field only (16-bit PCM WAV; native 24 kHz supported). Non-streaming per VAD utterance; response `text` is used. No `model` or `language` fields are sent.
- **TTS** (`DeepSeekTtsSynthesizer`): `POST {base_url}/v1/tools/tts`, JSON `text`, `voice_id` (`stella` default or `tide`), `format: "pcm"`, `filter_markdown: true`. `pcm` returns raw 24 kHz 16-bit mono PCM directly, requiring no WAV decode or resample. Empty/odd-byte bodies are treated as failed audio.
- Both retry 429/503/504 and transport errors with bounded backoff and never retry 400 client/content-filter errors. `AudioApiError` is isolated inside the realtime bridge: ASR failure skips that utterance, TTS failure omits that audio clause, and neither emits fatal `server_error` frames to the benchmark client.
- Key handling: set `DEEPSEEK_API_KEY` in the environment (never in code, YAML, or git). Locally on this Mac the key is stored outside all git repos at `~/.config/duplexcua/deepseek.env` (0600): `source ~/.config/duplexcua/deepseek.env`.

Real API round-trip verified from the Mac on 2026-12-31 (English sentence, `voice_id="stella"`): TTS synthesized 4.24 s of real PCM in 1.23 s wall time, and DeepSeek ASR transcribed that PCM back verbatim in 0.53 s wall time. Note that ASR is non-streaming (no partial text during speech) and TTS has no resume-after-interrupt; barge-in drops unplayed clauses server-side, and future TTFA optimization can use DeepSeek's WebSocket TTS (`wss://api.deepseek.com/v1/tools/tts`) to stream PCM frames before a clause finishes.

Usage on the server side (once machine access is authorized and outbound reachability to `api.deepseek.com` is verified in the container):

```python
from sglang_omni.agent.adapters.deepseek_audio_client import (
    DeepSeekAsrConfig, DeepSeekAsrTranscriber, DeepSeekTtsConfig, DeepSeekTtsSynthesizer,
)
asr = DeepSeekAsrTranscriber(DeepSeekAsrConfig())
tts = DeepSeekTtsSynthesizer(DeepSeekTtsConfig())
app = create_realtime_app(coordinator, model_name, asr, tts, api_key=...)
```

## Running CPU tests locally (no torch, no NPU)

From the repository root with a pure Python 3.12 env containing `pytest`, `pytest-asyncio`, `pydantic`, `fastapi`, `uvicorn`, `websockets`, `httpx`:

```bash
python -m pytest tests/unit_test/agent/ -v
```

Real-client loopback check (uses the sibling `full-duplex-cua-bench/.venv` official `CompatibleRealtimeSession` client, no Lume VM):

```bash
# From the DuplexLLM workspace root:
PYTHONPATH=sglang-omni .venv-agent-cpu/bin/python tools/verify_realtime_endpoint.py --spawn-local-mock
```

Pre-Lume check of any running endpoint (e.g. via SSH tunnel to the NPU server once authorized):

```bash
full-duplex-cua-bench/.venv/bin/python tools/verify_realtime_endpoint.py \
  --endpoint ws://127.0.0.1:18000/v1/realtime --model <model-name> --api-key <token>
```

## Remaining server-only bring-up (once machine access is authorized)

1. In the NPU container, load Qwen4 (`Qwen4-35B-A3B-w4a8-mtp`, applying the 128 `ngram_embedding.shard_*.scale` weights skipped by upstream `load_weights` and `HCCL_OP_EXPANSION_MODE=AIV`) through the repository's existing working `ModelRunner` initialization script in `/home/y00951466/qwen35` (`test_shared_cache_e2e.py` etc.), then wrap its `SharedCacheAsyncLLM` as:
   `backend = SharedCacheAgentBackend(llm, tokenizer, max_new_tokens=..., temperature=..., stop_token_ids=...)`.
2. Instantiate `AsyncAgentCoordinator(backend, schema_validator=..., risk_classifier=...)` and plug real NPU/remote ASR (`Transcriber` implementation) and TTS (`SpeechSynthesizer` returning 24 kHz PCM16) into `create_realtime_app(...)`.
   Bind the server to `127.0.0.1:<port>` only (host network mode in the container means `0.0.0.0` would expose the port on the server's external interface) and forward with `ssh -L 127.0.0.1:<port>:127.0.0.1:<port> blue-A3-04`.
3. Replace `ScriptedTranscriber` with streaming/partial ASR feeding `coordinator.probe_view` intent/readiness probes, and route speaker/playback stop into `driver.interrupt` so audio playback halts immediately on barge-in.
4. For SGLive real-environment runs, connect the SGLive gateway's ASR/session/executor callbacks to `SGLiveBridge` via an `--agent-backend async_llm` switch, leaving default `default` untouched as baseline B1.
