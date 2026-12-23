# AmphionLive-1.0 native full-duplex serving

AmphionLive-1.0 listens to 16 kHz PCM16 input in 80 ms units while streaming 48 kHz speech over `/v1/realtime`. The 9B model uses a hybrid Qwen3.5 Thinker. The 4B and 1.7B models use dense Qwen3 Thinkers. All three use the same dots.tts speech stages.

## Session graph

`AmphionLivePipelineConfig` groups five stages into two `SessionGraph` nodes. The stages run in three processes on one GPU by default.

| Node | Stage | Process | Output |
| --- | --- | --- | --- |
| `input_route` | `perception` | `perception` | Streaming Nemotron FastConformer features and speech activity |
| `input_route` | `thinker` | `thinker` | Reply text, tool calls and turn decisions |
| `input_route` | `frame_out` | `thinker` | Completed input frame and speech or interrupt events |
| `speech` | `talker` | `talker` | Acoustic patches from the dots.tts latent engine |
| `speech` | `vocoder` | `talker` | PCM16 audio and reply events from the dots.tts streaming vocoder |

`sglang.unit.done` acknowledges completion of `input_route`. The `speech` node can keep synthesizing audio while the next input unit arrives. An interrupt from `input_route` preempts the active reply. At end of input, `sglang.input_audio.drained` waits for both nodes to finish.

### Session capacity

All three sizes default to `max_sessions: 1`. Set `max_sessions: 2` in YAML or pass `--max_sessions 2` to admit two sessions. To place the speech node on a second GPU, set `gpu: 1` for both `talker` and `vocoder` under `stages`.

The Thinker shares `max(16384, max_sessions * 4096)` KV positions across sessions. At 12.5 Hz, the default 16,384-position limit holds about 21 minutes of audio. Prompts, replayed or inserted tokens, and generated bursts also consume positions.

### Model modules

The following modules live under `sglang_omni/models/amphionlive/`.

| Module | Role |
| --- | --- |
| `config.py`, `spec.py` | Pipeline variants, session routes, checkpoint manifest and decode presets |
| `frame_payloads.py`, `json_fields.py` | Frame constants, payload types and field validation |
| `perception.py`, `perception_audio.py`, `perception_batch.py`, `perception_encoder.py` | Streaming mel features, speech activity, batched encoding and per-session encoder state |
| `frontend_contract.py`, `prompt_layout.py`, `prompt_profiles.py` | Frontend validation, tool rendering and session prompts |
| `engine_builder.py`, `thinker_backbone.py` | Thinker scheduler and Qwen model registration |
| `thinker.py`, `thinker_inputs.py`, `thinker_phases.py`, `thinker_state.py` | Forward passes, graph inputs, reply transitions and frame history |
| `prefill_fusion.py`, `fusion.py`, `user_fusion.py`, `audio_yield.py` | Batched audio-text fusion and causal yield prediction |
| `session_adapters.py`, `session_requests.py`, `session_results.py`, `reply_text.py` | Session lifecycle, frame requests, reply decoding and tool calls |
| `frame_out.py` | Input completion and routing to the speech node |
| `talker_engine.py`, `talker_session.py`, `talker_runner.py` | dots.tts engine construction, reply state and acoustic feedback |
| `talker_text.py`, `talker_numerals.py` | Stable text prefixes and spoken numbers |
| `talker_voice.py`, `talker_utils.py` | Voice selection, reference audio and leading silence trimming |
| `vocoder.py` | Streaming AudioVAE state, PCM16 chunks and reply completion |
| `realtime.py`, `realtime_events.py`, `realtime_feedback.py` | WebSocket session setup, startup warmup sessions, response events and speaking state |

## Frame processing

### Thinker graphs and fusion

The Thinker batches audio projection, windowed fusion and yield prediction across active sessions. The yield head uses recent audio to decide when to give the floor back to the user.

On 9B, a frame often extends an existing prefix by one token. `thinker_inputs.py` copies fused embeddings into a static buffer and routes eligible `EXTEND` batches through SGLang's `DECODE` CUDA graph. Multi-token prompts, replay batches with inserts and pending Mamba cache updates use the regular extension path. On 4B and 1.7B, SGLang's prefill CUDA graphs handle batches of fused input embeddings.

### Speech synthesis

`SpeechAdapter` maps Thinker frames to dots.tts requests and keeps one flow slot per active reply. `SpeechRunner` interleaves text input with acoustic feedback. The shared reference encoder caches up to 256 speaker embeddings.

The acoustic tail stores conditional and unconditional DiT rows together. It batches cached rows and groups empty or over-limit histories by length. Contiguous slots use KV views.

`SpeechVocoder` keeps the AudioVAE state between frames of the same reply. It streams PCM16 chunks and releases the reply state at completion or interruption. The [cookbook](../cookbook/amphionlive.md#9b-talker-dit-cache-boundary) reports sampling latency and memory on both sides of the DiT cache limit.

## Export and Serving

### Export a Serving Bundle

Choose an empty or new output directory. The exporter writes a standard dots.tts model under `talker/`. By default the exporter uses absolute symlinks to the source assets. Add `--copy-assets` to make the bundle portable.

Pass `--voices-dir` to package default voices; otherwise each session supplies `reference_audio`.

```bash
python scripts/export_amphionlive.py \
  --thinker AmphionLive/AmphionLive-1.0-9B \
  --output /path/to/exported-amphionlive-9b

python scripts/export_amphionlive.py \
  --verify \
  --output /path/to/exported-amphionlive-9b
```

### Launch Server

Preconfigured templates are provided in `examples/configs/`:

- `examples/configs/amphionlive_9b.yaml`
- `examples/configs/amphionlive_4b.yaml`
- `examples/configs/amphionlive_1_7b.yaml`

```bash
sgl-omni serve \
  --config examples/configs/amphionlive_9b.yaml \
  --model-path /path/to/exported-amphionlive-9b \
  --enable-realtime \
  --host 127.0.0.1 \
  --port 8080
```

## Validation

### Realtime serving

All three sizes met the realtime targets at the default of one session on a single A100-SXM4-80GB.

`benchmark_duplex_serving sweep` ran at `39d219376` with Full-Duplex-Bench v1.5, profile `amphionlive-v1`, `mps: auto`, CUDA graphs and 10 ODE steps. Each load used four pairs per subset, with clean and overlap inputs for a total of 32 sessions and 5,176 units. `C` is the number of concurrent sessions on one server.

| Model | `max_sessions` | C | Unit miss (%) | Unit lag p50 / p90 / p99 (ms) | First audio p50 / p90 (ms) | Buffer needed p50 / p90 (ms) | Underrun replies | Meets targets | Startup (s) | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 9B | 1 | 1 | 0.068 | 36.49 / 44.20 / 52.59 | 33.73 / 60.24 | 64.47 / 78.17 | 3.5/44 | Yes | 455.51 | 31421 |
| 9B | 2 | 1 | 0.135 | 37.32 / 44.72 / 53.79 | 37.95 / 68.29 | 64.47 / 81.09 | 6/44 | Yes | 284.32 | 32779 |
| 9B | 2 | 2 | 11.592 | 52.56 / 83.40 / 1588.70 | 64.21 / 87.30 | 117.53 / 2074.33 | 29/44 | No | 284.32 | 32779 |
| 4B | 1 | 1 | 0.328 | 43.81 / 50.23 / 60.53 | 43.42 / 73.09 | 57.62 / 78.43 | 4/44 | Yes | 184.22 | 23257 |
| 1.7B | 1 | 1 | 0.270 | 41.65 / 46.93 / 57.14 | 47.77 / 64.97 | 56.89 / 71.98 | 1/44 | Yes | 302.35 | 18287 |

At two concurrent sessions, the 9B unit miss rate exceeded the 1% limit.

The default 9B row averages each metric across two fresh servers, including the per-run percentiles and underrun counts. The two 9B loads with `max_sessions: 2` ran in order on one fresh server and share its startup time and peak memory. Each smaller model ran once on a fresh server. Startup measures time from launch to a successful `/health` response. GPU memory was sampled every 250 ms from launch to shutdown. No sessions failed, and there were no admission denials, in-session rejections or pacing violations.

### Full-Duplex-Bench accuracy

The full evaluation compares AmphionLive-1.0-9B at `c50d79d5e` with native PyTorch. Each server ran one session on an A100-SXM4-80GB or A800-SXM4-80GB with `ode_steps=10` and `mps: auto`. Full-Duplex-Bench v1.0 covers 727 samples and v1.5 covers 498 pairs. Listening Quality covers 1,171 replies of at least three seconds.

| Subset | Metric | Native PyTorch | SGLang-Omni |
| --- | --- | ---: | ---: |
| v1.0 synthetic_pause_handling | TOR ↓ / Intrusion (%) ↓ | **0.1168 / 13.1** | 0.1606 / 15.33 |
| v1.0 candor_pause_handling | TOR ↓ | **0.4352** | 0.4861 |
| v1.0 candor_turn_taking | TOR ↑ | 0.8908 | **0.9076** |
| v1.5 user_interruption | Respond / Resume (%) | 88.0 / **6.0** | **90.50** / 8.50 |
| v1.5 user_backchannel | Resume / Respond (%) | 92.9 / **0.0** | **98.98 / 0.00** |
| v1.5 talking_to_other | Respond / Resume (%) | 88.0 / 5.0 | **93.00 / 3.00** |
| v1.5 background_speech | Respond / Resume (%) | 80.0 / 13.0 | **87.00 / 10.00** |
| Listening Quality | Mean UTMOS ↑ | 4.31 | **4.48** |

All 1,723 sessions completed. Self-hosted Qwen3.8-27B BF16 judged the SGLang-Omni behavior labels for all 498 v1.5 pairs.

## Testing

```bash
CUDA_VISIBLE_DEVICES="" pytest -q tests/unit_test/test_stage_device_contract.py -k amphionlive
AMPHIONLIVE_E2E_MODEL_DIR=exported-amphionlive-9b pytest -q tests/test_model/test_amphionlive_realtime.py
```
