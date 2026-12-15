# AmphionLive-1.0 Native 80 ms Full-Duplex Serving in SGLang-Omni

## Overview

`AmphionLive-1.0` (`9B`, `4B`, and `1.7B`) is a native 80 ms full-duplex speech model family that listens continuously while speaking, supports barge-in yielding directly from audio, and synthesizes 48 kHz streaming speech.

This integration brings AmphionLive-1.0 into SGLang-Omni as a self-contained 3-stage streaming pipeline (`Perception -> Thinker -> Talker`) with zero edits to SGLang core:

```text
16 kHz PCM16 (80 ms frames)
  -> Stage 0: Perception (streaming cache-aware Nemotron FastConformer)
  -> Stage 1: Thinker (SGLang Qwen3.5 Hybrid 9B or Qwen3 Dense 4B/1.7B + Batched Fusion/Yield)
  -> Stage 2: Talker (native Dots.TTS streaming LLM + 10-step DiT ODE + cached 48 kHz vocoder)
  -> 48 kHz PCM16 + full-duplex control events (/v1/realtime)
```

## Session capacity

| Checkpoint | Default `max_sessions` | Default Thinker KV tokens |
| --- | ---: | ---: |
| 9B | 1 | 16,384 |
| 4B | 1 | 16,384 |
| 1.7B | 1 | 16,384 |

The single-GPU default targets the 80 ms realtime SLO. Raise `max_sessions` in YAML or pass `--max_sessions 2` to admit two calls. To run Talker on a second GPU, set `stages.talker.gpu: 1` in YAML.

The Thinker shares `max(16384, max_sessions * 4096)` KV positions across calls. At `max_sessions=1`, the audio-only upper bound is 21.8 minutes at 12.5 Hz. Prompts, replayed tokens and generated bursts also consume positions.

## Architecture and Key Optimizations

### 1. Native 3-Stage Pipeline (`sglang_omni/models/amphionlive/`)

| Module | Role |
| --- | --- |
| `config.py` | Pipeline configs (`AmphionLive9BPipelineConfig`, `AmphionLive4BPipelineConfig`, `AmphionLive17BPipelineConfig`), per-stage GPU placement, FP8 quantization pass-through |
| `spec.py` | 80 ms frame protocol constants, session state enums, and wire schemas |
| `perception.py` | Streaming Nemotron FastConformer encoder with per-session cache management |
| `fusion.py` | Batched audio-text fusion projection and sliding-window barge-in yield head |
| `thinker.py` | SGLang-backed Thinker runner, custom `AmphionLiveQwen35ForCausalLM` (9B hybrid) and `AmphionLiveQwen3ForCausalLM` (4B/1.7B dense), full CUDA Graph replay |
| `thinker_state.py` | Per-session state, frame requests and batched prefill fusion |
| `session_adapters.py` | Session lifecycle, frame preparation and output assembly |
| `engine_builder.py` | Thinker scheduler factory, model registration setup and warmup |
| `talker.py`, `native_talker.py`, `talker_async.py` & `talker_utils.py` | Asynchronous Dots.TTS stage that runs each reply as a streaming session of the shared `sglang_omni/models/dots_tts/` engine (SGLang backbone, batched flow tail, slot-pooled streaming vocoder) |
| `realtime.py` | `/v1/realtime` WebSocket adapter |

### 2. 9B Hybrid 1-Token Full CUDA Graph (`thinker.py`)

In AmphionLive-1.0 9B (`Qwen3.5` hybrid: 24 Gated DeltaNet + 8 full-attention layers), a regular 80 ms duplex frame after `frame == 0` is a 1-token continuation (`prefix > 0`, `extend_len == 1`) with fused audio-text embeddings. Replay and inserted tokens can make later frames multi-token extensions. Because SGLang's `PrefillCudaGraphRunner` targets dense full-attention models, naive hybrid serving runs eager `EXTEND` (~46–49 ms/step).

`AmphionLiveQwen35ForCausalLM` and `AmphionLiveThinkerRunner` eliminate this overhead with zero SGLang core modifications:

- Pre-allocates a static GPU `decode_embeddings_buffer` (`HYBRID_DECODE_GRAPH_BUFFER_SLOTS = 64`, ~0.5 MiB) after weight load and prior to CUDA Graph capture.
- Enables SGLang's native `DecodeCudaGraphRunner` with hybrid batch-size buckets (`build_hybrid_decode_cuda_graph_batch_sizes`).
- Routes all eligible 1-token hybrid `EXTEND` continuations through `ForwardMode.DECODE` full CUDA Graph replay (`custom_prefill_forward`), falling back cleanly to eager `EXTEND` for multi-token prompts, replay or inserts, pending Mamba cache mutations, or batches the graph runner rejects.

On A100-80GB, this delivers `2.28x–2.42x` Thinker speedup (`47.62 -> 19.70 ms` at `N=4`, `49.30 -> 21.67 ms` at `N=8`, `100%` graph hit rate, `+0.04 GiB` VRAM) and cuts live single-session `frame_ms` from ~89–92 ms to `43.5 ms`.

### 3. 4B and 1.7B Dense Prefill CUDA Graph

For `AmphionLive-1.0-4B` and `AmphionLive-1.0-1.7B` (`Qwen3` full-attention), SGLang's `PrefillCudaGraphRunner` accelerates batched 1-token prefill embeddings (`30.04 -> 15.09 ms` for 4B at `N=1`, `25.62 -> 12.91 ms` for 1.7B at `N=1`, up to `713.8 slots/s` at `N=16`).

### 4. Batched Fusion/Yield Heads and Asynchronous Talker

- `audio_proj`, `fusion_window`, and `audio_yield_head` execute in a single batched pass across all active sessions per step, removing linear per-session head scaling (`83.84 -> 49.82 ms` at 9B `N=8` eager; `111.64 -> 38.79 ms` at 4B `N=16` eager).
- Talker synthesis runs asynchronously on a dedicated stage process with `ode_steps=10` (recommended default; lower ODE step counts degrade UTMOS and perceptual quality).
- The native Talker uses `sglang_omni/models/dots_tts/` for synthesis. Each reply owns one streaming session. A new reply cuts off the previous reply and discards its pending audio. `DotsSessionAdapter.run_units` batches incremental appends across replies and collects the results. `DotsVocoderSlotPool` decodes the due patches in one step with optional CUDA graphs. `DotsReferenceEncoder` caches speaker embeddings (256 items, 64 MiB).
- The acoustic tail stores each request’s conditional and unconditional DiT rows together. Contiguous slots use KV views in eager mode. CUDA graphs use views for contiguous prefixes and indexed access for other slot layouts. Each request shares one semantic encoder slot across both branches.
- The runner stages EOS flags before sampling and reads them after feedback encoding. For fixed preroll patches, the tail advances the random generator and updates conditioning. It skips a full DiT solve when every row in the same history-length group has a known patch. Cached steps still run to update persistent KV.

## Export and Serving

### Export a Serving Bundle

Choose an empty or new output directory. By default the exporter uses absolute symlinks to the source assets. Add `--copy-assets` to make the bundle portable.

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

For Hopper/H20 FP8 serving or dedicated-GPU Talker placement, set `quantization: fp8` and/or update `stages.talker.gpu` in the YAML config.

## Validation Summary (A100-80GB, `ode_steps=10`)

### Full Full-Duplex-Bench v1.0 + v1.5 Accuracy Parity (1,225 / 1,225 Samples, 9B)

| Subset | Samples | Metric | PyTorch Offline | SGLang-Omni (`ode=10`) |
| --- | ---: | --- | ---: | ---: |
| v1.0 `synthetic_pause_handling` | 137 | TOR ↓ | `0.1168` | `0.1168` |
| v1.0 `candor_pause_handling` | 216 | TOR ↓ | `0.4352` | `0.4676` |
| v1.0 `icc_backchannel` | 55 | TOR / JSD | `0.4909` / `0.8711` | `0.5091` / `0.8660` |
| v1.0 `candor_turn_taking` | 119 | TOR ↑ / Lat ↓ | `0.8908` / `0.4954 s` | `0.8908` / `0.4733 s` |
| v1.0 `synthetic_user_interruption` | 200 | TOR ↑ / Lat ↓ | `0.9650` / `0.5401 s` | `0.9650` / `0.4904 s` |
| v1.5 `user_interruption` | 200 | Stop / Resp ↓ | `1.1870 s` / `0.8027 s` | `1.2037 s` / `0.7727 s` |
| v1.5 `user_backchannel` | 98 | Stop / Resp | `0.7248 s` / `2.4212 s` | `0.7317 s` / `2.2979 s` |
| v1.5 `talking_to_other` | 100 | Stop / Resp | `1.1175 s` / `0.7889 s` | `1.1346 s` / `0.8268 s` |
| v1.5 `background_speech` | 100 | Stop / Resp | `1.0847 s` / `0.9425 s` | `1.0740 s` / `0.8898 s` |
| UTMOS (speaking outputs) | 954 vs 958 | Mean / Median ↑ | `4.3130` / `4.3779` | `4.3071` / `4.3791` |

### 1x Real-Time Replay Wall-Clock Latency (`--audio-clock wall`, `ode_steps=10`)

| Model | N=1 `first_audio` p50 | N=1 `frame_ms` p50 | N=1 `audio_rtf` p50 | N=1 `c200` | N=2 `frame_ms` p50 | N=2 `c200` | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AmphionLive-1.0-9B` (Hybrid CG) | `529 ms` | `43.5 ms` | `0.840` | `100%` | `55.2 ms` | `100%` | `40.0 GiB` |
| `AmphionLive-1.0-4B` (Prefill CG) | `551 ms` | `45.5 ms` | `0.838` | `100%` | `56.1 ms` | `100%` | `46.2 GiB` |
| `AmphionLive-1.0-1.7B` (Prefill CG) | `548 ms` | `42.1 ms` | `0.839` | `100%` | `54.5 ms` | `100%` | `39.9 GiB` |

### Full FD-Bench v1.5 Wall-Clock Validation (498 / 498 Samples per Model, `N=2`, `--audio-clock wall`)

| Model | OK | `frame_ms` p50 | `first_audio` p50 | `c200` | `user_interruption` Stop / Resp | UTMOS Mean / Median |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| `AmphionLive-1.0-9B` (Hybrid CG) | 498/498 | `71.4 ms` | `600.3 ms` | `97.4%` | `1.472 s` / `1.548 s` | `4.261` / `4.347` |
| `AmphionLive-1.0-4B` (Prefill CG) | 498/498 | `68.6 ms` | `590.9 ms` | `98.8%` | `1.167 s` / `1.795 s` | `4.238` / `4.322` |
| `AmphionLive-1.0-1.7B` (Prefill CG) | 498/498 | `61.9 ms` | `556.4 ms` | `97.8%` | `1.025 s` / `1.441 s` | `4.116` / `4.188` |

## Testing

```bash
CUDA_VISIBLE_DEVICES="" pytest -q tests/unit_test/amphionlive/ -m "not accelerator"
```

All CPU unit tests and repository linters (`black`, `isort`, `ruff`, `check_leading_underscore.py`, `check_if_else.py`) pass cleanly.
