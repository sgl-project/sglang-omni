# AmphionLive-1.0

[AmphionLive-1.0](https://github.com/AmphionTeam/AmphionLive) ([technical report](https://arxiv.org/abs/2612.13684)) is an open-source native full-duplex voice interaction model family from [AmphionTeam](https://huggingface.co/AmphionLive). The model listens in **80 ms** units while streaming 48 kHz speech. It decides when to speak or yield to an interruption and can call tools or delegate tasks.

SGLang-Omni serves AmphionLive-1.0 over `/v1/realtime` with five stages in three processes. Perception runs in one process, Thinker and `frame_out` share a second, and the dots.tts Talker and streaming vocoder share a third.

```text
input_route: 16 kHz PCM16 -> perception -> thinker -> frame_out -> sglang.unit.done
                                                         |
speech:                                                  +-> talker -> vocoder -> 48 kHz PCM16
```

| Checkpoint | Backbone | Config template | Default `max_sessions` |
| --- | --- | --- | ---: |
| [`AmphionLive/AmphionLive-1.0-9B`](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B) | Qwen3.5 hybrid (24 Gated DeltaNet + 8 full-attention layers; MiMo-V2.6-Distill-Qwen-9B base) | `examples/configs/amphionlive_9b.yaml` | 1 |
| [`AmphionLive/AmphionLive-1.0-4B`](https://huggingface.co/AmphionLive/AmphionLive-1.0-4B) | Qwen3-4B (dense) | `examples/configs/amphionlive_4b.yaml` | 1 |
| [`AmphionLive/AmphionLive-1.0-1.7B`](https://huggingface.co/AmphionLive/AmphionLive-1.0-1.7B) | Qwen3-1.7B (dense) | `examples/configs/amphionlive_1_7b.yaml` | 1 |

All sizes share the [`AmphionLive/AmphionLive-1.0-Talker`](https://huggingface.co/AmphionLive/AmphionLive-1.0-Talker) speech synthesizer. AmphionLive code and model weights are released under the Apache License 2.0; each Hugging Face model card lists upstream component terms.

## Quick start

### Installation and model bundle export

Follow the [CUDA installation guide](../get_started/installation.md) on Linux with NVIDIA CUDA GPUs. Run the commands below from the repository root.

For Intel GPUs, follow the [AmphionLive XPU recipe](../other_platforms/installation_xpu.md#amphionlive-10-native-full-duplex-speech-to-speech-two-xpus): the 1.7B checkpoint runs on two 24 GB cards.

Assemble and verify a serving bundle directly from the published Hugging Face repositories (`AmphionLive/AmphionLive-1.0-{9B,9B-FP8,4B,1.7B}`, `AmphionLive/AmphionLive-1.0-Talker`, and `nvidia/nemotron-3.5-asr-streaming-0.6b`). The script accepts either Hugging Face repo IDs (downloaded automatically via `huggingface_hub`) or local directories, bundles the default v5.1 frontend contract, merges `heads.safetensors` + `audio_proj.safetensors` into `duplex_heads.safetensors`, writes the standard dots.tts layout under `talker/`, and verifies the bundle:

```bash
python scripts/export_amphionlive.py \
  --thinker AmphionLive/AmphionLive-1.0-9B \
  --output /path/to/exported-amphionlive-9b

# Optional: re-verify an existing bundle directory
python scripts/export_amphionlive.py \
  --verify \
  --output /path/to/exported-amphionlive-9b
```

Choose an empty or new output directory. By default the exporter uses absolute symlinks to the source assets. Add `--copy-assets` to make the bundle portable.

Without `--voices-dir`, sessions must supply `reference_audio`. Pass `--voices-dir /path/to/AmphionLive/model_serving/voices` (including `serena.wav` for the default voice) for default sessions or the `amphionlive-v1` benchmark.

For prequantized FP8 serving, pass `--thinker AmphionLive/AmphionLive-1.0-9B-FP8` and set `quantization: fp8` in the launch config.

### Start the server and check readiness

Launch SGLang-Omni with one of the templates in `examples/configs/` (`amphionlive_9b.yaml`, `amphionlive_4b.yaml`, or `amphionlive_1_7b.yaml`) and `--enable-realtime`:

```bash
sgl-omni serve \
  --config examples/configs/amphionlive_9b.yaml \
  --model-path /path/to/exported-amphionlive-9b \
  --enable-realtime \
  --host 127.0.0.1 \
  --port 8080
```

`--enable-realtime` is required because AmphionLive-1.0 is a realtime-only full-duplex pipeline. In another terminal, verify readiness:

```bash
curl -fS http://127.0.0.1:8080/v1/realtime/capabilities
```

Continue once this returns HTTP 200 with `"native_full_duplex":true`, `"native_unit_ms":80`, and `"output_audio_format":{"type":"audio/pcm","rate":48000}`.

### Connect over `/v1/realtime`

Over `ws://127.0.0.1:8080/v1/realtime`, clients speak the shared [Native Full-Duplex Protocol](../developer_reference/full_duplex_guide.md#native-full-duplex-protocol):

1. Wait for `session.created`, then send `session.update` with optional `instructions` and either a packaged `session.sglang.voice` or a reference clip. If the bundle has no packaged voices, `/v1/realtime/capabilities` omits `voices`. Set `session.sglang.reference_audio` to `{"media_type":"audio/wav","data":"<base64>"}`. Use a PCM16 WAV of 1.5–12 seconds with RMS ≥ 0.005 after conversion to 16 kHz mono.
2. Wait for `session.updated`.
3. Stream **16 kHz mono PCM16** audio in 80 ms (1,280-sample) units via `input_audio_buffer.append` with contiguous `sglang.seq` starting at `0`.
4. Receive **48 kHz mono PCM16** speech in `response.output_audio.delta` and per-unit receipts in `sglang.unit.done`. Audio-only sessions receive transcripts in `response.output_audio_transcript.delta`. Sessions that request text receive `response.output_text.delta`.
5. End the stream with `sglang.input_audio.end`, wait for `sglang.input_audio.drained`, then close the session.

`sglang.unit.done` acknowledges the input route without waiting for speech synthesis. `sglang.input_audio.drained` waits for both routes to finish.

To talk to the server in a browser, launch the realtime playground:

```bash
python playground/realtime/app.py --api-base http://127.0.0.1:8080 --port 8090
```

## Common options

Pipeline settings can be set in YAML or overridden on the `sgl-omni serve` command line:

| Setting | Default | Usage |
| --- | --- | --- |
| `max_sessions` | `1` | Admission limit and KV capacity budget. Extra connections receive HTTP 503. |
| `ode_steps` | `10` | Flow-matching ODE steps for the dots.tts Talker (`1` to `50`). |
| `quantization` | `null` | Thinker quantization passed through to SGLang (`fp8`, `awq`, `gptq`, or `w4a16`). Set `quantization: fp8` on Hopper/H20 GPUs to reduce Thinker VRAM. |
| `default_voice` | `serena` | Default packaged voice when a session omits `voice` and `reference_audio`. |
| `default_mode` | `qa` | Default session mode: `qa` (voice Q&A) or `delegation` (tool calling and coding-agent delegation). |
| `default_prompt_language` | `en` | Selects `en` or `zh` for built-in prompts. On 9B this applies only to delegation without custom instructions. |
| `output_sample_rate_hz` | `48000` | Talker output sample rate. |
| `enable_cuda_graph` | `true` | Enables 1-token hybrid decode CUDA graphs on 9B, dense prefill CUDA graphs on 4B/1.7B, and batched DiT CUDA graphs in the streaming Talker, with fused eager execution for uncaptured shapes. |
| `stages.<stage>.gpu` | `0` | GPU placement. Keep `talker` and `vocoder` on the same GPU. |

All three sizes default to one session on a single GPU for the 80 ms realtime SLO. To admit more calls, set `max_sessions: 2` in YAML or pass `--max_sessions 2`. On two GPUs, set `gpu: 1` for both `talker` and `vocoder` under `stages` to run speech synthesis separately. Check the unit miss rate at the intended concurrency.

## Known limitations

- **Realtime-only endpoint.** AmphionLive supports `/v1/realtime` only; `/v1/chat/completions` and `/v1/audio/speech` are not supported.
- **Exported bundle layout.** The pipeline expects a verified export bundle containing `amphionlive.json`, `duplex_heads.safetensors` and `talker/` produced by `scripts/export_amphionlive.py`.
- **Session length and KV budget.** The Thinker allocates `max(16384, max_sessions * 4096)` KV positions by default. At 12.5 Hz, the default 16,384-position limit holds about 21 minutes of audio. Prompts, replayed or inserted tokens, and generated bursts also consume positions. Set `--thinker.engine.context_length` to increase the token limit per call and `--thinker.engine.max_total_tokens` to size the shared KV pool across concurrent sessions.
- **Long calls on 9B.** Pass `--window.sliding_window_mode basic` to keep the system prompt and recent complete frames. The window is off by default. When the next prompt would exceed `--window.window_high_tokens` (12,288), the Thinker drops the oldest complete frames toward `--window.window_low_tokens` (8,192), retaining at least the latest frame. Full attention loses direct access to dropped frames. The hybrid recurrent state continues across the cut. A tool output that cannot fit after reclamation is rejected.
- **Window capacity.** With the window on, the Thinker budgets the high watermark plus a full decode burst and three admission slots per session. Keep the default single-token pages and unchunked prefill. Lower the watermarks or `max_sessions` if the KV pool cannot hold that many tokens. Tool outputs must fit alongside the system prompt and a full decode burst so that the next frame can still run. A very small window can reject every tool output. The 4B and 1.7B checkpoints do not support this mode.
- **Vocoder tail.** At the end of a reply, the Talker releases the vocoder slot without flushing its tail to match the frame alignment of the AmphionLive reference decoder.
- **CUDA backend.** The SGLang-backed Thinker CUDA graphs and streaming dots.tts Talker target Linux with NVIDIA CUDA GPUs. For macOS with Apple Silicon, see [Apple Silicon](#apple-silicon).

## Validation and benchmark summary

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

See the [design note](../design/amphionlive_1_0.md) for the Full-Duplex-Bench accuracy results.

### 9B Talker DiT cache boundary

The 9B Talker caches DiT keys and values for up to `dit_patch_capacity` history patches per reply. The default is 128. Beyond the limit, each Euler step recomputes the history.

| History (patches) | 500 p50 (ms) | 128 p50 (ms) | 500 peak (GiB) | 128 peak (GiB) | 128 temporary (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | 27.055 | 27.058 | 33.3 | 10.311 | 0.023 |
| 127 | 27.043 | 27.055 | 33.3 | 10.311 | 0.023 |
| 128 | 27.233 | 27.244 | 33.3 | 10.311 | 0.023 |
| 129 | 27.215 | 135.818 | 33.3 | 10.353 | 43.185 |
| 160 | 27.581 | 134.641 | 33.3 | 10.369 | 58.359 |
| 200 | 28.146 | 173.737 | 33.3 | 10.377 | 66.203 |

Each cache size ran in a fresh process on one A800-SXM4-80GB with the same seeded inputs, BF16 weights, nine slots, one active slot, 501 patches of total capacity, 10 Euler steps and guidance scale 1.2. Each median covers 11 synchronized calls to `DotsTtsAcousticTail.sample_patches` after three warmups. Peak memory is the CUDA allocator peak during sampling. Temporary memory is the increase over the pre-step allocation. The 500-patch cache replayed a CUDA graph at every tested length. The 128-patch cache replayed it through 128 history patches.

## Apple Silicon

`amphionlive_server` from the native MLX runtime (`sglang_omni_mlx/native`) runs AmphionLive-1.0 (`9B` hybrid Qwen3.5 and `4B`/`1.7B` dense Qwen3) on an Apple Silicon Mac as one C++ process without PyTorch or Python. It reads the published `AmphionLive/AmphionLive-1.0-{9B,4B,1.7B}-MLX-4bit` bundles, exported bundles, or raw Hugging Face checkpoints directly, and serves the same `/v1/realtime` and `/v1/realtime/capabilities` protocol.

```bash
sglang_omni_mlx/native/scripts/build_runtime.sh ~/omni-runtime

hf download AmphionLive/AmphionLive-1.0-9B-MLX-4bit --local-dir models/amphionlive-9b-mlx4
hf download nvidia/nemotron-3.5-asr-streaming-0.6b --local-dir models/nemotron-3.5-asr
hf download mlx-community/silero-vad-v6 --local-dir models/silero-vad-v6
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts-0.6b

~/omni-runtime/bin/amphionlive_server \
  --model-path models/amphionlive-9b-mlx4 \
  --encoder-path models/nemotron-3.5-asr \
  --vad-path models/silero-vad-v6 \
  --talker-backend qwen3_tts \
  --talker-model-path models/qwen3-tts-0.6b \
  --speaker serena \
  --port 8080
```

The native server differs from the CUDA server in that:

- Speech synthesis is text-decoupled and skips `dots.tts`. `--talker-backend` selects `qwen3_tts` (reuses native `Qwen3-TTS-12Hz-0.6B-CustomVoice` on the same GPU with incremental token-per-frame dual-track streaming, fused projections, cached static speaker/language prefix KV, an O(1) stateful causal vocoder, and deadline-aware scheduling), `http` (streams PCM from an OpenAI-compatible `/v1/audio/speech` endpoint via `--http-tts-url`, `--http-tts-model`, and `--http-tts-key-file`), or `none` (transcripts and tool calls only).
- The Nemotron FastConformer encoder runs in float16 with 8-bit linear layers and precomputed steady-state relative position keys, and `DuplexHeads` uses an O(1) causal banded KV cache with 8-bit linear weights. Pass `--full-precision` to keep the encoder and heads in float32 without quantization.
- By default the Thinker enables fused projections, custom Metal decode kernels (`FusedQ4LmHeadArgmax`, fused GDN pre/post and attention prep), two-stage exact closed-slot 3-row control `lm_head` pruning, T=6 speculative header co-prefill, T=2 dual-frame closed-slot lookahead, and lossless structural XML verification during tool bursts.
- Clients that stream 20 ms PCM sub-blocks trigger Nemotron perception as soon as the 256-sample lookahead boundary arrives, hiding encoder compute behind the idle window before the 80 ms Thinker tick.
- Pass `--idle-pause 1` to pause the Thinker after ~3 s of silence while keeping Silero VAD and Nemotron perception warm for immediate wake-up on speech or tool results (cuts 9B silent-listening GPU+RAM power on M5 from 5.08 W to 0.83 W).
- Requests run one session at a time on unified memory.

Measured on an Apple M5 (10-core GPU, 32 GiB unified memory, macOS 26.5.1) with `amphionlive_probe` on four spoken-dialogue clips (`barge_in_en` 158 frames with 2 replies and 1 barge-in yield, `delegation_en` 72 frames with a `delegate` tool call, `qa_en` 69 frames, `qa_zh` 75 frames), comparing Standard MLX (`MACOSX_DEPLOYMENT_TARGET=15.0`) and Metal 4 NAX (`MACOSX_DEPLOYMENT_TARGET=26.2`, MLX 0.34.0):

| Model and mode | Mean (ms) | p50 (ms) | p99 (ms) | Max (ms) | Miss >80 ms | Prefill (ms) | Peak MLX memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B-MLX-4bit baseline (Std MLX 15.0, FP32 enc, uncached) | 59.32 | 69.19 | 95.85 | 122.36 | 3/163 (1.84%) | — | 7.29 GiB |
| 9B-MLX-4bit `barge_in_en` (Std MLX 15.0, 20 ms stream) | 30.15 | 40.86 | 54.15 | 58.15 | 0/158 (0.00%) | 144.8 | 5.57 GiB |
| 9B-MLX-4bit `barge_in_en` (Metal 4 NAX 26.2, 20 ms stream) | 29.43 | 40.91 | 50.81 | 54.00 | 0/158 (0.00%) | 51.5 | 5.63 GiB |
| 9B-MLX-4bit `qa_en` (Metal 4 NAX 26.2, 20 ms stream) | 25.25 | 39.51 | 46.08 | 49.38 | 0/69 (0.00%) | 50.7 | 5.63 GiB |
| 9B-MLX-4bit `delegation_en` (Metal 4 NAX 26.2, 20 ms stream) | 31.94 | 39.42 | 206.05 | 578.71 | 1/72 (tool burst) | 248.2 | 5.68 GiB |
| 9B-MLX-4bit + Qwen3-TTS-0.6B `barge_in_en` (80 ms paced, NAX) | 32.76 | 40.67 | 52.48 | 53.24 | 0/158 (0.00%) | 51.5 | 7.10 GiB |
| 1.7B-MLX-4bit `barge_in_en` (Metal 4 NAX 26.2, 20 ms stream) | 8.92 | 12.21 | 14.74 | 16.96 | 0/158 (0.00%) | 12.9 | 1.72 GiB |

Metal 4 NAX cuts `delegation_en` prompt prefill from 955.0 ms to 248.2 ms (3.85x) and `T=64` replay/tool-response prefill from 268.9 ms to 68.2 ms (3.94x) with exact output parity. With incremental dual-track streaming and the O(1) stateful causal vocoder, co-resident `Qwen3-TTS-0.6B` achieves 28–31 ms Talker TTFA from the first reply token on even-frame reply starts (`qa_zh` 28.2 ms, `barge_in_en` 29.7 ms, `delegation_en` 30.7 ms; 76–95 ms over live `/v1/realtime` WebSockets) while keeping 0% Thinker misses on `qa_en`, `qa_zh`, and `barge_in_en`.

## Citation

```bibtex
@misc{li2026amphionliveopensourcefullduplexvoice,
  title = {AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent},
  author = {Jiaqi Li and Yutong Bian and Yanglin Zhang and Zihao Wang and Wancheng Niu
            and Luoyuan Zhang and Junjie Ma and Yingda Shen and Yuxiang Wang and Zhizheng Wu},
  year = {2026},
  eprint = {2612.13684},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2612.13684}
}
```
