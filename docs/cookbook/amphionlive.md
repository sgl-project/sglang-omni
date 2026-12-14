# AmphionLive-1.0

[AmphionLive-1.0](https://github.com/AmphionTeam/AmphionLive) ([technical report](https://arxiv.org/abs/2612.13684)) is an open-source native full-duplex voice interaction model family from [AmphionTeam](https://huggingface.co/AmphionLive). Every **80 ms** (12.5 Hz, 1,280 samples at 16 kHz), the model listens continuously while speaking, decides when to speak or yield on user barge-in, calls tools or delegates tasks, and synthesizes 48 kHz streaming speech.

SGLang-Omni serves AmphionLive-1.0 as a self-contained three-stage streaming pipeline (`Perception -> Thinker -> Talker`) over `/v1/realtime`.

```text
16 kHz PCM16 (80 ms frames)
  -> Perception (streaming cache-aware Nemotron FastConformer)
  -> Thinker (SGLang Qwen3.5 Hybrid 9B or Qwen3 Dense 4B / 1.7B + batched fusion and yield head)
  -> Talker (native Dots.TTS streaming LLM + 10-step DiT ODE + cached 48 kHz vocoder)
  -> 48 kHz PCM16 + full-duplex control events (/v1/realtime)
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

Assemble and verify a serving bundle directly from the published Hugging Face repositories (`AmphionLive/AmphionLive-1.0-{9B,9B-FP8,4B,1.7B}`, `AmphionLive/AmphionLive-1.0-Talker`, and `nvidia/nemotron-3.5-asr-streaming-0.6b`). The script accepts either Hugging Face repo IDs (downloaded automatically via `huggingface_hub`) or local directories, bundles the default v5.1 frontend contract, merges `heads.safetensors` + `audio_proj.safetensors` into `duplex_heads.safetensors`, and runs `--verify` automatically:

```bash
python scripts/export_amphionlive.py \
  --thinker AmphionLive/AmphionLive-1.0-9B \
  --output /path/to/exported-amphionlive-9b

# Optional: include the five packaged reference voices from AmphionTeam/AmphionLive
#   --voices-dir /path/to/AmphionLive/model_serving/voices
# Optional: re-verify an existing bundle directory
python scripts/export_amphionlive.py \
  --verify \
  --output /path/to/exported-amphionlive-9b
```

Choose an empty or new output directory. By default the exporter uses absolute symlinks to the source assets. Add `--copy-assets` to make the bundle portable.

For prequantized FP8 serving on 24 GB GPUs, pass `--thinker AmphionLive/AmphionLive-1.0-9B-FP8` and set `quantization: fp8` in the launch config.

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
4. Receive **48 kHz mono PCM16** speech in `response.output_audio.delta`, text in `response.output_text.delta`, and per-unit receipts in `sglang.unit.done`.
5. End the stream with `sglang.input_audio.end`, wait for `sglang.input_audio.drained`, then close the session.

With a one-frame speech delay, Thinker can acknowledge a listening unit and decode the reply header before processing the next unit. The next unit carries `response.created` and the first text delta. Talker counts the elapsed frame toward the speech delay.

To talk to the server in a browser, launch the realtime playground:

```bash
python playground/realtime/app.py --api-base http://127.0.0.1:8080 --port 8090
```

## Common options

Pipeline settings can be set in YAML or overridden on the `sgl-omni serve` command line:

| Setting | Default | Usage |
| --- | --- | --- |
| `max_sessions` | `1` | Admission limit and KV capacity budget. Extra connections receive HTTP 503. |
| `ode_steps` | `10` | Flow-matching ODE steps for the native Dots.TTS DiT stage (`1` to `50`). `10` is recommended to preserve UTMOS quality. |
| `quantization` | `null` | Thinker quantization passed through to SGLang (`fp8`, `awq`, `gptq`, or `w4a16`). Set `quantization: fp8` on Hopper/H20 GPUs to reduce Thinker VRAM. |
| `default_voice` | `serena` | Default packaged voice when a session omits `voice` and `reference_audio`. |
| `default_mode` | `qa` | Default session mode: `qa` (voice Q&A) or `delegation` (tool calling and coding-agent delegation). |
| `default_prompt_language` | `en` | Default system prompt language (`en` or `zh`). |
| `output_sample_rate_hz` | `48000` | Talker output sample rate. |
| `enable_cuda_graph` | `true` | Enables 1-token hybrid decode CUDA graphs on 9B, dense prefill CUDA graphs on 4B/1.7B, and batched DiT CUDA graphs in the streaming Talker, with fused eager execution for uncaptured shapes. |
| `stages.<stage>.gpu` | `0` | Per-stage GPU placement; set `stages.talker.gpu: 1` to split Talker onto a dedicated GPU. |

All three sizes default to one session on a single GPU for the 80 ms realtime SLO. To admit more calls, set `max_sessions: 2` in YAML or pass `--max_sessions 2`. On two GPUs, set `stages.talker.gpu: 1` in YAML to run Talker separately. Check the unit miss rate at the intended concurrency.

## Known limitations

- **Realtime-only endpoint.** `sgl-omni serve --enable-realtime` exposes `/v1/realtime` only; `/v1/chat/completions` and `/v1/audio/speech` are not supported.
- **Exported bundle layout.** The pipeline expects a verified export bundle containing `amphionlive.json` and `duplex_heads.safetensors` produced by `scripts/export_amphionlive.py`.
- **Session length and KV budget.** The Thinker allocates `max(16384, max_sessions * 4096)` KV positions by default. At `max_sessions=1`, 16,384 tokens hold up to 21.8 minutes of audio alone at 12.5 Hz. Prompts, replayed or inserted tokens, and generated bursts also consume positions. Increase `--thinker.engine.max_total_tokens` for longer full-occupancy calls.
- **Vocoder tail.** At the end of a reply, the Talker releases the vocoder slot without flushing its tail to match the frame alignment of the AmphionLive reference decoder.
- **CUDA backend.** The SGLang-backed Thinker CUDA graphs and streaming Dots.TTS Talker target Linux with NVIDIA CUDA GPUs.

## Validation and benchmark summary

On one NVIDIA A800-80GB, 9B met all 80 ms realtime SLOs at **N=1**. Full-Duplex-Bench v1.5 replay recorded 35 late units out of 5,176 (0.68% unit miss rate, target ≤1%) in 32 sequential sessions, with no session failures, admission denials, in-session rejections or input pacing violations. `max_sessions` sets the admission and KV capacity limits.

The table uses `ode_steps=10` and CUDA graphs on one NVIDIA A100-80GB, except for the reported 9B peak VRAM on the A800. A separate A800 smoke test with the `user_interruption/3` clean and overlap sessions peaked at 42.84 GiB (43,869 MiB sampled every 250 ms). See `docs/design/amphionlive_1_0.md` for per-subset Full-Duplex-Bench v1.0 and v1.5 parity tables.

| Model | `first_audio` p50 (N=1) | `frame_ms` p50 (N=1) | `audio_rtf` p50 (N=1) | `frame_ms` p50 (N=2) | `c200` (N=2) | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AmphionLive-1.0-9B` (Hybrid CG) | 529 ms | 43.5 ms | 0.840 | 55.2 ms | 100% | ~43.7 GiB (A800) |
| `AmphionLive-1.0-4B` (Prefill CG) | 551 ms | 45.5 ms | 0.838 | 56.1 ms | 100% | 46.2 GiB |
| `AmphionLive-1.0-1.7B` (Prefill CG) | 548 ms | 42.1 ms | 0.839 | 54.5 ms | 100% | 39.9 GiB |

On Full-Duplex-Bench v1.5 wall-clock replay (`498 / 498` sessions per model, `N=2`, 0 errors), 9B achieves `frame_ms` p50 `71.4 ms`, `first_audio` p50 `600.3 ms`, `c200` `97.4%`, and UTMOS `4.261` (mean) / `4.347` (median).

### 9B Talker DiT cache boundary

The Talker defaults to `dit_patch_capacity=128`, caching DiT keys and values for 128 history patches. With 129 or more patches already in the history, each Euler step recomputes the full history. At 200 patches, sampling with the reduced cache needed 66.2 MiB of temporary memory above the pre-step allocation.

| History (patches) | Full KV (ms) | 128-patch KV (ms) | Full KV peak (GiB) | 128-patch KV peak (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| 120 | 45.78 | 45.83 | 40.744 | 12.915 |
| 127 | 45.77 | 45.83 | 40.744 | 12.915 |
| 128 | 45.77 | 45.83 | 40.744 | 12.915 |
| 129 | 45.77 | 139.76 | 40.744 | 12.957 |
| 160 | 131.61 | 138.19 | 40.745 | 12.971 |
| 200 | 129.86 | 173.58 | 40.745 | 12.979 |

Each configuration ran in a fresh process on the same A800 with BF16 Talker weights from the 9B bundle, nine slots, one active slot, 501 patches of total capacity, 10 Euler steps and guidance scale 1.2. The inputs were identical seeded synthetic histories, hidden rows and noise. Latency is the median of 11 synchronized `DotsTtsAcousticTail.sample_patches` calls after three warmups per length. Peak memory is `torch.cuda.max_memory_allocated()` during sampling, including weights, pools and temporaries. These measurements exclude the language model, vocoder and other serving stages. Full KV replayed a CUDA graph through 129 history patches and used eager cached attention at 160 and 200.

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
