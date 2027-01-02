# dots.tts

[dots.tts](https://huggingface.co/dots-studio/dots.tts-mf) is a text-to-speech model from rednote-hilab. It outputs 48 kHz speech and clones a speaker from a short reference clip plus its transcript.

dots.tts is a continuous-latent model, not a codec model. The backbone emits no audio tokens. Each AR step gives a hidden state; a DiT uses it to sample one latent patch (4 frames × 128 dims); a semantic encoder turns the patch back into the next backbone input; an AudioVAE decodes latents to waveform. No codebook, no token sampler. So `temperature` and `top_k` do nothing here — use the solver knobs (`num_steps`, `guidance_scale`) instead.

| Component | Spec |
|---|---|
| Backbone | Qwen2 1.5B decoder (28 L, hidden=1536, GQA 12/2) |
| Acoustic tail | DiT (18 L, hidden=1024, 16 heads) + VAE semantic encoder |
| Latent patch | 4 frames × 128 dims (one patch ≈ 160 ms of audio) |
| Context length | 2,048 tokens |
| Sample rate | 48 kHz |
| Solver | MeanFlow + Euler, engine-wide `num_steps=4` (SOAR: flow matching + CFG, `num_steps=10`) |

## Supported checkpoints

| Checkpoint | Status |
|---|---|
| [`dots-studio/dots.tts-mf`](https://huggingface.co/dots-studio/dots.tts-mf) | MeanFlow. Continuous batching, `num_steps=4`. `examples/configs/dots_tts.yaml` |
| [`dots-studio/dots.tts-soar`](https://huggingface.co/dots-studio/dots.tts-soar) | Flow matching with classifier-free guidance (CFG). Supports continuous batching, `num_steps=10`. `examples/configs/dots_tts_soar.yaml` |
| [`dots-studio/dots.tts-base`](https://huggingface.co/dots-studio/dots.tts-base) | Flow matching, same as SOAR. Serve it with `examples/configs/dots_tts_soar.yaml` and `--model-path dots-studio/dots.tts-base` |

For Intel GPUs, follow the [dots.tts XPU recipe](../other_platforms/installation_xpu.md#dotstts-text-to-speech-single-xpu).

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md), then download and launch the server:

```bash
hf download dots-studio/dots.tts-mf --revision c28105adc8228143392b4e346994ff613ee48a06

sgl-omni serve \
  --config examples/configs/dots_tts.yaml \
  --allowed-local-media-path docs/_static/audio \
  --port 8000
```

`examples/configs/dots_tts.yaml` pins the checkpoint to the snapshot it was
validated against, so the launch above takes `model_path` from the config.
`--model-path` overrides that pin, pass it only to serve a different checkpoint
or revision.

To serve SOAR instead, swap both the checkpoint and the config:

```bash
hf download dots-studio/dots.tts-soar

sgl-omni serve \
  --model-path dots-studio/dots.tts-soar \
  --config examples/configs/dots_tts_soar.yaml \
  --allowed-local-media-path docs/_static/audio \
  --port 8000
```

Flow matching checkpoints require an explicit `num_steps`. SOAR supports continuous batching with classifier-free guidance; its config sets `num_steps: 10` and `max_running_requests: 8`. Each request can set its own `guidance_scale`.

For continuous batching, set `cuda_graph_max_bs` to at least `max_running_requests` when backbone CUDA graphs are enabled. The SOAR config sets both to 8; for example:

```bash
sgl-omni serve \
  --config examples/configs/dots_tts_soar.yaml \
  --latent_engine.engine.max_running_requests 8 \
  --latent_engine.engine.cuda_graph_max_bs 8 \
  --allowed-local-media-path docs/_static/audio \
  --port 8000
```

For eager backbone decode, replace `--latent_engine.engine.cuda_graph_max_bs 8` with `--latent_engine.engine.disable_cuda_graph true`. The request examples below work on either checkpoint. Change only the `model` field.

`examples/configs/dots_tts.yaml` is the canonical MeanFlow deployment. It is already tuned; compiled acoustic tail and vocoder (`optimize: true`, on by default); continuous batching at `max_running_requests=16`; and the backbone decode CUDA graph. `--model-path` alone keeps the compiled tail and batching but leaves backbone decode eager, which is slower per request (see [Performance](#performance)). Use the config file.

On CUDA, breakable prefill CUDA graphs are enabled by default when CUDA graphs are on. To disable prefill graph capture, pass `--latent_engine.engine.cuda_graph_backend_prefill disabled`.

If startup fails with `dots.tts acoustic-tail admission failed at startup`, the GPU cannot hold `max_running_requests × max_generate_length` full-length acoustic pools — lower those knobs yourself. The engine never silently shrinks them.

The examples below read local clips from `docs/_static/audio`. To fetch reference audio over HTTP instead, allow the domains you need, e.g. `--allowed-media-domain huggingface.co`.

## Memory and capacity

Continuous batching eagerly allocates acoustic-tail state for every slot at the full generate length:

```text
patch_capacity = max_generate_length + 1
dit_cache_tokens = patch_capacity × (hidden_patch_size + latent_patch_size)   # MF: ×5
```

Flow matching stores two DiT branches per request (conditional and unconditional); both share one semantic-encoder slot. The startup estimate includes DiT KV (per NFE), semantic-encoder KV, scratch K/V, masks, window, and AdaLN mods. On CUDA and XPU, startup logs the estimated breakdown and free memory, then refuses to allocate when free VRAM is below the estimate plus a 15% headroom for graphs and workspace.

The CUDA tail captures power-of-two batch sizes up to the slot count and includes the full slot count. It reserves one extra full-length slot only when CUDA graph capture is enabled and some batch sizes need padding. Replay uses the smallest captured batch and context buckets that fit the live rows. For example, with eight slots, batches of three and five replay at four and eight rows. Padding rows use the extra slot and their outputs are discarded. A full batch in slot order uses direct KV views. Shapes beyond the captured buckets run eagerly.

`mem_fraction_static` (default `0.20` in `examples/configs/dots_tts.yaml`) only budgets the **SGLang backbone** KV cache. Acoustic-tail pools are separate and are **not** covered by that fraction.

| Knob | Effect on pool size |
|---|---|
| `max_running_requests` | Number of request slots, plus one slot if CUDA graphs need padding |
| `max_generate_length` | `patch_capacity` (and therefore DiT / encoder sequence length) |
| `num_steps` | DiT KV is replicated per NFE step |

The MeanFlow config defaults to `16 × 500`. The SOAR config defaults to `8 × 500` and its acoustic pools require 28.35 GiB on SM80+ CUDA with cached attention or 35.38 GiB on the fallback backend, plus 15% admission headroom for graphs and workspace. On tighter cards, lower `max_running_requests` and/or `max_generate_length` explicitly rather than hoping for automatic downsizing. A live request that needs a free slot when all are busy fails with `dots.tts acoustic tail admission failed: ran out of slots` — lower client concurrency or raise `max_running_requests` (if memory allows).

Incremental / bucketed tail-KV allocation is not implemented yet; capacity is still the eager full-length pool.

## Ascend NPU

Use `examples/configs/dots_tts_npu.yaml` with the pinned MeanFlow checkpoint and dots_tts 0.2.1. Follow the [NPU installation guide](../other_platforms/installation_npu.md) for runtime requirements. SOAR and base checkpoints have not been validated on NPU.

### Install model dependencies

Set up the Ascend runtime first, then install the model dependency in the same Python environment you will use to run the server. The command pins Torch and Torchaudio to their installed versions while allowing pip to resolve the remaining dependencies.

If a Pynini wheel is unavailable for your platform, install the OpenFst development libraries and a C++ toolchain before running pip.

```bash
python -m pip install "dots.tts==0.2.1" -c <(
  python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchaudio==" + version("torchaudio"))'
)
```

### Start the server

After the installation succeeds, select the visible NPU and start the service.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
sgl-omni serve \
  --config examples/configs/dots_tts_npu.yaml \
  --allowed-local-media-path docs/_static/audio \
  --port 8000
```

The NPU config uses 16 request slots, four solver steps, and a maximum of 500 generated patches. It sets `npu_decoder_precision: float16` for the AudioVAE decoder; set it to `float32` to use FP32 instead.

The reference worker sets `npu_conv_allow_hf32: false` for NPU convolution HF32. This setting is process-wide; keep the reference worker separate from the vocoder when changing it.

## Intel CPU

Follow the [Intel CPU installation guide](../other_platforms/installation_cpu.md), then install `dots.tts==0.2.1` while keeping the CPU PyTorch wheels pinned:

```bash
uv pip install "dots.tts==0.2.1" \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  -c <(python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchaudio==" + version("torchaudio"))')
```

Run the server from the SGLang-Omni checkout. With the CPU engine enabled, all four stages run on CPU with graph capture disabled.

```bash
# MeanFlow (dots-studio/dots.tts-mf)
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --config examples/configs/dots_tts.yaml \
  --allowed-local-media-path docs/_static/audio \
  --port 8000

# Flow matching (dots-studio/dots.tts-soar or dots-studio/dots.tts-base)
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path dots-studio/dots.tts-soar \
  --config examples/configs/dots_tts_soar.yaml \
  --allowed-local-media-path docs/_static/audio \
  --port 8000
```

Replace `--model-path dots-studio/dots.tts-soar` with `--model-path dots-studio/dots.tts-base` to serve the base checkpoint.

## Synthesizing Speech

The speech endpoint requires exactly one reference clip and its transcript. Supply them in `references` or with `ref_audio` and `ref_text`.

### Voice Cloning

The reference transcript matters. It is prefixed to your input text so the model can align prompt audio with prompt text. A wrong transcript hurts cloning quality.

1. Use curl:

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dots-studio/dots.tts-mf",
    "input": "Have a nice day and enjoy south california sunshine.",
    "references": [{
      "audio_path": "docs/_static/audio/male-voice.wav",
      "text": "Hey, Adam here. Let'\''s create something that feels real, sounds human, and connects every time."
    }],
    "seed": 42
  }' \
  --output output.wav
```

2. Use Python

```python
import requests

resp = requests.post(
    "http://localhost:8000/v1/audio/speech",
    json={
        "model": "dots-studio/dots.tts-mf",
        "input": "Have a nice day and enjoy south california sunshine.",
        "references": [{
            "audio_path": "docs/_static/audio/male-voice.wav",
            "text": "Hey, Adam here. Let's create something that feels real, sounds human, and connects every time.",
        }],
        "seed": 42,
    },
)
resp.raise_for_status()
with open("output.wav", "wb") as f:
    f.write(resp.content)
```

`ref_audio` / `ref_text` are accepted as a shorthand for `references[0].audio_path` / `references[0].text`.

### Streaming

Streaming lets you play audio while generation is still running, which cuts time-to-first-audio. dots.tts streams raw 48 kHz PCM: the AudioVAE decoder emits a waveform chunk every few latent patches instead of waiting for the whole utterance.

Set `"stream": true` and `"response_format": "pcm"`:

```bash
curl -N -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dots-studio/dots.tts-mf",
    "input": "Get the trust fund to the bank early.",
    "references": [{
      "audio_path": "docs/_static/audio/female-voice.wav",
      "text": "By repeating what students say, teachers can demonstrate that they are listening. By extending what students say."
    }],
    "stream": true,
    "response_format": "pcm",
    "seed": 42
  }' \
  --output output.pcm
```

The `-N` flag disables curl's output buffering so chunks are written as they arrive. The response is 16-bit mono PCM at 48 kHz with no in-band JSON framing; convert it with:

```bash
ffmpeg -f s16le -ar 48000 -ac 1 -i output.pcm output.wav
```

### Request parameters

Top-level fields:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | string | served model | Served dots.tts model identifier |
| `input` | string | (required) | Text to synthesize |
| `references` | list | required unless using shorthand | Exactly one reference with `audio_path` (local path, file URL, data URL, or HTTP URL) and `text` (transcript) |
| `ref_audio` / `ref_text` | string | `null` | Shorthand for `references[0].audio_path` / `references[0].text` |
| `response_format` | string | `"wav"` | Output audio format (`wav`, `mp3`, `flac`, `opus`, `aac`, `pcm`) |
| `stream` | bool | `false` | Enable raw PCM streaming |
| `seed` | int | `null` | Seed for the flow sampler. Fixes the output for a given request |
| `language` | string | `null` | Language tag for the prompt text; `auto` or `auto_detect` detects it from the input |
| `instructions` | string | `null` | Style instructions; switches the prompt template to `instruction_tts` |

Solver knobs go under `stage_params.latent_engine`. They are **not** top-level fields:
`CreateSpeechRequest` drops unknown top-level keys, so sending `num_steps` next to
`input` changes nothing and reports no error.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `speaker_scale` | float | `1.5` | Scales the speaker x-vector before conditioning. Higher values push harder toward the reference timbre |
| `guidance_scale` | float | `1.2` | Classifier-free guidance strength for the flow sampler |
| `eos_threshold` | float | `0.8` | Probability above which the EOS head ends generation. Lower values cut utterances earlier |
| `num_steps` | int | `4` (MF), `10` (SOAR) | Flow solver steps. Continuous batching fixes this engine-wide for both solvers. Single-request serving accepts a per-request value |
| `ode_method` | string | `"euler"` | Flow solver. Continuous batching accepts only `euler` |
| `max_generate_length` | int | `500` | Cap on generated latent patches (≈ 160 ms each), bounded by the engine's `max_generate_length` |
| `normalize_text` | bool | `false` | Run the upstream text normalizer (numbers, symbols) before tokenizing |

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dots-studio/dots.tts-mf",
    "input": "Have a nice day and enjoy south california sunshine.",
    "references": [{
      "audio_path": "docs/_static/audio/male-voice.wav",
      "text": "Hey, Adam here. Let'\''s create something that feels real, sounds human, and connects every time."
    }],
    "seed": 42,
    "stage_params": {"latent_engine": {"speaker_scale": 2.0, "eos_threshold": 0.6}}
  }' \
  --output output.wav
```

A rejected solver value comes back as HTTP 500 with the engine's message, for example `dots.tts num_steps is fixed for continuous batching`. It is a validation failure, not a server fault.

`temperature`, `top_p`, and `top_k` do not apply. The backbone token logits are unused; the acoustic tail is a deterministic flow solve once the seed is fixed.

### Performance

Seed-TTS EN benchmark at main commit `2b45073c`, seed 42, with 10 warmup requests. Throughput and latency were measured on **1x H100**. The server used `examples/configs/dots_tts.yaml`, which enables the optimized acoustic tail, vocoder, and backbone CUDA Graph. Every row uses all 1,088 samples.

| Concurrency | Throughput (req/s) | Mean latency | RTF (per-req) | audio_s/s | WER |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.935 | 1.070 s | 0.275 | 3.726 | 1.241% |
| 2 | 1.556 | 1.286 s | 0.314 | 6.493 | 1.256% |
| 4 | 2.493 | 1.603 s | 0.390 | 10.407 | 1.264% |
| 8 | 3.875 | 2.062 s | 0.502 | 16.173 | 1.323% |
| 16 | 4.760 | 3.344 s | 0.812 | 19.859 | 1.348% |
| 32 | 4.988 | 6.344 s | 1.596 | 20.818 | 1.331% |

All requests completed successfully.

- **Concurrency** — Maximum number of in-flight client requests (`--concurrency`).
- **Throughput (req/s)** — Completed requests divided by total benchmark wall-clock time.
- **Mean latency** — Average end-to-end time per request (send to full response received).
- **RTF (per-req)** — Average ratio of processing time to generated audio duration per request. `<1` is faster than real time.
- **audio_s/s** — Total seconds of audio produced divided by total benchmark wall-clock time.
- **WER** — Corpus word error rate of the generated speech, transcribed with `Qwen/Qwen3-ASR-1.7B`.

To reproduce, start the server as in [Prerequisites](#prerequisites) and run the benchmark against it:

```bash
python -m benchmarks run tts/seedtts-en \
  --model dots-studio/dots.tts-mf \
  --ref-format references \
  --concurrency 16 --max-samples 1088 --warmup 10 --seed 42 \
  --output-dir results/dots-seedtts-en-c16

python -m benchmarks score results/dots-seedtts-en-c16 --metrics wer
```
