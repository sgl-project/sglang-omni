# YuE2

[YuE2](https://huggingface.co/m-a-p/YuE2-3B) generates 48 kHz stereo music from lyrics and a style description. Its shared transformer predicts an ABC score and semantic tokens autoregressively, then generates acoustic latents with flow matching. A separate FP32 VAE decodes the audio.

The YuE2 and YuE2-Vae weights are CC BY-NC 4.0; commercial use is not permitted.

## Start the server

Install SGLang-Omni for your hardware first. Each guide installs a different PyTorch build, so follow only one:

- **NVIDIA GPU:** [Installation](../get_started/installation.md), then [NVIDIA CUDA](#nvidia-cuda) below.
- **Intel GPU:** [Intel XPU installation](../other_platforms/installation_xpu.md), then the [XPU recipe](../other_platforms/installation_xpu.md#yue2-text-to-music-single-xpu).
- **Intel Xeon CPU:** [Intel CPU installation](../other_platforms/installation_cpu.md), then [Intel Xeon CPU](#intel-xeon-cpu) below.

### NVIDIA CUDA

Start one CUDA worker:

```bash
CUDA_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path m-a-p/YuE2-3B \
  --port 8000
```

### Intel Xeon CPU

Check these settings before you launch:

- **Preload:** a manual install needs the [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload).
- **Platform:** unset `SGLANG_PLATFORM` and `SGLANG_OMNI_PLATFORM_SPEC` if they select an accelerator.
- **Plugins:** if accelerator platform plugins are installed, set `SGLANG_PLUGINS` to a nonempty allowlist that excludes them. You can also use a Python environment without them.
- **AR dtype:** keep the default BF16. On CPUs with AMX, startup rejects `float32`. On CPUs without AMX, `float32` also needs `prefill_attention_backend` and `decode_attention_backend` left unset. Selecting `intel_amx` for either one can fail on the first request.
- **CUDA-only options:** leave `fused_kernels` off. Startup rejects it on CPU.

Start the CPU server:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path m-a-p/YuE2-3B \
  --port 8000
```

Full songs were validated with BF16 on an AMX-capable Xeon, using 64 cores per stage. Full songs at the default NUMA placement and CPUs without AMX have not been tested.

The first song with score planning after startup can differ from later songs generated with the same seed.

### Check readiness

Run `curl -fS http://localhost:8000/health` in another terminal and wait until it returns HTTP 200.

### Stages and placement

The pipeline runs two stages in separate processes:

- **AR stage:** runs the BF16 transformer on the SGLang engine with continuous batching and a paged KV cache. It generates the ABC score and then the semantic tokens. Decode graphs are enabled by default on accelerators that support them.
- **Acoustic stage:** loads the BF16 transformer and the FP32 decoder to run flow matching and VAE decoding.

On GPU, both stages use GPU 0 by default; `--yue2_acoustic.gpu 1` moves the acoustic stage to GPU 1. On CPU, Omni assigns a NUMA node to each stage by default, and the same flag requests node 1. A matching `SGLANG_OMNI_CPU_NUMA_MAP` entry overrides the flag. An explicit CPU list in `SGLANG_CPU_OMP_THREADS_BIND` overrides both. See [NUMA placement](../other_platforms/installation_cpu.md#numa) for details.

When each stage has one replica and both use the same CUDA GPU, the acoustic stage shares the AR weights by default, saving about 3.3 GiB. Set `--yue2_acoustic.factory.share_ar_weights false` to load a separate copy. On CPU, the acoustic stage always loads its own copy.

### Concurrency and KV cache

`--yue2_ar.factory.max_concurrency` sets how many rows decode together (default 16). A request with classifier-free guidance uses two rows.

For the default checkpoint, the KV cache is capped at 65,536 tokens. Available memory can reduce the actual capacity; see [KV cache memory](../other_platforms/installation_cpu.md#kv-cache-memory) for CPU sizing. Requests wait for space, and a request too large for the pool is rejected. Change the token cap with `--yue2_ar.engine.max_total_tokens`, or size the pool in bytes with `--yue2_ar.engine.kv_cache_bytes`.

### Checkpoints

Both the transformer and decoder accept local checkpoint directories or Hugging Face model identifiers. The default decoder is `m-a-p/YuE2-Vae`. Select the benchmark decoder with `--yue2_acoustic.factory.vae_path m-a-p/YuE2-Vae-legacy`. Checkpoint identifiers can pin a revision with `repository@revision`.

## Generate a song

```bash
curl http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "m-a-p/YuE2-3B",
    "input": "[Verse]\nMorning light is shining through\nEvery road leads back to you",
    "instructions": "Gentle acoustic pop, warm female vocals, piano and guitar",
    "seed": 42,
    "max_new_tokens": 9000,
    "response_format": "wav"
  }' \
  --output song.wav
```

`input` is plain lyrics and `instructions` is the required musical style; an empty string leaves the style tag empty. `seed` controls each generation phase independently. `max_new_tokens` limits semantic audio tokens, excluding the ABC planning phase; it is a token budget, not a requested audio duration. The semantic sampling fields `temperature`, `top_p`, `top_k` and `repetition_penalty` are supported.

The response's `X-Finish-Reason` is `length` if either planning or semantic generation reaches its token budget; it is `stop` when both phases finish normally. Increasing the semantic budget cannot repair a truncated ABC plan: adjust `abc_max_tokens` for that phase. Requests that exceed the model context fail instead of silently shortening their budgets.

## Control the score and acoustic solver

Model-specific settings use the existing `stage_params` field:

```json
{
  "input": "[Verse]\nMorning light is shining through",
  "instructions": "Acoustic folk, gentle vocals",
  "seed": 42,
  "stage_params": {
    "synthesis": {
      "cot": "melody",
      "abc": "X:1\nT:Morning\nM:4/4\nL:1/4\nK:C\nC D E F | G A B c |",
      "ode_steps": 32
    }
  }
}
```

| Setting | Meaning |
| --- | --- |
| `cot` | `full` plans melody and chords; `melody` plans melody; `off` skips score planning. Default: `full`. |
| `abc` | An optional supplied score, used without generating a new one. Requires `full` or `melody`. |
| `abc_max_tokens` | Planning budget. Default: 4096. |
| `cfg_scale` | Semantic classifier-free guidance. Defaults to 1.0 for score modes and 1.01 for `off`, matching the model's generation protocol. |
| `ode_steps` | Midpoint flow-matching steps, at most 200. Default: 32. |

Voice selection, reference-audio conditioning, speed changes and streaming output are unsupported. Cancellation is checked between AR tokens, acoustic solver evaluations and VAE tiles; an already submitted device operation finishes before cancellation takes effect.

## Optional acceleration

AR decoding uses continuous batching and, on accelerators, one-step lookahead. With lookahead, the next decode step launches before the host reads the current step's tokens; on CPU, each step finishes before the next one starts. Decode graphs are enabled by default on accelerators that support them; the CPU recipe runs without graphs. Requests with classifier-free guidance decode as a pair of rows (conditioned and unconditioned) that stay together in each batch. Each request keeps its own seed, sampling parameters, token budgets and cancellation state.

On NVIDIA CUDA devices, enable the acoustic stage's fused kernels with:

```bash
sgl-omni serve --model-path m-a-p/YuE2-3B \
  --yue2_acoustic.factory.fused_kernels true
```

`fused_kernels` uses `sgl_kernel` for RMS normalization, residual addition with normalization, Q/K normalization with RoPE, and SiLU activation with gating, and also fuses the QKV and gate/up projections (`fuse_projections` enables only the projection fusion). Fused kernels change BF16 rounding and acoustic latents.

## Limitations

The official YuE2 implementation offers additional [optional execution modes](https://github.com/multimodal-art-projection/YuE/blob/1116bea76032bee5668e5f097294d082fa0b84f0/docs/hardware.md) that are not currently supported by this Omni integration:

- Experimental AR FP8 quantization.
- Low-VRAM weight offloading.
- AR decoding with torch.compile.

## Validation

Run the CPU regression suite with:

```bash
pytest tests/unit_test/yue2 -q
```

Run the real-checkpoint smoke tests on one CUDA GPU with:

```bash
YUE2_MODEL_PATH=m-a-p/YuE2-3B pytest tests/test_model/test_yue2.py -q
```

On an Intel Xeon CPU, first install the test dependencies, which the CPU installation does not include. Then run the CPU unit tests and the real-checkpoint serving tests:

```bash
uv pip install "pytest>=7.0.0" "pytest-asyncio>=0.21.0" jiwer
SGLANG_USE_CPU_ENGINE=1 pytest tests/unit_test/cpu/test_yue2.py -q
SGLANG_USE_CPU_ENGINE=1 YUE2_MODEL_PATH=m-a-p/YuE2-3B pytest tests/test_model/test_yue2.py -q
```

The CPU unit tests build small local checkpoints to check server startup and audio generation without downloading model weights. The real-checkpoint serving tests cover score modes, external ABC, classifier-free guidance, concurrent requests, invalid requests, client disconnection, and seeded reproducibility. They do not measure song quality. Only the real-checkpoint suite requires `YUE2_MODEL_PATH`; it and `YUE2_VAE_PATH` accept local directories or revision-pinned identifiers.

Quality comparisons must use the same transformer revision, VAE revision, prompts, seeds and generation settings. The official [WildSongBench protocol](https://huggingface.co/datasets/m-a-p/WildSongBench) uses `YuE2-Vae-legacy`; scores from the standard decoder are not directly comparable to that baseline. Keep truncated outputs in evaluation and report them separately.
