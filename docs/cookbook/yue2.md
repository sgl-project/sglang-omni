# YuE2

[YuE2](https://huggingface.co/m-a-p/YuE2-3B) generates 48 kHz stereo music from lyrics and a style description. Its shared transformer predicts an ABC score and semantic tokens autoregressively, then generates acoustic latents with flow matching. A separate FP32 VAE decodes the audio.

The YuE2 and YuE2-Vae weights are CC BY-NC 4.0; commercial use is not permitted.

## Start the server

Install SGLang-Omni following [Installation](../get_started/installation.md). For Intel GPUs, follow the [YuE2 XPU recipe](../other_platforms/installation_xpu.md#yue2-text-to-music-single-xpu); for Intel Xeon CPUs, see [Intel CPU](#intel-cpu).

Start one CUDA worker:

```bash
CUDA_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path m-a-p/YuE2-3B \
  --port 8000
```

The pipeline has two stages, both on GPU 0 by default; `--yue2_acoustic.gpu 1` moves the acoustic stage to a second GPU. The AR stage runs the BF16 transformer on the SGLang engine with continuous batching, paged KV cache and CUDA graphs; it generates the ABC score and then the semantic tokens. The acoustic stage loads the BF16 transformer and FP32 decoder to run flow matching and VAE decoding. On one GPU it reads the transformer's AR weights from the AR stage's memory instead of loading a second copy, which saves about 3.3 GiB; `--yue2_acoustic.factory.share_ar_weights false` makes it load its own. `--yue2_ar.factory.max_concurrency` sets how many rows decode together (default 16); a request with classifier-free guidance uses two rows. The KV cache holds 65,536 tokens by default, enough for several full songs at once; requests beyond it wait for a free slot, and a request too large to ever fit is rejected. Raise it with `--yue2_ar.engine.max_total_tokens`, or size it in bytes with `--yue2_ar.engine.kv_cache_bytes`.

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

Voice selection, reference-audio conditioning, speed changes and streaming output are unsupported. Cancellation is checked between AR tokens, acoustic solver evaluations and VAE tiles; an already submitted GPU operation finishes before cancellation takes effect.

## Intel CPU

Follow the [Intel CPU installation guide](../other_platforms/installation_cpu.md), including the [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload) for a manual install. YuE2 needs no extra packages. It was tested on a Xeon with AMX.

Download the checkpoints once, 7.8 GB in total. Set `HF_HUB_CACHE` to a disk with enough room, in this shell and in the one that starts the server:

```bash
export HF_HUB_CACHE=/path/to/yue2
hf download m-a-p/YuE2-3B
hf download m-a-p/YuE2-Vae
```

Start the server with half of one socket's cores for each stage. For a Xeon 6980P (`lscpu -e` shows your core numbers):

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve --model-path m-a-p/YuE2-3B --port 8000 \
  --yue2_ar.env.SGLANG_CPU_OMP_THREADS_BIND 0-63 \
  --yue2_acoustic.env.SGLANG_CPU_OMP_THREADS_BIND 64-127
```

Without the core lists, each stage takes [a whole NUMA node](../other_platforms/installation_cpu.md#numa). Check that the cores you name are idle.

### Requests and settings on CPU

The requests above work unchanged: `full`, `melody` and `off` scores, a supplied `abc`, `cfg_scale`, `ode_steps`, seeds and concurrent requests. The response is a 48 kHz stereo 16-bit WAV file. The semantic tokens run at 25 per second of audio, so `"max_new_tokens": 250` caps a quick test at 10 seconds; expect mostly the instrumental intro at that length.

For a faster draft, supply `abc` or set `"cot": "off"` to skip score planning, and lower `ode_steps`.

| Setting | On CPU |
| --- | --- |
| AR backbone | BF16 on SGLang's `intel_amx` attention backend, without graph capture. `--yue2_ar.engine.dtype float32` is refused at startup. |
| KV cache | 65,536 tokens, 7 GiB. `--yue2_ar.engine.max_total_tokens` and `--yue2_ar.engine.kv_cache_bytes` change it. |
| `share_ar_weights` | No effect: the acoustic stage always loads its own copy. |
| `fuse_projections` | Works. |
| `fused_kernels` | CUDA only; refused at startup. |

A seed repeated on one running server returned the same file byte for byte. It does not carry over to another server start: two restarts each sampled a different song from the same request.

### Measured on a Xeon 6980P

PyTorch 2.14.0+cpu and SGLang 1.0.0, with the launch command above, on a host shared with other jobs. Each row is one run unless it gives a range.

| Request | Audio | Latency | RTF |
| --- | ---: | ---: | ---: |
| Two verses and two choruses, `full` score, ended by the model | 112.6 s | 149 s | 1.3 |
| The same with another seed, while other jobs used the same cores | 117.0 s | 234 s | 2.0 |
| 250 tokens, `full` score | 10 s | 21-25 s | 2.1-2.5 |
| 250 tokens, `off` | 10 s | 15 s | 1.5 |
| 250 tokens, supplied `abc`, `ode_steps` 16 | 10 s | 9.3 s | 0.9 |
| Four simultaneous 250-token requests, `full` score | 4 x 10 s | 42.5 s for all | |

The server is ready in 20 to 60 s. Peak resident memory was 12.3 GiB in the AR process and 10.1 GiB in the acoustic process.

Accuracy was checked against the model code published with the checkpoint. All 2,814 semantic tokens of the long song were in the official FP32 model's top 100 at their position, the BF16 flow-matching velocity differed from official FP32 by 1.3% (relative L2), and the decoder output was bit-identical. A speech recognizer read back nearly all of the long song's lyrics. No listening test or music-quality benchmark was run on CPU.

### CPU troubleshooting

- **A song takes minutes longer than the table.** Other jobs are using the same cores. In one run, a job on the acoustic stage's cores kept a 400-token solve that normally takes 11 s from finishing in over a minute. Move the stages with the core lists above.
- **`NotImplementedError` in `set_device`, or `YuE2 serving requires an accelerator`.** Set `SGLANG_USE_CPU_ENGINE=1`.
- **`IncompleteSnapshotError` with `HF_HUB_OFFLINE=1`.** The cache holds only some of the repository's files. Run the `hf download` commands again without that variable.
- **HTTP 400, `prefix and token budget exceed the model context`.** The prompt, score and `max_new_tokens` together must fit in 24,576 tokens.

## Optional acceleration

AR decoding always uses SGLang's CUDA graphs, continuous batching and one-step lookahead: the next decode step launches before the host reads the current step's tokens. Requests with classifier-free guidance decode as a pair of rows (conditioned and unconditioned) that stay together in each batch. Each request keeps its own seed, sampling parameters, token budgets and cancellation state.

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

Run the Intel CPU cases with:

```bash
SGLANG_USE_CPU_ENGINE=1 pytest tests/unit_test/cpu/test_yue2.py -q
```

Run the real-checkpoint smoke tests on one CUDA GPU with:

```bash
YUE2_MODEL_PATH=m-a-p/YuE2-3B pytest tests/test_model/test_yue2.py -q
```

These short tests start a server and cover the score modes, external ABC, CFG, concurrent requests, invalid requests, client disconnection and seeded reproducibility. They do not measure song quality. The tests are skipped unless `YUE2_MODEL_PATH` is set; it and `YUE2_VAE_PATH` accept local directories or revision-pinned identifiers.

Quality comparisons must use the same transformer revision, VAE revision, prompts, seeds and generation settings. The official [WildSongBench protocol](https://huggingface.co/datasets/m-a-p/WildSongBench) uses `YuE2-Vae-legacy`; scores from the standard decoder are not directly comparable to that baseline. Keep truncated outputs in evaluation and report them separately.
