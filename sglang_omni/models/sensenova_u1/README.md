# SenseNova native image package

This package registers SenseNova-U1.5 with SGLang's native multimodal generation runtime. The model implementation ships with Omni, while SGLang owns request scheduling, worker processes and output saving.

## Run

Use a source installation of Omni and a SGLang version with `register_pipeline` and `SGLANG_EXTERNAL_MODEL_PACKAGE` support.

```bash
export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_omni.models.sensenova_u1.native
export MODEL_PATH=/path/to/SenseNova-U1.5-8B-MoT

sglang generate \
  --model-path "$MODEL_PATH" \
  --prompt "A red apple on a wooden table, natural window light." \
  --width 512 --height 512 \
  --num-inference-steps 4 --guidance-scale 4 --seed 42 \
  --save-output --output-file-name sensenova.png
```

The external package replaces the in-tree SenseNova pipeline registration while both implementations coexist. The package registers the model classes shipped under `sglang_omni.vendor.sensenova_u1`; it does not import SGLang's SenseNova model implementation. Keep the environment variable set for the launcher and all worker processes.

## Tensor parallelism

Use 1, 2, 4 or 8 devices for a single SenseNova-U1.5-8B-MoT replica. These are the sizes that divide its attention heads, KV heads, MLP width, vocabulary and padded embedding rows; startup refuses any other size and lists the supported ones. Set `tp_size` to the number of devices in `runtime_gpu_ids` and make those devices visible to the process. This example uses two CUDA GPUs or two Ascend NPUs. Intel XPU supports only `tp_size=1`.

```bash
sgl-omni serve --model-path "$MODEL_PATH" \
  --generation.runtime_gpu_ids '[0, 1]' \
  --generation.factory.server_args_overrides.tp_size 2
```

With `tp_size > 1`, `batching_max_size` must be `1`. A single request can still generate multiple images in sequence. Startup refuses `--use-fsdp-inference`.

Cancellation does not stop generation early when the stage uses more than one device. An aborted request keeps the stage busy until its generation finishes.

Both `/v1/images/generations` and `/v1/images/edits` accept the Cache-DiT settings below.

## Layerwise offload

On a single NVIDIA GPU or Ascend NPU, add `--component-residency model=layerwise-offload` to the `sglang generate` command above to stream decoder layers from CPU memory. For the Omni server, set `component_residency: {model: layerwise-offload}` under the generation stage's `server_args_overrides`. The vision encoder and the weights outside the decoder layers stay on the device during generation. This trades host-to-device transfers for lower device weight residency.

## Image editing

Editing on CUDA and Ascend accepts one or more reference images. The native runtime runs each edit individually and generates multiple outputs in sequence. Mask editing and think mode are unsupported.

HTTP editing uses `img_cfg_scale=1.0` and the reference preprocessing described below. Custom image guidance is not exposed through this HTTP endpoint.

Use the model path and external package set above. For this single-device example on Ascend, run `export ASCEND_RT_VISIBLE_DEVICES=0` to select the first NPU.

```bash
python3 -m sglang_omni.cli serve \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port 30000 \
  --skip-server-warmup
```

The same server handles text-to-image requests at /v1/images/generations and editing requests at /v1/images/edits.

```bash
curl http://localhost:30000/v1/images/edits \
  -F 'image=@reference.png' \
  -F 'prompt=Change the background to a snowy forest.' \
  -F 'size=1024x1024' \
  -F 'seed=42' \
  -F 'num_inference_steps=50' \
  -F 'response_format=b64_json'
```

The response contains the edited image in `data[0].b64_json`. Repeat the `image` field to supply more references, in prompt order. Set `n=2` to generate two outputs sequentially.

The following model-side settings are available through SenseNovaU1SamplingParams; the HTTP endpoint uses their defaults.

| Parameter | Default | Meaning |
|---|---|---|
| `img_cfg_scale` | `1.0` | Nonnegative reference-image guidance scale. |

Transparent references are composited onto white. An explicit `size` determines the output dimensions. Without it, the sampling defaults remain 2048×2048. Reference preprocessing follows the historical native model's pixel budget: a minimum of 512² and a maximum of min(2048², 4096² / reference count), with dimensions aligned to 32 pixels. Editing uses the default timestep shift and CFG controls; CFG normalization and think mode are not supported on this path.

Editing accepts at most 64 references and rejects an edit whose estimated prefix memory exceeds the device's free memory plus the memory PyTorch has reserved but not allocated, before encoding its references. Layerwise offload reserves space for decoder weights that will be loaded during the prefix pass.

On CUDA, the worker enables expandable segments unless `PYTORCH_CUDA_ALLOC_CONF` or `PYTORCH_ALLOC_CONF` is set. On devices that share host memory, startup sets `PYTORCH_CUDA_ALLOC_CONF` to expandable segments when that variable is unset, and it takes precedence over `PYTORCH_ALLOC_CONF`, so opt out there through `PYTORCH_CUDA_ALLOC_CONF`.

On Ascend, `sgl-omni` sets `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` before starting the worker if both `PYTORCH_NPU_ALLOC_CONF` and `PYTORCH_ALLOC_CONF` are unset. `torch_npu 2.10.0.post6` ignores `PYTORCH_ALLOC_CONF`. If you have set it, run `unset PYTORCH_ALLOC_CONF` and use `PYTORCH_NPU_ALLOC_CONF` to configure the allocator. To opt out, set `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False` before launch.

## Cache-DiT

Cache-DiT reuses the output of the middle decoder layers on denoising steps where that output barely changes, trading some image quality for speed. It is off by default and covers both text-to-image and editing. Only the denoising steps go through the cache; the prompt and reference prefix pass always runs every layer.

The server default comes from the same environment variables that SGLang's native image pipelines read. Set them in the shell, or for the generation stage in the Omni configuration:

```yaml
stages:
  generation:
    env:
      SGLANG_CACHE_DIT_ENABLED: "true"
      SGLANG_CACHE_DIT_RDT: "0.24"
```

| Variable | Default | Setting |
|---|---|---|
| `SGLANG_CACHE_DIT_ENABLED` | `false` | Server switch |
| `SGLANG_CACHE_DIT_FN` | `1` | `Fn_compute_blocks`, the leading layers that always run |
| `SGLANG_CACHE_DIT_BN` | `0` | `Bn_compute_blocks`, the trailing layers that always run |
| `SGLANG_CACHE_DIT_WARMUP` | `4` | `max_warmup_steps`, the first steps that never reuse the cache |
| `SGLANG_CACHE_DIT_RDT` | `0.24` | `residual_diff_threshold`, between 0 and 1; higher reuses more |
| `SGLANG_CACHE_DIT_MC` | `3` | `max_continuous_cached_steps`; -1 means no limit |

SenseNova runs plain DBCache only. TaylorSeer, step computation masks (SCM), DMD and secondary settings are not supported.

A request overrides the server default with `enable_cache_dit` and `cache_dit_params`. Left out or null, `enable_cache_dit` keeps the server switch; true or false replaces it for that request; any other value, such as the JSON string `"false"`, is rejected. Each key in `cache_dit_params` replaces the matching variable, and the keys a request leaves out keep the server values. The keys are the five setting names in the table.

```bash
curl http://localhost:30000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "A red apple on a wooden table.", "size": "1024x1024",
       "enable_cache_dit": true,
       "cache_dit_params": {"residual_diff_threshold": 0.12, "max_warmup_steps": 8}}'
```

The edits endpoint takes the same fields as form fields, with `cache_dit_params` as a JSON object: `-F 'enable_cache_dit=true' -F 'cache_dit_params={"residual_diff_threshold": 0.12}'`.

With Cache-DiT on, a request is rejected with status 400 when its settings use an unknown key, a TaylorSeer, SCM or DMD key or `secondary`, fall outside the ranges above, or set `Fn_compute_blocks` plus `Bn_compute_blocks` above the decoder layer count. The cache cannot follow two guidance configurations: editing with three guidance branches, where `img_cfg_scale` is neither 1 nor equal to `guidance_scale`, and text-to-image with `guidance_scale` above 1 and a `cfg_interval` other than `(0, 1)`. A request with either one runs without Cache-DiT when the switch comes from `SGLANG_CACHE_DIT_ENABLED`, though its `cache_dit_params` are still checked as above, and is rejected when it sets `enable_cache_dit` to true. Only SenseNovaU1SamplingParams, as with `sglang generate`, can set these; the HTTP image routes accept neither `img_cfg_scale` nor `cfg_interval`. A request with Cache-DiT off ignores its `cache_dit_params`. Startup fails for out-of-range variables, for `SGLANG_CACHE_DIT_DMD=true` or `SGLANG_CACHE_DIT_TAYLORSEER=true`, for an `SGLANG_CACHE_DIT_SCM_PRESET` other than `none`, for either SCM bins variable, and for `SGLANG_CACHE_DIT_FN` plus `SGLANG_CACHE_DIT_BN` above the decoder layer count.

The cache stays mounted between requests. A request with the same settings and guidance branches refreshes it, a request with different ones mounts it again, and a request with Cache-DiT off removes it.

With `tp_size=1` and `batching_max_size` above 1, text-to-image requests with the same Cache-DiT switch and settings can share a batch. The cache then decides for the whole batch at each step whether to reuse the middle layers, so a request's output can depend on the requests batched with it.

## CUDA graph replay

On one NVIDIA GPU, the generation stage can capture a denoising step during server warmup and replay it for later text-to-image requests. Replay is off by default. To enable it, list one resolution for each pixel count you serve.

```yaml
stages:
  generation:
    factory:
      server_args_overrides:
        enable_breakable_cuda_graph: true
        warmup_mode: server
        warmup_resolutions: ["1024x1024", "2048x2048"]
        warmup_sampling_params:
          quality: lossless
```

A graph captured at 1024x1024 also serves 2048x512. Attention reads the current prompt and guidance branch between graph segments, so prompts can vary in length and a `high` request can reuse a `lossless` warmup.

Replay roughly halved text-to-image latency at 512x512 and gave no speedup at 2048x2048 on one 48 GB RTX 4090. We tested SenseNova-U1.5-8B-MoT in BF16 with 50 steps, guidance scale 4 and one request at a time. Mean latency includes HTTP and RGB decoding after warmup.

| Resolution | Replay off (s/image) | Replay on (s/image) | Extra startup time | Extra peak GPU memory (NVML) |
| --- | ---: | ---: | ---: | ---: |
| 512x512 | 8.371 | 4.121 | 4.20 s | 88 MiB |
| 2048x2048 | 56.791 | 56.881 | 55.19 s | 348 MiB |

Each server warmed up one resolution. SGLang 1.0.0 ran 50 warmup steps with replay enabled and 2 with it disabled. The extra startup time includes those additional steps.

Editing, batches of multiple prompts, Cache-DiT requests and other pixel counts run without replay. Capture requires a dense backbone on one NVIDIA GPU with `tp_size=1` and layerwise offload disabled.

On SGLang 1.0.0, the server may fail to start if it runs out of GPU memory when capture begins. Try a smaller warmup resolution or disable replay.

## Devices smaller than the checkpoint

The bf16 checkpoint needs 32.7 GiB because the MoT backbone carries a second expert branch for image tokens. A device whose free memory covers the checkpoint loads it alone. Otherwise the loader walks the visible devices from the launch one upwards and places the backbone on as many of them as the weights need, skipping any whose free memory cannot hold a layer, so the devices it selects rise in index but need not be adjacent; the rest stay free. It sizes that placement from the dense backbone's uniform layers and refuses to split the MoE backbone, whose layers vary. On Intel XPU with 24 GiB Arc Pro B60 cards the checkpoint needs two cards, so the launcher needs at least two visible devices with that much free. Devices that draw on host memory keep single-device loading, because their free device memory omits page cache the kernel can reclaim. Spanning works only outside an Omni stage, such as under `sglang generate`, because a stage shares its visible devices with other stages and cannot tell a free device from one a later stage owns but has not loaded into yet. On Intel XPU, a stage using a single native rank shares its visible devices with other stages, so it cannot span a checkpoint larger than one card.

A span gives up Cache-DiT, because its one residual buffer would be added to hidden states another device holds. A request that sets `enable_cache_dit` to true is refused in the worker rather than with the 400 the section above describes, while the server switch alone runs uncached. Intel XPU supports text-to-image generation only.

## Intel CPU

Text-to-image generation runs in bf16 on Intel Xeon CPUs with AMX. Follow the manual install in the [Intel CPU installation guide](../../../docs/other_platforms/installation_cpu.md), including its [tcmalloc and Intel OpenMP preload](../../../docs/other_platforms/installation_cpu.md#preload): without the preload, a 512×512 request that takes 4 s did not finish in 10 minutes. Then add SGLang's diffusion dependencies from the `python` directory of the SGLang checkout:

```bash
uv pip install -e ".[diffusion]" --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cpu
```

Set `SGLANG_USE_CPU_ENGINE=1` and start the server. It binds the generation stage to the cores of one NUMA node; `--generation.env.SGLANG_CPU_OMP_THREADS_BIND 0-63` narrows it to the cores you name.

```bash
export MODEL_PATH=/path/to/SenseNova-U1.5-8B-MoT

SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 --port 30000 \
  --skip-server-warmup
```

```bash
curl http://localhost:30000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "A red apple on a wooden table, natural window light.",
       "size": "1024x1024", "num_inference_steps": 8, "guidance_scale": 4,
       "seed": 42, "response_format": "b64_json"}' \
  | python3 -c 'import base64, json, sys; open("sensenova.jpg", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

The response carries a JPEG, which this writes to `sensenova.jpg`. The `sglang generate` command under [Run](#run) also works with `SGLANG_USE_CPU_ENGINE=1` and saves a PNG under `--output-path`.

Measured with `sensenova/SenseNova-U1.5-8B-MoT` on one idle socket of a Xeon 6980P (128 cores), torch 2.14.0+cpu and SGLang 1.0.0, with `guidance_scale` 4 on a warm server:

| Request | 128 cores | 64 cores | 32 cores |
|---|---|---|---|
| 512×512, 4 steps | 3.9 s | 3.6 s | 4.3 s |
| 1024×1024, 8 steps | 13.5 s | 15.0 s | 19.8 s |
| 1024×1024, 50 steps | 80 s | | |
| 2048×2048, 8 steps | 38.5 s | 46 s | 72 s |

The server is ready 27 s after launch with the checkpoint in the page cache, and the generation stage peaks at 34 GiB of host memory. A seeded request repeats byte for byte on one server; a different core count changes the image slightly. Cache-DiT, `n` above 1 and requests without guidance also run.

Editing is not supported on CPU: an edit request is rejected with status 400. Layerwise offload is refused at startup. `tp_size=2` generates, but a 512×512 request took 37 s against 5 s on one rank, so keep `tp_size=1`. The Docker image, CPUs without AMX and precisions other than bf16 are untested.
