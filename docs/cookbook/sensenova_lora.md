# SenseNova 8-step LoRA

Use the released `sensenova/SenseNova-U1.5-8B-MoT` checkpoint with the official 8-step adapters. The earlier Preview checkpoint is incompatible. The [official model card](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-LoRAs) recommends V2 and documents both versions.

## Start the server

Install SGLang-Omni with its pinned SGLang dependency, then download the adapter.

```bash
hf download sensenova/SenseNova-U1.5-8B-MoT-LoRAs \
  SenseNova-U1.5-8B-MoT-LoRA-8step-V2.safetensors \
  --local-dir models/sensenova-lora
```

Save the following as `sensenova-lora.yaml` and run the server from the same directory.

```yaml
config_cls: SenseNovaU1PipelineConfig
model_path: sensenova/SenseNova-U1.5-8B-MoT
stages:
  generation:
    factory:
      server_args_overrides:
        lora_path: models/sensenova-lora/SenseNova-U1.5-8B-MoT-LoRA-8step-V2.safetensors
```

```bash
sgl-omni serve --config sensenova-lora.yaml --port 8000
```

Only generation projections (`_mot_gen`) are eligible. Startup logs a warning if the adapter also contains other projections, which are ignored. Use `lora_target_modules` to narrow the selection. For example, `["q_proj"]` selects generation queries and leaves the image-editing prefix unchanged.

## Generate an image

Loading an adapter leaves sampling defaults unchanged. Set eight steps and guidance scale 1 explicitly.

```bash
curl http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "A mountain lake at sunrise",
    "size": "1024x1024",
    "num_inference_steps": 8,
    "guidance_scale": 1.0,
    "seed": 42,
    "response_format": "b64_json"
  }'
```

The response contains the image in `data[0].b64_json`. With the default filter on the 42-layer checkpoint, look for `Converted 294 layers` and `applied to 294 layers` in the startup log.

## Merge mode

Set `lora_merge_mode` beside `lora_path` to choose how the adapter is applied.

| Value | Behavior |
|---|---|
| `auto` (default) | Merges the adapter unless rounding to the weight precision would lose more than half of its update by norm. In that case it stays dynamic. |
| `merge` | Adds the update to the base weights. Denoising has no extra LoRA computation, but small updates can be lost to BF16 rounding. |
| `dynamic` | Keeps the base weights unchanged and computes the update in every forward pass. |

When `auto` keeps the adapter dynamic, the startup log contains `stays unmerged`. With TP, each rank decides from its own weight shard, so ranks can use different modes. Only rank 0 logs its choice.

## Memory

These sizes are calculated from the tensor shapes of the released BF16 checkpoint and adapters with the default filter.

- Host memory: about 16.2 GB in total for a copy of the original projection weights. SGLang keeps it in every merge mode so that the adapter can be removed. With TP, the ranks share this total.
- Device memory: about 0.8 GB per device for the adapter, including after a merge. With TP, every rank holds the full adapter.

## Scope

For TP2, add `runtime_gpu_ids: [0, 1]` under `stages.generation` and `tp_size: 2` beside `lora_path`. SGLang runs one worker per device. TP requires a batch size of one.

On CUDA, set `CUDA_VISIBLE_DEVICES=0` for one GPU or `CUDA_VISIBLE_DEVICES=0,1` for TP2. On Ascend, run `export ASCEND_RT_VISIBLE_DEVICES=0` for one NPU or `export ASCEND_RT_VISIBLE_DEVICES=0,1` for TP2 before starting the server.

On Ascend, SenseNova runs the gate and up projections separately when either applies a dynamic LoRA update. Merged weights can still use the fused MLP.

To switch between V1 and V2, change `lora_path` and restart the server. The image endpoints do not switch adapters per request.

SenseNova LoRA requires resident weights. Disable `model=layerwise-offload` even on a single device.
