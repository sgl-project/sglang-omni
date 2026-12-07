# SenseNova-U1.5

[SenseNova-U1.5-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) generates images from text and edits images using one or more reference images. The same server handles both tasks.

## Ascend NPU

Follow the [NPU installation guide](../other_platforms/installation_npu.md) and run the server from a source checkout of SGLang-Omni. Set `MODEL_PATH` to the checkpoint directory containing `config.json`.

```bash
export MODEL_PATH=/path/to/SenseNova-U1.5-8B-MoT
export ASCEND_RT_VISIBLE_DEVICES=0
export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_omni.models.sensenova_u1.native

python3 -m sglang_omni.cli serve \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port 30000 \
  --skip-server-warmup
```

## Generate an image

In another terminal, send a text prompt to the generation endpoint with Cache-DiT enabled.

```bash
curl http://localhost:30000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "A red apple on a wooden table.", "size": "1024x1024",
       "enable_cache_dit": true,
       "cache_dit_params": {"residual_diff_threshold": 0.12, "max_warmup_steps": 8}}'
```

## Edit an image

Run this command from the directory containing `reference.png`. For multiple references, repeat the `image` field in the order the prompt refers to them.

```bash
curl http://localhost:30000/v1/images/edits \
  -F 'image=@reference.png' \
  -F 'prompt=Change the background to a snowy forest.' \
  -F 'size=1024x1024' \
  -F 'seed=42' \
  -F 'num_inference_steps=50' \
  -F 'response_format=b64_json'
```

The response contains the edited image in `data[0].b64_json`.
