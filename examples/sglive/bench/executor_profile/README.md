# Profile one SGLive executor step at a time

Use a dedicated single-GPU SGLang server. The plugin synchronizes the GPU after each tagged forward, so the timings are for attribution only. Keep the server on loopback and run both commands from `examples/sglive` on the same host.

## Start the server

Install the plugin in the server environment. This configuration was tested with SGLang 1.0.1 and Qwen3.8-27B on one H100. The plugin needs a model with a `visual` tower and ordinary, non-speculative decoding.

```bash
python -m pip install ./bench/executor_profile
mkdir -m 700 profile
SGLANG_PLUGINS=sglive_executor_profile SGLIVE_PROFILE_DIR="$PWD/profile" \
SGLANG_VLM_CACHE_SIZE_MB=0 python -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B --served-model-name Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port 28903 --tp 1 --mem-fraction-static 0.82 \
  --max-running-requests 1 --disable-overlap-schedule --disable-radix-cache \
  --cuda-graph-backend-prefill disabled --cuda-graph-max-bs-decode 1 \
  --chunked-prefill-size 8192 --context-length 12288 --enable-priority-scheduling \
  --tool-call-parser qwen3_coder --sampling-backend pytorch
```

## Replay requests

Each line of the input JSONL is a request from `gateway.executor.requests.line_body` with one inline JPEG. Keep screenshots and prompts private. To try one step with a test screenshot, use a second shell with the gateway dependencies and httpx installed.

```bash
umask 077
python - <<'PY' > steps.jsonl
import json
from pathlib import Path
from gateway.executor.requests import data_url, line_body

image = data_url(Path("test-page.jpg").read_bytes())
print(json.dumps(line_body("Qwen/Qwen3.8-27B", image, "Focus the name field")))
PY
python -m bench.profile_executor steps.jsonl --port 28903 --profile-dir "$PWD/profile" --runs 3 > timings.jsonl
```

The first request warms up the server once. Each measured replay runs to completion even if the live stream originally closed early. Keep those inputs separate when estimating the cost of completed steps. Replays do not execute the model's actions.

## Interpret the measurements

CUDA events bracket each tagged model forward. Vision covers the visual tower. Prefill includes the rest of all prompt chunks through the first logits, with the nested vision time subtracted once. Decode covers subsequent token forwards including graph replay. A one-token answer has zero decode forwards. Sampling, CPU image preprocessing, queuing, transport and browser actions are outside these intervals.

The last line reports the median of per-call totals and each stage's share of summed forward time. Check `without_vision` for cache hits or a missed tower hook, and `limit_hits` for truncated generations. Missing forward records or a decode count inconsistent with the response token count stop the run. The profile directory contains only per-request event measurements and can be removed after the server stops.
