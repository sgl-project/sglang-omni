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

## Compare a changed and a repeated frame

Use this mode **only on an idle, dedicated profiling server**. It calls
`POST /flush_cache` before each arm, which clears caches for the entire server.
The normal single-step replay does not flush caches.

Supply consecutive pairs of line requests in the same JSONL format. The first
is a previous step, the second is the target. Use the same model, system prompt
and image dimensions within each pair. Choose different screenshots and different
user text so that a repeated image does not repeat the entire request. The
client checks for distinct JPEG bytes, not distinct pixels.

```bash
python -m bench.profile_executor pairs.jsonl --frame-pairs --runs 3 \
  --port 28903 --profile-dir "$PWD/profile" > paired.jsonl
```

After an excluded warmup, each arm primes the server with the previous text
and a one-token limit. The **changed** arm uses the previous screenshot.
The **repeated** arm uses the target screenshot. Both then send the same
unmodified target. The first arm alternates across pairs and runs. No model
action is executed.

For a negative control use the server command above. Add `--enable-cache-report`
for token counts. On fresh servers vary these settings independently.

| Test | SGLANG_VLM_CACHE_SIZE_MB | Server cache flag |
| --- | ---: | --- |
| Neither | 0 | `--disable-radix-cache` |
| Image embeddings | 256 | `--disable-radix-cache` |
| Prefix | 0 | `--hybrid-cache-checkpoints-level 3` |
| Both | 256 | `--hybrid-cache-checkpoints-level 3` |

The prefix flag replaces `--disable-radix-cache` for the tested hybrid model
on SGLang 1.0.1. Preserve the input order and all other settings. Check actual
`vision_calls` and `cached_tokens` before attributing a change to either cache.
A missing token count is reported as `null`.

Each output row gives the primer and target timings separately. The summary
counts only targets. Inspect `mismatches` and `limit_hits` before interpreting
the timings. `matched` compares the complete target messages and finish reasons
within a pair, without recording their contents. Equal responses can still be
wrong. These isolated forwards do not measure live capture, concurrent load,
first-action latency or task success.
