# Qwen3-Omni

[Qwen3-Omni](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) accepts text, images, audio, and video, and can return text alone or with audio. Use the generator for a hardware-specific launch command, then check the tables for supported configurations.

For shared request examples, response formats, SSE clients, and error handling, see [Omni Model Usage](../basic_usage/omni.md). This page documents Qwen3-Omni deployment, model-specific parameters, and realtime profiles.

![Qwen3-Omni architecture: multimodal inputs feed the Thinker, followed by the Talker and streaming codec decoder](../_static/image/qwen3-omni-architecture.png)

The Thinker processes multimodal inputs and generates text. The Talker uses the Thinker's representations and text to produce speech tokens, and the streaming codec decoder turns them into audio.

Figure credit: Qwen team, [official Qwen3-Omni architecture](https://github.com/QwenLM/Qwen3-Omni#model-architecture). See the [release blog](https://qwen.ai/blog?id=65f766fc2dcba7905c1cb69cc4cab90e94126bf4) for the model overview.

## Prerequisites

Install `sglang-omni` using the [installation guide](../get_started/installation.md).

## Server Configuration

Use the selector below to generate the exact launch command for your configuration.

```{raw} html
<div id="sgl-server-gen-mount"></div>
```

### Ascend NPU

Follow the [NPU installation guide](../other_platforms/installation_npu.md). The Thinker runs on NPUs 2 and 3, the Talker on NPU 1, and the encoders and Code2Wav on NPU 0. This configuration disables graph replay for both the Thinker and the Talker.

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --thinker.engine.disable_cuda_graph true \
  --thinker.gpu "[2, 3]" \
  --thinker.tp_size 2 \
  --talker_ar.gpu 1 \
  --code2wav.gpu 0 \
  --talker_ar.engine.disable_cuda_graph true \
  --image_encoder.gpu 0
```

For a [spoken reply](../basic_usage/omni.md#speech-output), set `modalities` to `["text", "audio"]` in the request.

## Compatibility Matrix

Colocated topology requires `--config examples/configs/qwen3_omni_colocated_h20.yaml` (or `qwen3_omni_colocated_h200.yaml` on H200) to set per-stage GPU memory budgets.

All configurations listed below are supported.

| Mode | Topology | Thinker TP | Precision |
|---|---|---|---|
| Thinker-only | — | — | BF16 |
| Thinker-only | — | — | FP8 |
| Thinker-only | — | — | AutoRound INT4 |
| Thinker-Talker | Disaggregated | TP=1 | BF16 |
| Thinker-Talker | Disaggregated | TP=1 | FP8 |
| Thinker-Talker | Disaggregated | TP=1 | AutoRound INT4 thinker + BF16 talker/code2wav |
| Thinker-Talker | Disaggregated | TP=2 | BF16 |
| Thinker-Talker | Disaggregated | TP=2 | FP8 |
| Thinker-Talker | Disaggregated | TP=2 | AutoRound INT4 thinker + BF16 talker/code2wav |
| Thinker-Talker | Colocated | TP=1 | BF16 |
| Thinker-Talker | Colocated | TP=1 | FP8 |
| Thinker-Talker | Colocated | TP=1 | AutoRound INT4 thinker + BF16 talker/code2wav |

## Text-Only Deployment

Text-only mode runs the thinker pipeline on a single GPU. It accepts multi-modal input (text, image, audio) and produces text output only.

### Launch a Text-Only Server

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --text-only \
  --port 8008
```

Multimodal preprocessing (tokenization, image/video/audio feature extraction) runs serially by default. Add `--preprocessing.factory.max_concurrency 4` to run it on a thread pool when CPU preprocessing is the bottleneck under concurrent load. Threaded preprocessing changes how requests arrive at the thinker, so greedy outputs of the bf16 MoE can differ from the serial default; keep the default when comparing accuracy across runs.

For video decoder thread allocation and overrides, see [Video Decoding](../basic_usage/omni.md#video-decoding).

On CUDA, the image and audio encoders run packed attention on FA3 on Hopper (SM90) and on Triton elsewhere, except that the image encoder runs on FA4 on SM100 and SM120 Blackwell GPUs when the FA4 kernels import; a float32 encoder keeps Transformers' attention. Set `--image_encoder.factory.mm_attention_backend` or `--audio_encoder.factory.mm_attention_backend` to `triton_attn`, `fa3` or `fa4` to choose the kernel per stage; `fa3` is rejected on Blackwell.

For MMSU-style audio-input / text-output benchmarks with short requests, use the fused text-path config so the full text path stays inside one worker process:

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --config examples/configs/qwen3_omni_mmsu.yaml \
  --text-only \
  --port 8008
```

## Speech Deployment and Tuning

Speech mode runs the full eight-stage pipeline on one or more GPUs. It produces both text (from the thinker) and audio (from the talker) output.

### Launch a Speech Server

Speech mode can run as a colocated one-GPU worker using the colocated config:

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --config examples/configs/qwen3_omni_colocated_h20.yaml \
  --colocate \
  --port 8008
```

Use `examples/configs/qwen3_omni_colocated_h200.yaml` on single-H200 workers.

The H100 BF16 colocated config (`qwen3_omni_colocated_h100_bf16.yaml`) sets `mps: auto`, so the thinker, talker and encoder processes share the GPU through [CUDA MPS](../basic_usage/mps_dp.md#native-runtime-support-mps) instead of time-slicing it. On an H100, MPS raised SeedTTS speech throughput but served about 10% fewer MMMU requests per second at a concurrency of 16, so the FP8 config, which CI serves MMMU and Video-AMME from, keeps MPS off. Every colocated config starts the thinker at below-normal MPS client priority, which we measured only on an H100 with the BF16 config. There it kept the talker, which paces the audio, from losing GPU time to the thinker at 64 concurrent requests. Pass `--mps off` to run without MPS. A server killed with SIGKILL or by the OOM killer leaves MPS state behind, and the next `--mps auto` start refuses to run until that state is cleaned up, as described under [Native runtime support](../basic_usage/mps_dp.md#native-runtime-support-mps).

For manual multi-GPU placement, use the example script:

```bash
python examples/run_omni.py qwen3-speech-server \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --gpu-thinker 0 \
  --gpu-talker 1 \
  --gpu-code-predictor 1 \
  --gpu-code2wav 0 \
  --port 8008
```

Or use the CLI without `--text-only` for the standard speech pipeline:

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --port 8008
```

### Memory and Concurrency

For automatic memory sizing, global memory budgets, and per-stage overrides, see [Memory and Concurrency](../basic_usage/omni.md#memory-and-concurrency).

The speech server launcher exposes the same per-stage controls:

```bash
python examples/run_omni.py qwen3-speech-server \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --gpu-thinker 0 \
  --gpu-talker 1 \
  --gpu-code-predictor 1 \
  --gpu-code2wav 0 \
  --port 8008 \
  --thinker-mem-fraction-static 0.88 \
  --talker-mem-fraction-static 0.88
```

The thinker admits up to 64 running requests by default. Use the thinker-specific flag to lower or raise that limit in either text-only or speech mode:

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --thinker.engine.max_running_requests 16
```

For the equivalent YAML layout, see [Memory and Concurrency](../basic_usage/omni.md#memory-and-concurrency).

<span id="codec-coalescing-and-first-audio-latency"></span>

### Speech Chunking and First-Audio Latency

Start with the default speech chunking settings and measure time to first playable audio before tuning. Smaller chunks alone do not guarantee earlier playback. See [speech chunking and first-audio latency](qwen3_omni/tuning.md#speech-chunking-and-first-audio-latency) for frame counts and decoder timing.

### Code2Wav Execution

Code2Wav turns encoded speech into playable audio. Its GPU optimizations are enabled by default, so keep the launch defaults unless you are troubleshooting. See [Code2Wav execution](qwen3_omni/tuning.md#code2wav-execution) for memory requirements and individual optimization controls.

### Speech Stage Placement

Start with the launch examples: the thinker and talker use separate GPUs, and Code2Wav shares the thinker GPU. If you move the thinker, move Code2Wav explicitly when needed and leave memory for both stages. See [speech stage placement](qwen3_omni/tuning.md#speech-stage-placement) for workload trade-offs and measurements.

## Single-GPU FP8 on H100/H20

SGLang-Omni can also serve native FP8 Qwen3-Omni checkpoints. Native FP8 uses the checkpoint quantization config when loading the thinker and talker AR stages, while keeping the same Qwen3-Omni request format shown below.

For one-GPU H100/H20 colocated launch, use the FP8 colocated config:

```bash
sgl-omni serve \
  --config examples/configs/qwen3_omni_fp8_colocated.yaml \
  --colocate \
  --model-name qwen3-omni \
  --port 8008
```

The config file contains the FP8 checkpoint path: `marksverdhei/Qwen3-Omni-30B-A3B-FP8`. You can still pass `--model-path` to override the config value.

The FP8 path keeps dense FP8 GEMM on SGLang `auto` and defaults native FP8 MoE to CUTLASS when supported. For Qwen3-Omni pipeline launches, `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` is set as a default unless the operator has already set that environment variable. This disables SGLang's all-M DeepGEMM precompile session while keeping DeepGEMM available for dense FP8 GEMMs.

To opt back into SGLang's all-M DeepGEMM precompile behavior:

```bash
SGLANG_JIT_DEEPGEMM_PRECOMPILE=1 sgl-omni serve \
  --config examples/configs/qwen3_omni_fp8_colocated.yaml \
  --colocate \
  --model-name qwen3-omni \
  --port 8008
```

## Single-GPU AutoRound INT4 Thinker on H100/H20

SGLang-Omni also supports AutoRound INT4 quantized Qwen3-Omni checkpoints. AutoRound uses a 4-bit quantization scheme with group size 128, significantly reducing memory footprint compared to BF16 or FP8.

The public AutoRound checkpoint quantizes the thinker transformer layers. In speech mode, the talker and code2wav stages load as BF16 from the same checkpoint. For one-GPU H100/H20 colocated launch, use the colocated config with the AutoRound checkpoint:

```bash
sgl-omni serve \
  --config examples/configs/qwen3_omni_colocated_h20.yaml \
  --colocate \
  --model-name qwen3-omni \
  --model-path Intel/Qwen3-Omni-30B-A3B-Instruct-int4-AutoRound \
  --port 8008
```

AutoRound quantization provides:

- **~50% memory reduction** compared to BF16 (from ~60GB to ~30GB)
- **~25% memory reduction** compared to FP8 (from ~40GB to ~30GB)
- **Accuracy at ultra-low bit widths**: maintains high accuracy even at 2–4 bits, requiring minimal tuning effort thanks to its sign-gradient descent optimization.

## MXFP4 Thinker Experts on Intel XPU

Only the Thinker's routed experts are quantized. Attention, dense layers, the audio and vision encoders, Talker, and code2wav stay in BF16, so this recipe serves text only.

**Checkpoint.** Export the Thinker's expert `gate_proj`, `up_proj`, and `down_proj` as compressed-tensors `mxfp4-pack-quantized` with `expert_layout: split` and group size 32. E8M0 scales must be stored as `uint8`. The loader rejects a packed tensor or byte scale that has no matching runtime parameter instead of skipping it silently. It also rejects packed weights or scales that are not `uint8`, instead of casting them.

Write `config_groups.*.targets` and `ignore` in checkpoint names (`thinker.model.layers...`). Each stage localizes them before SGLang matches runtime names: a leading `thinker.`, `.*thinker\.`, or `(?:thinker\.)?` (optionally after `^` or inside a leading `(?!...).*` exclusion) is stripped for the Thinker, and a bare `thinker\.` regex matches the whole stage. Entries scoped to another stage are dropped, and a Thinker-only exclusion becomes a catch-all `ignore` for the Talker, so the Talker stays BF16 in speech mode. The validated checkpoint uses:

```json
"quantization_config": {
  "quant_method": "compressed-tensors",
  "format": "mxfp4-pack-quantized",
  "expert_layout": "split",
  "ignore": ["re:(?!(?:thinker\\.)?model\\.layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(gate|up|down)_proj$).*"],
  "config_groups": {
    "thinker_experts": {
      "targets": ["re:(?:thinker\\.)?model\\.layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(gate|up|down)_proj$"],
      "weights": {"num_bits": 4, "type": "float", "symmetric": true, "strategy": "group", "group_size": 32, "dynamic": false, "scale_dtype": "torch.uint8"},
      "input_activations": null
    }
  }
}
```

For W4A4, set `input_activations` to the same 4-bit float group-32 scheme with `"dynamic": true`.

**Activation precision.**

| Checkpoint activation metadata | Intel Arc Pro B60/B70 (Xe2) | Intel CRI (Xe3P) |
|---|---|---|
| None (weight-only) | W4A16 grouped GEMM | W4A16 grouped GEMM |
| Dynamic group-32 MXFP4 | W4A16 fallback | Native W4A4 grouped GEMM |

**Runtime.** Follow the [Intel XPU installation](../other_platforms/installation_xpu.md) with SGLang 1.0.1 or later, which includes the split MXFP4 loader from [sgl-project/sglang#35441](https://github.com/sgl-project/sglang/pull/35441). The SGLang 1.0.0 pin in `pyproject.toml` does not load this layout, but a plain upgrade to 1.0.1 is not enough yet: [sgl-project/sglang#52002](https://github.com/sgl-project/sglang/pull/52002) removed `sglang.srt.sampling.penaltylib`, which the Thinker still imports through `sglang_omni/sampling/sampler_compile.py`. Serving these checkpoints requires the Omni compatibility port that moves to `sglang.srt.sampling.penalties`, which ships with the Omni SGLang 1.0.1 bump. Native W4A4 on CRI also requires a CRI-enabled `sglang-kernel-xpu` build that provides `torch.ops.sgl_kernel.mxfp4_blockwise_scaled_grouped_mm`.

**Launch.** Start from the [multi-XPU text-only launch](../other_platforms/installation_xpu.md#qwen3-omni-30b-a3b-moe-multi-xpu-tensor-parallel) and replace its model path, `--thinker.tp_size`, and `--thinker.gpu` values (keep `--thinker.process thinker`). Then add the remaining flags:

```bash
--text-only --thinker.tp_size 2 --thinker.gpu '[0, 1]' \
--thinker.engine.attention_backend intel_xpu --thinker.engine.page_size 128 \
--thinker.engine.disable_radix_cache true --thinker.engine.disable_overlap_schedule true \
--thinker.engine.disable_cuda_graph true --thinker.engine.cuda_graph_backend_prefill disabled
```

At startup, check the log for `Using Intel XPU grouped GEMM for weight-only MXFP4 MoE` (W4A16) or `Using Intel XPU grouped GEMM for native MXFP4 W4A4 MoE` (W4A4), then send a text request.

## Server Readiness

Qwen3-Omni warms up with a chat request containing a small image, one second of audio, and a short instruction. Speech mode requests text and audio output; text-only mode requests text. Each stage that generates tokens is limited to 8 new tokens. See [Server Readiness](../basic_usage/omni.md#server-readiness) for health status, replica coverage, timeout, and the skip option.

## Input / Output Modalities

Qwen3-Omni accepts text, image, audio, and video input in both text-only and speech deployments. The [shared request examples](../basic_usage/omni.md#general-usage) cover image questions, spoken questions with images or video, and text-and-speech replies. For speech output requirements and text-only server behavior, see [Speech Output](../basic_usage/omni.md#speech-output). Realtime audio negotiation has a separate contract described below.

### Sampling Parameters

The [shared request parameters](../basic_usage/omni.md#request-parameters) document standard sampling fields, output formats, per-stage overrides, and video controls. The table below lists Qwen3-Omni sampling defaults and its talker-specific fields. Standard sampling parameters apply to the thinker; talker parameters apply when `modalities` includes `"audio"`.

| Parameter | Type | Default | Applies to |
|---|---|---|---|
| `temperature` | float | `0.0` (greedy) | Thinker |
| `top_p` | float | `1.0` | Thinker |
| `top_k` | int | `-1` | Thinker |
| `min_p` | float | `0.0` | Thinker |
| `repetition_penalty` | float | `1.0` | Thinker |
| `max_tokens` | int | `2048` | Thinker |
| `talker_temperature` | float | `0.9` | Talker (audio output only) |
| `talker_top_p` | float | `1.0` | Talker (audio output only) |
| `talker_top_k` | int | `50` | Talker (audio output only) |
| `talker_repetition_penalty` | float | `1.05` | Talker (audio output only) |
| `talker_max_new_tokens` | int | `4096` | Talker (audio output only) |

With `use_audio_in_video: true`, requests where all videos lack audio use video-only processing; mixing videos with and without audio is rejected. Audio decoding errors are reported.

For HTTP and SSE errors, see [Known Limitations](../basic_usage/omni.md#known-limitations).

## Realtime Speech with Server-Side Turn Detection

The speech pipeline also streams spoken responses over `/v1/realtime` with `--enable-realtime`, with server-side turn detection and barge-in. Its protocol is in {ref}`Realtime on the speech pipeline <realtime-on-the-speech-pipeline>`; the Session graph that most realtime clients use is in [Turn-Based: Qwen3-Omni](../developer_reference/full_duplex_guide.md#turn-based-qwen3-omni).

## Qwen3-Omni persistent session stages

The session profile serves Qwen3-Omni as a turn-based realtime voice assistant on `/v1/realtime`: a VAD node ends each user turn and the model answers it with the conversation so far. Launching on H100 or H200, settings, the protocol and benchmarking are in [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#turn-based-qwen3-omni).

## Speculative Decoding

The thinker can verify tokens proposed by SpeechSpec's DFlash draft [`yuekai/qwen3_omni_30b_a3b_instruct_dflash_block8`](https://huggingface.co/yuekai/qwen3_omni_30b_a3b_instruct_dflash_block8) or EAGLE3 draft [`yuekai/qwen3_omni_30b_a3b_instruct_eagle3_audio`](https://huggingface.co/yuekai/qwen3_omni_30b_a3b_instruct_eagle3_audio).

```bash
# DFlash: one 8-token block per step
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --text-only \
  --thinker.engine.speculative_algorithm DFLASH \
  --thinker.engine.speculative_draft_model_path yuekai/qwen3_omni_30b_a3b_instruct_dflash_block8 \
  --thinker.engine.speculative_num_draft_tokens 8 \
  --preprocessing.factory.max_concurrency 4 \
  --port 8000

# EAGLE3: a 3-step chain
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --text-only \
  --thinker.engine.speculative_algorithm EAGLE3 \
  --thinker.engine.speculative_draft_model_path yuekai/qwen3_omni_30b_a3b_instruct_eagle3_audio \
  --thinker.engine.speculative_num_steps 3 \
  --thinker.engine.speculative_eagle_topk 1 \
  --thinker.engine.speculative_num_draft_tokens 4 \
  --port 8000
```

Our DFlash draft [`wilsonzheng0327/Qwen3-Omni-30B-A3B-Instruct-thinker-dflash`](https://huggingface.co/wilsonzheng0327/Qwen3-Omni-30B-A3B-Instruct-thinker-dflash) is Apache-2.0 and keeps the thinker's 65,536-token context, so it needs no `max_seq_len` cap:

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --text-only \
  --thinker.engine.speculative_algorithm DFLASH \
  --thinker.engine.speculative_draft_model_path wilsonzheng0327/Qwen3-Omni-30B-A3B-Instruct-thinker-dflash \
  --thinker.engine.speculative_num_draft_tokens 8 \
  --preprocessing.factory.max_concurrency 4 \
  --port 8000
```

- **Acceptance statistics.** Set `return_spec_tokens_details: true` to include thinker draft statistics in `sglext.spec_tokens_details`.
- **Context.** SpeechSpec's drafts have an 8,192-token context; the prompt, output budget, and speculative reservations must fit. Set `--preprocessing.factory.max_seq_len 8192` to reject oversized prompts early.
- **Sampling.** On CUDA, DFlash and EAGLE3 with `--thinker.engine.speculative_eagle_topk 1` apply `repetition_penalty` exactly as decoding without the draft does; a wider EAGLE3 tree needs `repetition_penalty=1` and `presence_penalty=0`, because the runner takes no ownership of either there. `presence_penalty` applies exactly too, on this model, MiniCPM-o and Ming-3.0-audio-flash: the scheduler takes the value over at admission, so SGLang's own relaxed presence never reaches the verify rows, and a prefill after a retraction gets it over the output the request kept. Another model's chat stage ignores the field as it did before. Use `frequency_penalty=0`. DFlash on CUDA also applies `min_p` exactly. Under EAGLE3 a sampled request needs `min_p=0`, except on CUDA with `top_p=1` and no logprobs, where `min_p` applies exactly; a greedy request keeps `min_p`. Logprobs are returned for every token, each computed from the verify logits as decoding without the draft computes it: after `presence_penalty` and `repetition_penalty`, in that order, and before top-k, top-p and `min_p`. Disable `return_hidden_states`.
- **Scheduling.** With the DFlash draft, a request server overlaps each verify round with host work by default. Add `--thinker.factory.enable_async_decode false` to run the synchronous verify loop instead. EAGLE3 and the session profile are synchronous by default; add `--thinker.factory.enable_async_decode true` to overlap EAGLE3. With `--thinker.factory.async_decode_min_batch_size` set above 1, a decode batch smaller than it has its result processed before the next batch is chosen; larger decode batches overlap. Mixed prefill/decode batches (`enable_mixed_chunk=true`) and weight updates are unsupported with a draft.
- **Prefill drain.** With overlap, the scheduler processes every prefill's result before it chooses the next batch by default, so a new request's first text token does not wait for the verify round launched after its prefill. Decode rounds still overlap. `--thinker.factory.prefill_drain_below_batch_size N` drains a prefill only while fewer than N requests are decoding, and values below 2 never drain. It applies only with the draft and overlap.
- **Preprocessing.** The DFlash command above and `examples/configs/qwen3_omni_dflash.yaml` set `--preprocessing.factory.max_concurrency 4`. The draft serves requests faster, so with serial preprocessing more of them wait for it, and at 16 requests first text p95 was more than 5% later than the server without a draft in every scheduling mode. With 4 on both servers, the default was within 5% at every load from 1 to 16 requests on one H200. Preprocessing stays serial by default because threaded preprocessing changes how requests are batched in the thinker, which changed greedy answers in the Video-MME CI ([#1958](https://github.com/sgl-project/sglang-omni/pull/1958)); on MMMU, two serial runs already disagreed on as many answers as a serial and a threaded run.
- **Overlap trade-offs.** Overlap can improve decode throughput, but prefill-heavy workloads or short outputs may have higher TTFT and lower throughput. The table below shows both on one H200.
- **Prefill boundary.** Set `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1` before launch to process a prefill batch's result before the next batch is scheduled. This can lower TTFT at a throughput cost; decode rounds still follow `async_decode_min_batch_size`.
- **Execution failure.** A failure during speculative overlap stops the pipeline and fails pending requests.
- **Speech output.** The commands above serve text only; drop `--text-only` to also serve speech. The draft speeds up the thinker only; the talker decodes without one and sets the pace, so speech requests gain little: on two H100s DFlash gave 4–8% more throughput on SeedTTS at 4–8 requests, while on open-ended spoken answers it was even on throughput and first audio p50 came 8–49 ms later. A talker that reads the thinker's final layer is unsupported with a draft; `Qwen/Qwen3-Omni-30B-A3B-Instruct` reads layer 24 of 48.
- **Sessions.** The session profile takes either draft with synchronous decoding. With a SpeechSpec draft, its 8,192-token context bounds the whole conversation, so add `--thinker.factory.max_seq_len 8192 --preprocessing.factory.max_seq_len 8192` to the session command along with the draft flags above.

On Intel XPU our draft is opt-in and needs four Arc Pro B60 cards, with the image and audio encoders moved off the first one. Against the same launch without it, it served MMMU 1.67-1.76x the requests per second at 4 concurrent requests and 1.05-1.23x at 16, and MMSU 0.77-0.92x at 4 to 16. At 1 concurrent MMMU request it served 2.6-2.8x in an earlier run that kept both encoders on the first card, with plain decoding at `mem_fraction_static` 0.80 and the draft at 0.80 and 0.68. The [XPU guide](../other_platforms/installation_xpu.md#qwen3-omni-30b-a3b-moe-multi-xpu-tensor-parallel) has the launch. The draft decodes synchronously and verifies greedily there, so a request that samples more than one token returns HTTP 400.

DFlash against the same server without a draft, on one H200 with SGLang 0.5.23, streamed text, serial preprocessing and the prefix cache off (`python -m benchmarks ab` with `examples/configs/qwen3_omni_dflash.yaml` before it set `max_concurrency: 4`). Each cell is the throughput ratio, then the first-text p95 difference. MMMU uses its first 200 samples and MMSU the 2,000 samples of `zhaochenyang20/mmsu-ci-2000`. Each cell is the mean of 4 runs; MMMU at 8 and 16 requests is the mean of 8 runs over two rounds. The synchronous row sets `enable_async_decode: false`, the overlap row `enable_async_decode: true`, and the default row also `prefill_drain_below_batch_size: 4096`, which drains every prefill at these loads.

| Dataset | Scheduling | Concurrency 1 | 4 | 8 | 16 |
|---|---|---:|---:|---:|---:|
| MMMU | Synchronous | 1.29x, -41 ms | 1.31x, -16 ms | 1.34x, +101 ms | 1.44x, +68 ms |
| MMMU | Overlap | 1.43x, +29 ms | 1.48x, +3 ms | 1.49x, +62 ms | 1.65x, +214 ms |
| MMMU | Default (overlap and drain) | 1.43x, +2 ms | 1.43x, -46 ms | 1.48x, +29 ms | 1.60x, +118 ms |
| MMSU | Synchronous | 0.91x, +0 ms | 0.89x, +6 ms | 0.85x, +14 ms | 0.77x, +29 ms |
| MMSU | Overlap | 0.88x, +3 ms | 0.88x, +6 ms | 0.85x, +15 ms | 0.77x, +36 ms |
| MMSU | Default (overlap and drain) | 0.86x, +1 ms | 0.86x, +2 ms | 0.84x, +14 ms | 0.76x, +30 ms |

- **MMMU.** First-text differences between the three modes were within run-to-run noise: the standard deviation of per-run p95 was usually 10-80 ms, and a few single runs took 1.0-1.7 s. At 16 requests the default's delay was beyond that noise; Preprocessing above gives the cause and the setting that removes it.
- **MMSU.** The answers are short, so the draft does not pay off in any scheduling mode.

Our draft in a separate run, against the same server without a draft, on one H200 with the default scheduling, `--preprocessing.factory.max_concurrency 4` on both servers, streamed text and the prefix cache off. MMMU uses its first 200 samples and MMSU the first 500 of `ddwang2000/MMSU`, the client's default. Each cell is the mean of 2 runs per side (no draft, draft, draft, no draft): the throughput ratio, then the first-text p95 difference.

| Dataset | Accepted per round | Concurrency 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| MMMU | 3.47 | 1.60x, +6 ms | 1.60x, -22 ms | 1.70x, +0 ms | 1.81x, -16 ms |
| MMSU | 1.11 | 0.90x, -2 ms | 1.00x, -6 ms | 0.94x, +2 ms | 0.97x, +3 ms |

Accuracy matched: MMMU 61.50–66.50% on both sides, MMSU 72.00–72.60% without the draft and 71.90–72.70% with it. MMSU answers are about one token, so no draft can save a decode step there.

The three drafts side by side, each on one H100 with the same settings: the thinker at `gpu_memory_fraction` 0.92 and `max_seq_len` 8192, both encoders at 0.03, `--preprocessing.factory.max_concurrency 4`, streamed text and the prefix cache off. Each draft runs against the same server without a draft (no draft, draft, draft, no draft); MMMU uses its first 200 samples and MMSU the first 500 of `ddwang2000/MMSU`. Each cell is the throughput ratio.

| Dataset | Draft | Accepted per round | Concurrency 1 | 4 | 8 | 16 |
|---|---|---:|---:|---:|---:|---:|
| MMMU | Ours | 3.42 | 1.46x | 1.57x | 1.66x | 1.96x |
| MMMU | SpeechSpec DFlash | 2.93 | 1.31x | 1.43x | 1.56x | 1.73x |
| MMMU | SpeechSpec EAGLE3 | 1.09 | 0.58x | 0.63x | 0.66x | 0.73x |
| MMSU | Ours | 1.11 | 0.88x | 0.93x | 0.94x | 0.89x |
| MMSU | SpeechSpec DFlash | 1.47 | 0.83x | 0.89x | 0.91x | 0.88x |
| MMSU | SpeechSpec EAGLE3 | 1.02 | 0.92x | 0.99x | 0.93x | 0.96x |

On MMMU, p95 latency is 47–60% lower with our draft, 39–56% lower with SpeechSpec's DFlash and 32–75% higher with EAGLE3. Accuracy matched for every draft (MMMU 58.50–64.50%, MMSU 71.70–72.70%) and no request failed. Use `qwen3_omni_eagle3.yaml` to benchmark EAGLE3.

The shared speculative sweep, `python -m benchmarks ab`, supports `omni/mmmu` (image input) and `omni/mmsu` (audio input), both with streamed text output. Use `examples/configs/qwen3_omni_dflash.yaml` or `examples/configs/qwen3_omni_eagle3.yaml`; the sweep derives the matching no-draft configuration. For a small functional check:

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks ab omni/mmmu \
  --draft-config examples/configs/qwen3_omni_dflash.yaml \
  --output-dir results/sweep/qwen3_omni_dflash_smoke \
  --concurrency 1,2 --repeats 1 --max-samples 4 --order AB \
  --skip-gpu-cleanup -- --dataset-source zhaochenyang20/mmmu-ci-50 --max-tokens 128
```

`--skip-gpu-cleanup` stops only the managed server and skips the GPU memory release wait. Peak GPU memory covers the whole device, including any other processes. For the full c1–c64 ABBA sweep with three repeats per load, remove `--max-samples`, `--concurrency`, `--repeats`, `--order` and the client arguments after `--`. Use `-- --dataset-source PATH` to compare both sides on the same local dataset. To measure repeated prefixes, pass a dataset with duplicated prompts and add `--prefix-cache` before `--`. Check the cached prompt token share in the report to verify reuse.

The report includes accuracy, request throughput, end-to-end and first-text p95 latency, failures, sampled GPU memory, and KV and acceptance statistics from the server log.

## Known Limitations

- **Use the same frame sampling rate for videos in one request.** This is how many frames the model reads per second, not the original video frame rate. Different sampling rates in the same request cause an error.
- **Check the deployment layout when using multiple GPUs.** The colocated layout does not support splitting the text-generation model across two GPUs. If you need that setup, choose the disaggregated layout in [Server Configuration](#server-configuration).
- **Long inputs leave less room for the answer.** The model has a limit on how much input and output it can handle together. If a request is too long, shorten the input or ask for a shorter answer. A long spoken question can also cause the audio reply to stop before the text reply finishes.

## Advanced Guides

- [Speech tuning](qwen3_omni/tuning.md): speech chunking, Code2Wav GPU optimizations, and stage placement measurements.
