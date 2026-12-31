# Nemotron Transcribe

[Nemotron Transcribe 30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) serves whole-file transcription through `/v1/audio/transcriptions`. A native PyTorch frontend, speech transformer, and Sortformer speaker-fusion encoder produce audio embeddings for SGLang's NemotronH decoder. The serving path does not require NeMo.

This integration accepts consolidated NeMo SpeechLM checkpoints with the `Nemotron3_5TranscribeForConditionalGeneration` architecture, a NemotronH `llm_config`, and `perception` and `pe_encoder_config` sections. Earlier checkpoints using `NeMoSpeechLMForConditionalGeneration` are also supported. The [FP8 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8) loads its decoder through SGLang's ModelOpt FP8 path. Its speech encoder stores 128 transformer linears as FP8 with static per-tensor weight and input scales; they run as FP8 GEMMs on CUDA GPUs with compute capability 8.9 or newer and are dequantized to BF16 elsewhere. Compile the encoder with `--asr.factory.compile_perception true` to fuse the activation quantization into neighboring kernels; an eager FP8 encoder is slower than BF16. The checkpoint directory must contain its tokenizer files and matching model weights from the same checkpoint revision. The loader creates a small configuration shim and reads the original weights without copying them.

## Serve a checkpoint

Install SGLang-Omni following [Installation](../get_started/installation.md), then download the checkpoint:

```bash
hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B
```

For Intel GPUs, follow the [Nemotron Transcribe XPU recipe](../other_platforms/installation_xpu.md#nemotron-transcribe-speech-to-text-multi-xpu-tensor-parallel): 24 GB cards need the stage sharded across four of them. For Intel Xeon CPUs, see [Intel CPU](#intel-cpu).

The BF16 30B-A4B checkpoint was validated on one H100 80 GB. Leave memory for audio encoding and graph workspaces in addition to the weights and KV cache:

```bash
sgl-omni serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --model-name nemotron-transcribe \
  --mem-fraction-static 0.85 \
  --port 8000
```

On a fresh install, the first launch also builds FlashInfer kernels, which can take longer than the default 600 second startup timeout. Set `SGLANG_OMNI_STARTUP_TIMEOUT=1800` for that launch.

The [NVFP4 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4) loads through SGLang's ModelOpt mixed-precision path: its Mamba projections and 128 speech encoder linears are FP8, and its experts, shared experts, and attention projections are NVFP4. Native NVFP4 kernels require a Blackwell GPU. On SM100 Blackwell GPUs, launch automatically selects `flashinfer_cutlass` for MoE (avoiding unpadded static-activation TRT-LLM NVFP4 MoE at hidden size 2688) and `flashinfer_trtllm` for dense FP4 GEMMs (avoiding post-readiness CuTe-DSL JIT compilation on variable audio prefill lengths). Alternatively, set `SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=1` with `--asr.engine.moe_runner_backend flashinfer_trtllm` to run 512-aligned TRT-LLM NVFP4 MoE with per-token activation scaling. On Hopper GPUs, both dense NVFP4 linears and MoE layers automatically select Marlin to run NVFP4 weights with BF16 activations. To override the dense FP4 GEMM backend explicitly, pass `--asr.engine.fp4_gemm_runner_backend` (for example `marlin`, `flashinfer_cutedsl`, `flashinfer_cutlass`, or `flashinfer_trtllm`).

The pipeline runs one ASR stage. It accepts uploads up to one hour, resamples to mono 16 kHz, and keeps each upload as one decoder request. Measured transcripts are the short clips in [Short-clip validation](#short-clip-validation): 4.352 s and 5.855 s. A one-hour recording can repeat sentences until the 16384-token response budget. The HTTP status stays 200. `json` and `verbose_json` then include `"finish_reason": "length"`. `text` sets `X-Finish-Reason: length`. A stream puts the same reason on `transcript.text.done`. The encoder processes the recording in checkpoint-defined windows with left and right context; the default checkpoint uses 40-second core windows.

| Setting | Default | Purpose |
| --- | --- | --- |
| `--asr.engine.max_running_requests` | `64` | Maximum concurrent decoder requests |
| `--asr.factory.encoder_max_batch_size` | `8` | Maximum waveforms per encoder invocation |
| `--asr.factory.context_length` | `73728` | Decoder context budget in tokens |
| `--asr.factory.max_new_tokens` | `16384` | Response token budget; `length` means the transcript stopped there |
| `--asr.factory.chunked_prefill_size` | `4096` | Decoder prefill chunk in tokens |
| `--asr.factory.mm_embedding_cache_size_bytes` | `0`, 512 MiB per rank above one rank | Audio embedding cache capacity |
| `--asr.factory.compile_perception` | `false` | Compile encoder transformer layers |
| `--asr.factory.perception_cuda_graphs` | `false` | Capture encoder graphs; requires compilation |
| `--asr.factory.perception_fp8` | `true` | Run an FP8 checkpoint's encoder linears as FP8 GEMMs; `false` dequantizes them to BF16 |

Decoder CUDA graphs are enabled. Decoder compilation is unsupported in this integration; use encoder compilation to reduce launch overhead. Encoder batch size bounds activation memory separately from decoder concurrency. For longer audio or a smaller GPU, reduce the encoder batch size and choose a memory fraction that still fits the model weights.

### Intel CPU

Install `sglang-omni` with the [Intel CPU installation guide](../other_platforms/installation_cpu.md), including its [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload); Nemotron Transcribe needs no extra packages. Then serve the BF16 checkpoint with the CPU engine:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --model-name nemotron-transcribe \
  --port 8000
```

The requests below work unchanged, including `prompt`, `stream=true` and the `json`, `text` and `verbose_json` response formats. The encoder and the decoder run on CPU in BF16 without graph capture. The decoder's attention uses SGLang's AMX kernels. Its Mamba2 layers and its experts run as PyTorch operations, because SGLang 1.0.0 has no CPU kernels for them.

Only the BF16 checkpoint is served on CPU. The FP8 and NVFP4 checkpoints stop at launch with `Invalid quantization method on CPU`, because SGLang 1.0.0 has no CPU path for their ModelOpt formats. The server also refuses `--asr.factory.dtype float32`, `--asr.tp_size` above 1 and `--asr.engine.speculative_algorithm` at startup: MTP decoding and tensor parallelism are not available on CPU.

The process peaks at about 121 GiB of RAM while loading and then holds 92 to 94 GiB: the weights plus a 27 GiB KV pool, which is one full 73,728-token context for each of the 64 running requests. `--asr.engine.max_running_requests` resizes the pool with it, and `--asr.engine.max_total_tokens` or `--asr.engine.kv_cache_bytes` replaces the cap.

The server binds one NUMA node and starts 32 OpenMP threads on it, or a quarter of the node's physical cores when that is fewer. More threads were slower: in a separate sweep, a 4.62-second clip took 1.65 s at 32 threads and 3.3 s at 128. `--asr.env.OMP_NUM_THREADS` overrides the count. To choose the node, set `SGLANG_OMNI_CPU_NUMA_MAP="asr=1"`; see [NUMA placement](../other_platforms/installation_cpu.md#numa). Keep other busy processes off that node: they slow decoding several times over.

Measured on one socket of a two-socket Intel Xeon 6980P (128 physical cores, AMX BF16) with PyTorch 2.14.0+cpu, SGLang 1.0.0 and checkpoint revision `c17667641642c4265ff2b7037dd101b7d4567634`, with the default launch above. The server was ready 107 s after launch. Each row is one request, except the second, which is the median of eight with their range:

| Request | Complete transcript | Processing time / audio time | WER |
| --- | ---: | ---: | ---: |
| `tests/data/query_to_cars.wav`, 4.62 seconds, first request | 4.03 s | 0.87 | 0% |
| The same clip, 8 more requests | 1.71 s (1.68-1.80) | 0.37 | 0% |
| English speech, 61.2 seconds | 18.4 s | 0.30 | 0% |
| English speech, 180.7 seconds, `stream=true` | 53.8 s, first text after 7.3 s | 0.30 | 1.3% |
| English speech, 604.7 seconds | 180.7 s | 0.30 | 1.3% |

The three long recordings are SeedTTS English clips joined with 0.4-second gaps, scored against the clips' reference text after lowercasing and removing punctuation.

On the first 50 SeedTTS English clips with the [corpus benchmark](#benchmark-on-a-corpus), one request at a time reached 1.86 RTFx at 0.44% corpus WER, with a mean latency of 2.57 s and a p95 of 3.41 s. Four concurrent requests over 40 distinct clips reached 2.47 RTFx at 0.55% corpus WER, with a mean latency of 7.78 s. Heavier concurrency and recordings longer than ten minutes have not been measured on CPU.

Troubleshooting:

- `Invalid quantization method on CPU: modelopt_fp8` or `modelopt_mixed`: the checkpoint is FP8 or NVFP4. Serve the BF16 one.
- Requests take several times longer than the table: another process is busy on the same NUMA node, or `OMP_NUM_THREADS` was raised to the core count. Move the stage with `SGLANG_OMNI_CPU_NUMA_MAP`, or remove the override.
- A recording with no speech still returns text: five seconds of digital silence came back as an invented sentence. Trim or drop silent uploads before sending them.

## Transcribe an upload

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=nemotron-transcribe \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=json
```

The default instruction asks for a verbatim transcript in the spoken language. Supply `prompt` to replace that instruction:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=nemotron-transcribe \
  -F file=@recording.wav \
  -F 'prompt=Produce a verbatim transcript of the audio.' \
  -F response_format=text
```

Set `stream=true` to receive text deltas as Server-Sent Events. The server encodes the uploaded audio before generating text; this is not live PCM streaming. Word timestamps, speaker-attributed output, translation, and `/v1/realtime` are outside this integration.

## MTP decoding

The checkpoint includes a multi-token prediction (MTP) layer that the decoder can use as a NEXTN draft, so decoding needs no separate draft model. On CUDA, the launch above serves it by default on a GPU with at least 128 GiB of memory, such as an H200, at the revision `sglang_omni/speculative/draft_registry.py` pins. On a smaller GPU it serves without the draft, because the draft's verify state does not fit beside the weights at the default 64 slots (see below). To serve without it on any GPU:

```bash
sgl-omni serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --model-name nemotron-transcribe \
  --mem-fraction-static 0.85 \
  --asr.engine.disable_speculative_decoding true \
  --port 8000
```

The registry pins the checkpoint revision whose MTP layer was validated with this integration. The decoder and the draft load from the same snapshot, so leave `speculative_draft_model_path` and `speculative_draft_model_revision` unset. The draft proposes 3 tokens per step by default (`speculative_num_steps 3`, `speculative_num_draft_tokens 4`).

On one H100 80 GB, MTP at the default 64 slots runs out of memory at startup: to roll the Mamba layers back after verify, SGLang keeps an fp32 SSM state per draft token for every decoder slot, 11.7 GB at 64 slots. To use MTP there, limit the decoder to 8 slots. Each request then keeps 8,996 KV tokens, in line with the 9,199 tokens per request of the default launch without the draft (64 slots):

```bash
sgl-omni serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --model-name nemotron-transcribe \
  --mem-fraction-static 0.85 \
  --asr.engine.max_running_requests 8 \
  --asr.engine.revision c17667641642c4265ff2b7037dd101b7d4567634 \
  --asr.engine.speculative_algorithm NEXTN \
  --port 8000
```

Usage notes:

- Keep `speculative_eagle_topk 1` and set `speculative_num_draft_tokens` to `speculative_num_steps` plus one. The MTP layer drafts a single chain, and the launch fails with the setting to change otherwise.
- `EAGLE` is accepted as another name for `NEXTN`. Separate draft models, EAGLE3, multi-layer EAGLE, and mixed chunking are rejected at launch.
- The launch fails if the checkpoint is missing any `llm.mtp.*` tensor the draft needs, or has one the draft cannot place.
- To disable MTP where it is on, add `--asr.engine.disable_speculative_decoding true`.
- Send the form field `return_spec_tokens_details=true` to get `sglext.spec_tokens_details` with the acceptance statistics on `json` and `verbose_json` responses.

- `--asr.engine.speculative_num_steps 7` raised the H200 speedup at concurrency 16 to 1.30x, but its rollback state takes 23.5 GB, and an H100 then starts with at most 4 slots.

Speed against the same server without a draft, on one H200 with BF16, SGLang 0.5.23 and greedy decoding. The corpus is the full SeedTTS English set (666 clips) with `--inputs unique`:

| Client concurrency | No draft RTFx | MTP RTFx | Speedup |
| --- | ---: | ---: | ---: |
| 1 | 30.2 | 37.5 | 1.24x |
| 8 | 74.4 | 95.7 | 1.29x |
| 16 | 115.3 | 137.5 | 1.19x |

Each verify step accepts 3.82 tokens on average, out of a possible 4, and 95.4% of drafts are accepted. Averaged over the three concurrencies, corpus WER is 0.977% without the draft and 0.952% with it. Verify and plain decode run different kernels, so a near-tie token can flip and a few transcripts differ. The mean absolute WER change between the two modes is at most 0.043 percentage points, close to the 0.023 to 0.030 points between two runs without the draft.

On one H100 80 GB with 8 slots, on the first 50 SeedTTS English clips, MTP raised RTFx at concurrency 1 from 39.4 to 55.5 (1.41x). At 8 concurrent requests it reached 141.7 RTFx, while the server without a draft reached 247.1 at 64. On an H100, use the draft for latency at low load and leave it off for peak throughput.

On Intel XPU the draft is opt-in and needs tensor parallelism: four Arc Pro B60 cards serve it at 16 slots, 1.29-1.40x the requests per second of the 64-slot server without a draft at 1 concurrent request and 1.16-1.20x at 64. The [XPU guide](../other_platforms/installation_xpu.md#nemotron-transcribe-speech-to-text-multi-xpu-tensor-parallel) has the launch and the oneCCL version it needs. The draft verifies greedily there, so a request that samples more than one token returns HTTP 400.

## Compile the encoder

Enable compilation and encoder CUDA graphs independently of decoder graphs:

```bash
SGLANG_FLASHINFER_AUTOTUNE_EXTEND=1 \
SGLANG_FLASHINFER_AUTOTUNE_CACHE=0 \
sgl-omni serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --model-name nemotron-transcribe \
  --mem-fraction-static 0.85 \
  --asr.engine.max_running_requests 16 \
  --asr.engine.cuda_graph_max_bs 16 \
  --asr.factory.encoder_max_batch_size 32 \
  --asr.factory.request_build_max_workers 16 \
  --asr.factory.request_build_max_pending 256 \
  --asr.factory.compile_perception true \
  --asr.factory.perception_compile_mode default \
  --asr.factory.perception_cuda_graphs true
```

The first requests compile kernels and capture encoder shapes. Exclude this warmup from throughput measurements. Single-request serving uses static encoder compilation; concurrent serving uses dynamic batch shapes. Explicit encoder graphs use private pools and cache at most four shapes per encoder. Additional shapes run without capturing more graphs. `default` is the pipeline default and skips Inductor's kernel search. `max-autotune-no-cudagraphs` times candidates on the serving GPU and keeps graph ownership outside Inductor.

For c=1, set both decoder limits to `1`. For long recordings, start with the default encoder batch cap rather than this profile's cap of `32`.

## Validate the integration

The unit suite covers pipeline registration, checkpoint conversion, tensor mapping, placeholder counts, request validation, text streaming, mel features, rotary positions, encoder padding, and graph replay across changed inputs.

```bash
pytest -q tests/unit_test/nemotron_transcribe
```

CPU tests run without checkpoint downloads. CUDA tests skip when CUDA is unavailable. The Intel CPU engine contracts are in `tests/unit_test/cpu/test_nemotron_transcribe.py`.

RTFx is successful audio seconds divided by elapsed wall time, excluding warmup. Short-clip throughput and normalized transcript agreement do not establish WER on a representative evaluation corpus.

## Benchmark on a corpus

Use the shared ASR benchmark against the server name from the launch command:

```bash
python -m benchmarks.dataset.prepare --dataset seedtts
python -m benchmarks run asr/seedtts-en \
  --base-url http://127.0.0.1:8000 --model nemotron-transcribe \
  --concurrency 1,16 --repeats 3 --cache warm \
  --no-monitor
```

This reports corpus WER, RTFx, and request latency. The resource monitor is disabled in this example to keep GPU sampling out of timed runs. Corpus WER results for this checkpoint are not included in the short-clip validation.

## Short-clip validation

On 2026-10-27, the default launch above ran on one H100 80 GB with BF16 and SGLang 0.5.22, keeping 64 decoder slots with encoder compilation and encoder graphs disabled.

| Client concurrency | Median RTFx | RTFx range | Median p50 | Median p90 |
| --- | --- | --- | --- | --- |
| 1 | 23.40 | 23.31 to 23.41 | 0.220 s | 0.229 s |
| 16 | 102.17 | 100.22 to 104.91 | 0.716 s | 0.999 s |

Each concurrency had three rounds of 256 measured requests on two English clips lasting 4.352 s and 5.855 s, with warmup requests excluded. All 1,536 measured requests succeeded with matching transcripts. These measurements cover short clips and do not establish long-audio throughput or corpus WER.
