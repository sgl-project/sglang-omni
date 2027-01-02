# Hy-SimulMT

[Hy-SimulMT-30B-A3B](https://huggingface.co/tencent/Hy-SimulMT-30B-A3B) translates Chinese speech to English text and English speech to Chinese text. This integration supports the ordinary, unquantized checkpoint. It uses the shared ASR scheduler, the Qwen3 audio encoder, a frame-stacking adapter, and SGLang's Hunyuan V3 decoder.

## Start the server

Install SGLang-Omni using the [installation guide](../get_started/installation.md), then run:

```bash
sgl-omni serve \
  --model-path tencent/Hy-SimulMT-30B-A3B \
  --mem-fraction-static 0.75 \
  --enable-realtime \
  --port 8000
```

The BF16 weights occupy approximately 57 GiB before KV cache and runtime allocations. A single H200 can host this configuration. Decode CUDA graphs are enabled and Torch compilation is disabled by default.

For Intel GPUs, follow the [Hy-SimulMT XPU recipe](../other_platforms/installation_xpu.md#hy-simulmt-speech-translation-multi-xpu-tensor-parallel): 24 GB cards need the stage sharded across four of them.

### Intel CPU

Install `sglang-omni` with the [Intel CPU installation guide](../other_platforms/installation_cpu.md), including its [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload); Hy-SimulMT needs no extra packages. The checkpoint is not gated and downloads on the first start. Then serve with the CPU engine:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path tencent/Hy-SimulMT-30B-A3B \
  --enable-realtime \
  --port 8000
```

The requests below work unchanged. The audio encoder and the decoder both run on CPU in BF16 with SGLang's AMX attention and expert kernels, without graph capture. The output head runs in FP32, as the checkpoint asks. `--asr.factory.dtype float32` is refused at startup, because SGLang's CPU kernels have no FP32 path.

The process holds about 71 GiB of RAM: the weights plus a 12 GiB KV pool, which is one full 8,192-token context for each of the 16 running requests. `--asr.engine.max_running_requests` resizes the pool with it, and `--asr.engine.max_total_tokens` or `--asr.engine.kv_cache_bytes` replaces the cap.

The server binds one NUMA node and starts one OpenMP thread for each of its physical cores. To choose the node, set `SGLANG_OMNI_CPU_NUMA_MAP="asr=1"`; see [NUMA placement](../other_platforms/installation_cpu.md#numa). Keep other busy processes off that node: they slow decoding several times over.

Measured on one socket of a two-socket Intel Xeon 6980P (128 physical cores, AMX BF16) with PyTorch 2.14.0+cpu, SGLang 1.0.0 and checkpoint revision `56c233df75bf09e386aa6282b01730b461afc83f`, one request at a time with the prefix cache flushed before each. Values are medians of three runs, with the range in parentheses:

| Request | First text | Complete translation | Processing time / audio time |
| --- | ---: | ---: | ---: |
| Chinese speech, 4.2 seconds | 0.39 s (0.37-0.57) | 1.33 s (1.31-1.47) | 0.32 |
| English speech, 15.05 seconds | 0.36 s (0.34-0.38) | 2.53 s (2.48-3.13) | 0.17 |
| Chinese speech, 30 seconds | 0.42 s (0.41-0.46) | 5.46 s (5.27-6.26) | 0.18 |

The first request after a start is slower, 6.5 s for the 4.2-second clip in one launch. Over the realtime WebSocket, the 15.05-second English clip sent at speaking pace showed its first partial translation after 1.8 to 2.2 s, and the final translation arrived 2.1 to 2.5 s after the audio ended. Four overlapping uploads of 4 to 8 seconds finished together in 2.9 and 3.2 s. Heavier concurrency and tensor parallelism across sockets have not been measured on CPU.

For seven clips from 3.9 to 30 seconds, the translations were scored against Tencent's reference audio encoder and adapter with the Transformers decoder in BF16. The reference's top choice matches 292 of the 295 text tokens, and the other three are near-ties, at most 0.19 logits apart.

## Translate an audio file

For Chinese speech to English text, use the audio translation endpoint:

```bash
curl http://localhost:8000/v1/audio/translations \
  -F file=@chinese.wav \
  -F language=zh \
  -F response_format=json
```

The translation endpoint always targets English. Specify the source language because this checkpoint does not provide language-detection tokens. Individual audio inputs must be at most 30 seconds; longer inputs are rejected instead of silently truncated.

For English speech to Chinese text, use the shared transcription route with the source language:

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@english.wav \
  -F language=en \
  -F response_format=json
```

The shared `/v1/audio/transcriptions` route also works: for this translation-only model, `language=en` produces Chinese translation and `language=zh` produces English translation. It does not produce a source-language transcript. Omitted language defaults to Chinese-to-English.

### Stream the translated text

Set `stream=true` on either audio endpoint to receive `transcript.text.delta` events followed by the authoritative `transcript.text.done`. This streams the output of a completed audio upload.

## Live audio

With `--enable-realtime`, connect to `/v1/realtime?intent=transcription`. The shared ASR WebSocket accepts mono PCM16 at 16 kHz:

1. Send `session.update` with `session.language` set to the source language (`zh` or `en`).
2. Send base64 PCM chunks with `input_audio_buffer.append`.
3. Receive `transcription.segment` translation hypotheses, refreshed every 1.6 seconds by default.
4. Send `input_audio_buffer.commit` to finish a segment or `transcription.done` to finish input.

Each partial request retains earlier audio turns and their translations, including turns that emitted no text. Audio embeddings and prefix tokens use the existing multimodal and radix-cache paths. At a segment boundary, the final hypothesis translates the complete segment to cover speech deferred by earlier turns; it may revise partial translations. The shared runtime splits segments at 30 seconds, after which translation context starts fresh. This initial policy does not reproduce SimulInfer's VAD and recovery heuristics.

Outputs are text. Speech synthesis requires a separate TTS stage. Interleave checkpoints and quantized checkpoints are outside this implementation.

## Ascend NPU

The BF16 checkpoint does not fit on one 64 GiB NPU, so the stage runs on two Ascend 910 chips with tensor parallelism. Install SGLang-Omni with the [NPU installation guide](../other_platforms/installation_npu.md), then start the server with the NPU configuration:

```bash
sgl-omni serve \
  --model-path Tencent-Hunyuan/Hy-SimulMT-30B-A3B \
  --config examples/configs/hy_simulmt_npu.yaml \
  --enable-realtime \
  --port 8000
```

The configuration runs eager. Decode graph capture intermittently aborts the process inside CANN Runtime before startup completes (SIGSEGV -11 / SIGABRT -6): startup succeeded 0 of 4 times at multi-bucket batch size 16 against 4 of 4 with graphs off, and 3 of 4 for a single bucket, so the shipped file sets `disable_cuda_graph: true` and no other graph keys. Prefill runs eagerly as well, because Hy-SimulMT prepares its audio embeddings inside the prefill forward and has not adopted the breakable prefill graph contract.

Batch size one on one two-chip Ascend 910 and one two-chip A800-SXM4-80GB server, one warmup plus three measured calls per clip, greedy, radix caching off. The graph rows need `--asr.engine.disable_cuda_graph false`, and some launches abort during capture:

| Hardware | Decode graphs | Chinese speech, 8.1 s | English speech, 21.0 s |
| --- | --- | ---: | ---: |
| 2x Ascend 910, the configuration shipped here | off | 2732 ms | 6769 ms |
| 2x Ascend 910 | on | 452 ms | 877 ms |
| 2x A800-SXM4-80GB | off | 332 ms | 703 ms |
| 2x A800-SXM4-80GB | on | 331 ms | 702 ms |

Decode graphs buy Ascend 6.0x and 7.7x but A800 under 0.4%, because both requests are prefill-dominated on A800; what survives with graphs on both sides, 8.2x and 9.6x eagerly against 1.37x and 1.25x, is per-step kernel time. Both NPU backends returned identical text, 0.17 s and 0.19 s to first delta; the clips differ from the H200 latency check above.

### Concurrency check

With the shipped `max_running_requests: 16`, sixteen simultaneous requests per clip served 2.34 req/s and 1.71 req/s, costing 2.5x and 1.4x the warm single-request latency for 6.4x and 11.6x throughput, with every response returning identical text. Sixteen realtime sessions streaming at wall-clock pace finished in 12.50 s and 40.76 s against 10.67 s and 28.46 s for one, or 10.4x and 8.2x realtime, so streaming saturates below sixteen sessions and the closing segment lags 1.8 s and 12.3 s.

## Reference validation

Use identical 16 kHz waveforms, greedy decoding, and the checkpoint's audio-window boundaries when comparing with Transformers. In the SimulTrain reference at revision `918868feee81c290bb31ebe373d5c3e235a51959`, use `flash_attention_2` for the audio encoder: its SDPA path does not pass the block mask to attention, so clips spanning multiple windows can produce different translations. This integration preserves `n_window_infer=800`, consistent with the checkpoint and the SimulInfer serving encoder.

Validation used checkpoint revision `8461c998403d10a4c30bcb0e55bfb0c981b92774` and 13 requests derived from two speech clips: seven offline inputs covering short audio, an 8-second window boundary, and the 30-second limit, plus three successive streaming turns in each direction. Prompt tokens and BF16 mel features match exactly. Audio-embedding relative L2 error is at most 0.00414. Greedy output token sequences match on 11 of 13 requests; the 8-second and repeated 30-second inputs diverge at near-tied choices with an HF top-two logit gap of 0.125. At those positions, both implementations retain the same top-two token set. Across 15 aligned next-token distributions, maximum HF-to-Omni KL divergence is 0.0193. This establishes basic implementation agreement; it does not establish translation quality on a representative corpus.

Decode CUDA graphs produce identical token sequences to eager Omni execution on all 13 requests. Concurrent Chinese and English realtime sessions produce partial translations and final text matching offline decoding of the same PCM16 audio. The 30-second automatic segment boundary also produces the same final translation.

### Latency check

The following batch-size-one medians use one warmup and three measured calls on H200, BF16, greedy decoding, and disabled radix and multimodal embedding caches. The two full clips have identical generated token sequences in both runtimes. HF timing includes feature extraction, audio encoding, and generation; Omni timing additionally includes local HTTP transport and audio decoding. Model loading and warmup are excluded. HF uses PyTorch 2.9.1, Transformers 5.8.0, encoder FA2, and decoder SDPA; Omni uses PyTorch 2.14.1, SGLang 0.5.22, and FA3.

| Request | HF | Omni eager | Omni CUDA graph | HF / Omni graph |
| --- | ---: | ---: | ---: | ---: |
| Chinese speech, 4.20 seconds, 14 output tokens | 661.9 ms | 897.8 ms | 140.7 ms | 4.70x |
| English speech, 15.05 seconds, 38 output tokens | 1751.2 ms | 2416.1 ms | 269.7 ms | 6.49x |
| Streaming WAIT turn, one terminal token | 82.1 ms | 88.2 ms | 90.1 ms | 0.91x |

The WAIT request ends after prefill, so decode graphs do not accelerate it. These small-sample measurements do not characterize concurrent throughput. To repeat an uncached serving comparison, add `--asr.engine.disable_radix_cache true`; add `--asr.engine.disable_cuda_graph true` for the eager control.
