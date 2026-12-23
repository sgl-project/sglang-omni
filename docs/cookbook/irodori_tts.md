# Irodori-TTS

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS) v5 is a Japanese text-to-speech model by Aratako. A Rectified Flow diffusion transformer generates 32-dimensional latents of the [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) codec at 25 frames per second, which SGLang-Omni decodes with the codec's [fast decoder](#fast-decoder) to 24 kHz audio, or with the DACVAE decoder to 48 kHz. The voice comes from reference audio or from a written description (a Voice caption), the delivery from a Style caption and from tags inside the text, and a Duration Predictor sets the length. SGLang-Omni serves the v5 checkpoints `Aratako/Irodori-TTS-v5-Small` (Rectified Flow with classifier-free guidance) and `Aratako/Irodori-TTS-v5-Small-MF` (4 MeanFlow steps without guidance). Earlier versions (v4.1 and before) are not supported.

The pipeline has three stages on one GPU: `preprocessing` normalizes and tokenizes the text and captions and loads the reference audio; `generation` encodes the conditions, predicts the length and runs the sampler; `decoder` turns the latents into audio.

The checkpoints and the codec are released under the MIT license. The model card adds ethical restrictions: do not clone or impersonate a person's voice without their consent, and do not generate speech meant to mislead. The original implementation watermarks its output with [SilentCipher](https://github.com/sony/silentcipher) when that model is installed; SGLang-Omni does not watermark the audio it serves.

## Launch

No extra install is needed beyond [Installation](../get_started/installation.md). The first launch downloads the checkpoint (about 4.8 GB) and the fast decoder's codec file (about 140 MB).

```bash
sgl-omni serve --model-path Aratako/Irodori-TTS-v5-Small --port 8000
```

On one H200 with cached weights, RF took 25.5 and 32.6 seconds to become ready across two launches. MF took about 24.5 seconds in both runs. GPU memory peaked at 12,235 MiB across the four launches. The pipeline sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless you set it yourself, so that buffers of many different lengths do not fragment the allocator.

## Request

```bash
curl -fS -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "[calm, measured narration]その夜、町には静かに雪が降りはじめた。",
    "instructions": "落ち着いたナレーション。一定のペースで、明瞭に、淡々と語る。",
    "stage_params": {"generation": {"voice_caption": "温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。"}},
    "seed": 1234
  }' --output design.wav
```

| Field | Meaning |
| --- | --- |
| `input` | The text. Tags such as `[soft inhalation]` and `<whisper>...</whisper>` are kept; see the original [tag examples](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tag_examples.md). |
| `ref_audio` or `references` | Reference audio for the voice. Several clips are joined in order, up to the checkpoint's reference limit. No transcript is needed; `ref_text` is ignored. |
| `instructions` | The Style caption: how the utterance is delivered. |
| `stage_params.generation.voice_caption` | The Voice caption: who speaks. A request takes its voice from reference audio or a Voice caption, not both. The MeanFlow checkpoint does not accept Voice captions. |
| `speed` | Divides the predicted duration. |
| `seed` | Seed of the initial noise; a random one is used when it is missing. |

With neither reference audio nor a Voice caption, the model picks a voice that suits the text, and it differs from seed to seed.

`stage_params.generation` also takes `seconds` (a fixed length instead of the Duration Predictor), `duration_scale`, `num_steps`, `trim_tail` (cut trailing silence, on by default) and, for the rectified-flow checkpoint, the guidance scales `cfg_scale_text`, `cfg_scale_speaker`, `cfg_scale_voice`, `cfg_scale_style`, `cfg_scale_tag` with their start times `cfg_min_t`, `cfg_min_t_voice`, `cfg_min_t_style`, `cfg_min_t_tag` and `cfg_max_t`.

On NVIDIA GPUs, Small uses 24 Euler updates by default. It keeps the first 14 and last two intervals of the original 40-step grid and takes the middle 24 in groups of three. This preserves both default guidance boundaries but changes the generated audio even with the same seed. Set `stage_params.generation.num_steps` to `40` to use the original uniform schedule. An explicit step count always selects that many uniform steps. Supplying any `cfg_*` parameter also selects uniform steps, defaulting to 40. Other devices keep the uniform schedule. MeanFlow keeps its four-step default.

Not supported: LoRA adapters, Speaker Inversion, the alternating guidance mode and several candidates per request.

### Continuation

To continue existing speech, send its audio and transcript in `stage_params.generation`; `input` is then only the new text, and only the new speech comes back:

```bash
curl -fS -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "好機が二度訪れることは、めったにない。",
    "stage_params": {"generation": {
      "original_text": "環境が主体を包み、主体を形成するということは……",
      "continuation_audio": "/path/to/previous.wav"
    }},
    "seed": 1234
  }' --output next.wav
```

| Field | Meaning |
| --- | --- |
| `stage_params.generation.continuation_audio` | The preceding audio: a path, URL or data URI. Only its last 60 s are used. |
| `stage_params.generation.original_text` | Its transcript. Both fields are required together. |

As in the original, the model reads the transcript followed by the new text, while the Duration Predictor reads only the new text. The preceding audio and the new speech share one 60 s clip, so the new speech is at most 59 s long, and the preceding audio is cut to fit beside it. The new text is not split into chunks. The new speech is decoded after the last second of the preceding audio, and that second is dropped, so the seam has its left context. Reference audio, a Voice caption and a Style caption can be combined with a continuation.

An earlier H200 test used eight Common Voice clips (6.7 to 9.8 seconds), each continued with a new JSUT sentence. With the 40-step RF schedule, Whisper character error rate was 11.7% for Omni and 11.2% for the original runtime. Every length matched. With MF it was 18.3% and 13.7% respectively. Two of the eight MF sentences came out with different wording.

### Long text

One generation covers at most 60 s. A text with more than `--preprocessing.factory.max_chunk_characters` spoken characters (default 100; punctuation, whitespace and tags do not count) is still generated whole, as the original does, when the Duration Predictor places it within `--preprocessing.factory.max_one_pass_seconds` (default 60 s), which keeps its rhythm and delivery across sentences; otherwise it is split before generation. It is cut at sentence ends outside quotes and brackets first, then at any sentence end, then at commas, and only as a last resort at the limit itself; a tag stays with the text it marks and a `<whisper>...</whisper>` span is never cut. A slower `speed` lowers the limit in proportion, and a request with `seconds` is never split. `0` turns splitting off; a `max_one_pass_seconds` of `0` always splits.

The chunks are generated side by side and returned as one waveform, each chunk's trailing silence trimmed and 0.3 s of silence put between chunks. Every chunk keeps the request's reference audio and captions. Without reference audio (a free voice or a Voice caption), the first chunk is generated first and the others take its voice as their reference, so the voice does not change partway through; the request then takes about one chunk's time longer.

For a 998-character story with a reference voice, both checkpoints returned 220.82 seconds of audio in 12 chunks. See [Single-request latency](#single-request-latency) for the time to receive the entire WAV.

In an earlier 40-step RF test, the first 121 and 221 characters of the story fit in one pass (24 to 51 seconds of audio). Across three voice modes, Whisper character error rate averaged 5.2% in one pass and 6.1% when the same text was split.

### Fast decoder

[Semantic-DACVAE-Japanese-32dim-Fast-Decoder](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder) is a smaller decoder for the same latents (9.2M parameters) that writes 24 kHz audio, and the default. Its weights file also holds the codec encoder, bit-identical to the DACVAE one, which encodes reference and continuation audio. `--decoder.factory.codec_path Aratako/Semantic-DACVAE-Japanese-32dim` selects the DACVAE decoder, which writes 48 kHz audio; pass the same path to `--generation.factory.codec_path` to download only that file. It runs in float32, as its release asks, since its quality drops in bfloat16. A batch's clips are packed into one sequence with zeros between them, so each decodes as it would alone, and the pass replays a CUDA graph captured at startup for the next of five packed lengths (up to the default `max_batch_frames`); a longer batch runs without a graph.

On an H200, its output for the same latents differed from the original's decoder only by a floor more than 100 dB below the signal. A 5 s clip decoded in 1.3 ms against 2.7 ms for the DACVAE decoder, and 13 clips of 4.6 s in 4.3 ms against 34 ms. An earlier 40-step RF comparison on the same GPU measured 77.9 requests/s at concurrency 32 with the fast decoder and 65.2 with DACVAE. Whisper character error rate was 9.73% and 9.68%, respectively.

### FP8

On GPUs with FP8 tensor cores (Ada and later) and sgl-kernel installed, RF uses FP8 projections for steps of at least 1,024 packed frames. Activations use a scale per row and weights use a scale per output channel. Smaller steps stay in BF16. Set `--generation.factory.fp8_min_rows 0` to keep BF16 throughout. In an earlier 40-step RF test on H200 at concurrency 32, FP8 raised throughput from 76.9 to 93.3 requests/s. Whisper character error rate was 9.73% in BF16 and 9.47% with FP8. MF defaults to BF16 because enabling FP8 caused one of 16 test clips to become noise and raised character error rate from 4.1% to 7.0%.

## Batching

Requests join and leave the running batch between any two Euler steps, so a new request does not wait for others to finish. Each step runs every request's conditioned row and, for each guidance condition active at that request's flow time, a row without that condition. A row attends to its own frames and to the condition tokens its branch keeps through a FlashAttention page table, so condition tokens are stored once per request and no mask is built. The text and caption encoders and the reference encoder run the rows of an admission packed back to back through variable-length FlashAttention, so they compute nothing for padding, and replay a CUDA graph per size class of packed tokens and rows, captured the first time a size class is seen. The two ModernBERT encoders are written out with nine kernels per layer, adding each residual inside the matrix multiplication before it; on an H200 a pass over one text takes 1.0 ms against 2.1 ms for the transformers model, and 1.8 against 3.6 ms for 16 texts. FlashAttention 3 serves the GPUs the sgl-fa3 wheel supports (Ampere, Ada and Hopper) and FlashAttention 4 serves Blackwell; other GPUs use PyTorch attention with the same masks. FlashAttention 4 compiles its kernels the first time a server starts on a machine (3 s more on an RTX 5090) and loads them from its cache afterwards. The rows of all running requests are packed end to end into one sequence of frames, with no padding between them, and one weighted update applies the guidance and the Euler step together. A request's condition tokens are projected once when it joins and stay in a shared pool until it leaves. When a step is small enough to be launch-bound, it is replayed from a CUDA graph; such steps round their packed frames, rows, longest row and page-table width up, so that batches of similar size replay the same captured graph, and the 128 most recently used graphs are kept. The DACVAE decoder decodes the clips of a batch one after another, since padding them to the longest clip costs more than batching saves. It keeps its activations channels-last, so cuDNN runs its NHWC convolutions without converting layouts, and adds each convolution's bias and each residual inside the Snake activation that follows. cuDNN builds new plans for every input length it has not seen, which in bfloat16 takes several times as long as decoding, so the decoder pads each clip with zeros to a multiple of 16 frames, cuts the audio back, and builds the plans for every padded length up to 20 s of audio at startup. The [fast decoder](#fast-decoder) instead decodes a batch's clips in one pass.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--generation.factory.max_running_requests` | 32 | Requests sampled at once; more wait |
| `--generation.factory.max_admit_requests` | 16 | Requests whose conditions are encoded together when they join |
| `--generation.factory.cuda_graph_max_row_frames` | 4096 | Largest step, in rows times frames, replayed from a CUDA graph; `0` turns graphs off |
| `--generation.factory.dtype` | `bfloat16` | Precision of the diffusion transformer and the condition encoders |
| `--generation.factory.fp8_min_rows` | 1024, `0` for MeanFlow | Packed frames from which a step runs the transformer's projections in [FP8](#fp8); `0` keeps `dtype` |
| `--preprocessing.factory.max_chunk_characters` | 100 | Spoken characters per chunk of a long text; `0` never splits |
| `--preprocessing.factory.max_one_pass_seconds` | 60 | A long text the Duration Predictor places within this many seconds is generated whole; `0` always splits |
| `--decoder.factory.codec_path` | `Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder` | Codec weights; `Aratako/Semantic-DACVAE-Japanese-32dim` selects the DACVAE decoder (48 kHz) |
| `--decoder.factory.dtype` | `bfloat16` | Precision of the DACVAE decoder; `float32` is about 1.7 times slower per clip, with the same Whisper error rate; the fast decoder always runs in `float32` |
| `--decoder.factory.max_batch_frames` | 1500 | Latent frames per decoder batch (60 s of audio), returned together; the fast decoder decodes them in one pass, the DACVAE decoder one after another |

## Performance

These measurements use a single NVIDIA H200. RF is `Irodori-TTS-v5-Small` and MF is `Irodori-TTS-v5-Small-MF`. Both checkpoints used the same 80 Japanese texts, 40 each from Common Voice 8.0 and JSUT basic5000. There were 27 free voices, 27 styled requests and 26 clones. Only RF received voice captions on the styled requests.

SGLang-Omni used closed-loop HTTP clients, the 24 kHz fast decoder and the default 24 RF or four MF updates. The [original runtime](https://github.com/Aratako/Irodori-TTS/tree/aeff5930839bd729b293b651b2371aa4e4c669bf) ran in process with its 48 kHz DACVAE decoder, a BF16 transformer and 40 RF or four MF updates. The ratios include all these differences. Each result averages two fresh processes with warmup. [PR #5427](https://github.com/sgl-project/sglang-omni/pull/5427) also compares two revisions of the 24 kHz HTTP server.

### Concurrent throughput

Values are completed requests per second. C is the maximum number of requests in flight for Omni and the maximum static batch size for the original runtime. Its largest compatible group had 27 requests, so C32 and C64 used identical group sizes. Omni queues requests beyond its 32 running slots.

| Model | Run | C1 | C4 | C16 | C32 | C64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RF | Original | 2.20 | 5.27 | 7.35 | 7.76 | 7.95 |
| RF | **Omni** | **34.68** | **70.67** | **110.41** | **126.61** | **135.53** |
| RF | Speedup | 15.77× | 13.42× | 15.02× | 16.33× | 17.05× |
| MF | Original | 5.54 | 11.32 | 14.94 | 15.37 | 16.11 |
| MF | **Omni** | **93.75** | **200.18** | **342.65** | **462.09** | **663.81** |
| MF | Speedup | 16.91× | 17.69× | 22.94× | 30.06× | 41.21× |

### Single-request latency

Values are milliseconds to complete one request. Mean and P95 cover all 80 short texts. Free, Styled and Cloned are means for each group. The last column measures the complete 998-character cloned story. Omni accepts one request and returns one WAV. The original runtime processes the same 12 chunks as one batch and returns separate clips. Its single-call limit would truncate the full text at 60 seconds.

| Model | Run | Mean | P95 | Free | Styled | Cloned | 998 chars |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RF | Original | 457.95 | 618.79 | 474.37 | 434.75 | 465.01 | 3542.71 |
| RF | **Omni** | **28.20** | **34.23** | **25.94** | **28.93** | **29.78** | **383.74** |
| RF | Speedup | 16.24× | 18.08× | 18.29× | 15.03× | 15.61× | 9.23× |
| MF | Original | 180.39 | 198.91 | 184.21 | 175.90 | 181.10 | 1218.02 |
| MF | **Omni** | **10.12** | **11.21** | **9.44** | **10.50** | **10.43** | **88.03** |
| MF | Speedup | 17.82× | 17.74× | 19.50× | 16.75× | 17.37× | 13.84× |

Whisper large-v3-turbo character error rate at C1 was 9.55% for Omni and 9.99% for the original with RF, and 9.73% and 9.68% with MF. On the 998-character story, CER for Omni and the original was 4.40% and 4.40% with RF, and 6.76% and 6.22% with MF. CER measures transcription errors and does not assess naturalness.

On an RTX 5090, an earlier RF implementation served 10.0 requests/s at C1 and 15.0 at C32. The current revision was only benchmarked on H200.
