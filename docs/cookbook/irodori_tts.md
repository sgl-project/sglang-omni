# Irodori-TTS

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS) v5 is a Japanese text-to-speech model by Aratako. A Rectified Flow diffusion transformer generates 32-dimensional latents of the [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) codec at 25 frames per second, which SGLang-Omni decodes with the codec's [fast decoder](#fast-decoder) to 24 kHz audio, or with the DACVAE decoder to 48 kHz. The voice comes from reference audio or from a written description (a Voice caption), the delivery from a Style caption and from tags inside the text, and a Duration Predictor sets the length. SGLang-Omni serves the v5 checkpoints `Aratako/Irodori-TTS-v5-Small` (Rectified Flow with classifier-free guidance) and `Aratako/Irodori-TTS-v5-Small-MF` (4 MeanFlow steps without guidance). Earlier versions (v4.1 and before) are not supported.

The pipeline has three stages on one GPU: `preprocessing` normalizes and tokenizes the text and captions and loads the reference audio; `generation` encodes the conditions, predicts the length and runs the sampler; `decoder` turns the latents into audio.

The checkpoints and the codec are released under the MIT license. The model card adds ethical restrictions: do not clone or impersonate a person's voice without their consent, and do not generate speech meant to mislead. The original implementation watermarks its output with [SilentCipher](https://github.com/sony/silentcipher) when that model is installed; SGLang-Omni does not watermark the audio it serves.

## Launch

No extra install is needed beyond [Installation](../get_started/installation.md). The first launch downloads the checkpoint (about 4.8 GB) and the fast decoder's codec file (about 140 MB).

```bash
sgl-omni serve --model-path Aratako/Irodori-TTS-v5-Small --port 8000
```

On one H200 the server was ready 27 to 36 s after launch, and the GPU held at most 11.9 GiB from startup to the end of a run at concurrency 64; on one RTX 5090, an earlier version was ready in 15 s and held at most 7.0 GiB. The pipeline sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless you set it yourself, so that buffers of many different lengths do not fragment the allocator.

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

On an H200, 8 Common Voice clips (6.7 to 9.8 s) were each continued with a new JSUT sentence. Their Whisper character error rate was 11.7% against the original's 11.2%, both with the rectified-flow checkpoint; every length matched the original's. The MeanFlow checkpoint gave 18.3% against 13.7%: two of the 8 sentences came out with different wording. On one server with the same new texts, a continuation took 65 ms on average at concurrency 1 against 47 ms without one, and 52 requests/s at concurrency 32 against 66. About 14 ms of each continuation request is CPU work on the preceding audio: reading and resampling it, then normalizing its loudness.

### Long text

One generation covers at most 60 s. A text with more than `--preprocessing.factory.max_chunk_characters` spoken characters (default 100; punctuation, whitespace and tags do not count) is still generated whole, as the original does, when the Duration Predictor places it within `--preprocessing.factory.max_one_pass_seconds` (default 60 s), which keeps its rhythm and delivery across sentences; otherwise it is split before generation. It is cut at sentence ends outside quotes and brackets first, then at any sentence end, then at commas, and only as a last resort at the limit itself; a tag stays with the text it marks and a `<whisper>...</whisper>` span is never cut. A slower `speed` lowers the limit in proportion, and a request with `seconds` is never split. `0` turns splitting off; a `max_one_pass_seconds` of `0` always splits.

The chunks are generated side by side and returned as one waveform, each chunk's trailing silence trimmed and 0.3 s of silence put between chunks. Every chunk keeps the request's reference audio and captions. Without reference audio (a free voice or a Voice caption), the first chunk is generated first and the others take its voice as their reference, so the voice does not change partway through; the request then takes about one chunk's time longer.

On an H200, a 998-character Japanese story sent as one request came back in 0.54 to 0.62 s as 211 to 228 s of audio, in 12 chunks (0.58 to 0.68 s the first time, when the CUDA graphs for its sizes were captured). Its Whisper character error rate, chunk by chunk, was 4.4% when cloned, 4.3% to 4.4% with a Voice caption and 4.5% to 4.8% with a free voice. The original implementation, given the whole story, stops at 60 s (75% to 89% character error rate against the full text). Given the same 12 chunks, it took 7.1 to 13.3 s one after another and 3.1 to 3.5 s as one batch, with 4.4%, 3.7% and 4.3%.

The first 121 and 221 characters of the story (24 to 51 s of audio) were generated in one pass. Over the three voice modes, their Whisper character error rate was 5.2% on average, against 6.1% when the same texts were split. Without reference audio the request no longer waits for a first chunk, so it took 0.13 to 0.22 s against 0.16 to 0.26 s; cloned, it took 0.14 and 0.22 s against 0.13 and 0.21 s. At concurrency 8 on 200-character texts, throughput was the same either way (6.1 requests per second). Texts whose predicted length exceeds 60 s, such as the first 340 or 407 characters or the whole story, are split as before; the whole text is encoded once to get its estimate, which added about 0.01 to 0.02 s to the story.

### Fast decoder

[Semantic-DACVAE-Japanese-32dim-Fast-Decoder](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder) is a smaller decoder for the same latents (9.2M parameters) that writes 24 kHz audio, and the default. Its weights file also holds the codec encoder, bit-identical to the DACVAE one, which encodes reference and continuation audio. `--decoder.factory.codec_path Aratako/Semantic-DACVAE-Japanese-32dim` selects the DACVAE decoder, which writes 48 kHz audio; pass the same path to `--generation.factory.codec_path` to download only that file. It runs in float32, as its release asks, since its quality drops in bfloat16. A batch's clips are packed into one sequence with zeros between them, so each decodes as it would alone, and the pass replays a CUDA graph captured at startup for the next of five packed lengths (up to the default `max_batch_frames`); a longer batch runs without a graph.

On an H200, its output for the same latents differed from the original's decoder only by a floor more than 100 dB below the signal. A 5 s clip decoded in 1.3 ms against 2.7 ms for the DACVAE decoder, and 13 clips of 4.6 s in 4.3 ms against 34 ms. Most of the rest is float32 matrix multiplication without tensor cores: with TF32 it took 0.9 and 2.4 ms, but the waveforms moved 45 to 57 dB below the signal, so the decoder stays in float32. On the 80-text set below, in separate fresh servers, it served 22.0 requests per second at concurrency 1 (0.043 s mean latency) against 20.5 (0.045 s), 64.4 at concurrency 16 against 53.4, and 77.9 at concurrency 32 (0.40 s) against 65.2 (0.47 s), with a Whisper character error rate of 9.73% against 9.68% and the same peak GPU memory.

### FP8

Steps of at least 1024 packed frames, which come with concurrency, run the diffusion transformer's projections in FP8 on GPUs with FP8 tensor cores (Ada and later) when sgl-kernel is installed: each row of activations and each output channel of a weight gets its own scale. Smaller steps stay in bfloat16, where FP8 is not faster. On the 80-text set below, with the fast decoder, an H200 served 93.3 requests per second at concurrency 32 against 76.9 in bfloat16, with a Whisper character error rate of 9.47% against 9.73% and a WavLM speaker similarity of 0.944 against 0.943 between the cloned voices and their references. `--generation.factory.fp8_min_rows 0` keeps bfloat16. The MeanFlow checkpoint stays in bfloat16 unless the flag is set: with four steps the FP8 error reaches the audio, and on 16 MeanFlow texts at concurrency 16 one clip came out as noise and the error rate rose from 4.1% to 7.0%.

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

80 Japanese texts drawn from the Common Voice 8.0 and JSUT basic5000 test sets (6 to 71 characters, 4.6 s of audio on average), a third each as free voice, Voice and Style captions, and cloning from eight Common Voice clips, on one H200. SGLang-Omni ran with its defaults (the fast decoder and FP8 projections from 1024 packed frames) on two fresh servers with closed-loop HTTP clients, and the table gives their mean; at each concurrency, one untimed pass over the set came before the timed requests (80, or four per client when that is more). The original implementation ([Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) at `aeff593`) has no server, so it ran in process, without HTTP: one request at a time, or with the texts grouped by its batch compatibility key into batches of at most the concurrency, each batch once untimed first. Its latency is the time of the batch a request was in. It ran the transformer in bfloat16 and the DACVAE decoder in float32, which is faster for it than bfloat16.

| Concurrency | SGLang-Omni requests per second | SGLang-Omni mean / P95 latency | Original requests per second | Original mean latency |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 24.6 | 0.039 / 0.048 s | 2.41 (1.33 without its CUDA graph option) | 0.41 s (0.75 s) |
| 4 | 52.3 | 0.074 / 0.106 s | 5.73 | 0.65 s |
| 16 | 77.9 | 0.20 / 0.25 s | 7.75 | 1.74 s |
| 32 | 99.3 | 0.31 / 0.34 s | 8.14 | 2.62 s |
| 64 | 104.3 | 0.58 / 0.67 s | – | – |

At concurrency 64, half the requests wait for one of the 32 running slots. The original's largest compatible group in this set has 27 texts, so its batches of 64 would be those of 32. The Whisper character error rate was 9.5% for SGLang-Omni (9.2% and 9.8% on the two servers) and 9.99% for the original run one request at a time, with the same mean length.

With `Aratako/Irodori-TTS-v5-Small-MF` on 16 longer texts (8.2 s of audio on average, free voice and cloning), SGLang-Omni served 36.0 requests per second at concurrency 1 (0.025 s mean latency) and 153 at concurrency 16 (0.095 s), with a Whisper character error rate of 3.4% and 4.1%; the original served 5.41 one at a time (0.18 s) and 10.5 in batches of up to 16 (0.42 s).

On an RTX 5090, an earlier version (before the encoder CUDA graphs, the fused residual and decoder kernels, the channels-last decoder, the bfloat16 decoder default and the packed batching) served 10.0 requests per second at concurrency 1 with every text new to the server (0.10 s mean latency) and 15.0 at concurrency 32 (2.07 s).
